# core/judge_v2.py
import os
import re
import json
from openai import OpenAI
from dotenv import load_dotenv
from core.domains import get_domain

load_dotenv()

# 密钥：云端 Secrets 优先，取不到回落本地 .env（本地行为完全不变）
try:
    import streamlit as st
    _K = st.secrets.get("DASHSCOPE_API_KEY", "") or os.getenv("DASHSCOPE_API_KEY", "")
    _M = st.secrets.get("DASHSCOPE_MODEL", "") or os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus")
except Exception:
    _K = os.getenv("DASHSCOPE_API_KEY", "")
    _M = os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus")

client = OpenAI(
    api_key=_K,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
MODEL = _M
SYS = """你是严格的翻译质量评审专家，熟悉 WMT/MQM，精通中英、中俄互译。
重点查：漏译/增译/误译/否定反了/数量错；俄语格、体、数、性、语序；术语语境变形；流畅与风格。

评分要求（重要）：
- 必须严格，禁止普遍偏高；但也禁止走极端
- 除非译文完全不可读或与原文毫无关系，否则任何维度都不要给 0 分
- 除非译文在某维度确实完美无瑕，否则不要给 10 分
- 语法正确、语义可懂的译文，语法/流畅维度至少给 6 分
- 术语或准确性有偏差、但整体可懂时，相关维度给 3~6 分，而不是 0~1 分

评分锚定标准：
- 9-10分：近乎完美，仅极细微瑕疵
- 7-8分：良好，有少量不影响理解的瑕疵
- 5-6分：及格，有明显错误但不影响整体理解
- 3-4分：较差，多处错误，部分影响理解
- 0-2分：极差，大量严重错误，难以理解

输出要求（重要，必须遵守）：
- 只输出严格 JSON，不要散文，不要任何 JSON 之外的文字
- 每个维度必须列出具体错误作为 notes（没有错误也要写"无明显错误"）
- ★ notes 最多 3 条，每条不超过 50 字，只点明问题，不要长篇分析、不要引用大段原文
- ★ summary 不超过 60 字，只指出最关键的 1-2 个问题
- JSON 内不要出现尾逗号，不要写注释，不要出现界面标签词（如"中文报告""英语→中文"）
- ★ 必须输出完整 JSON 后结束，不要中途截断"""


def _user(src, tgt, glossary, ref, domain_key="tech"):
    domain = get_domain(domain_key)
    w = domain["weights"]
    g = "\n".join(f"{k} → {v}" for k, v in (glossary or {}).items()) or "（无）"
    r = f"参考译文：{ref}\n" if ref else "参考译文：无\n"
    return f"""原文：
{src}

译文：
{tgt}

【领域：{domain['name']}】
评判侧重点：{domain['focus']}
本领域典型错误：{', '.join(domain['red_flags'])}
参考示例：{domain['example_bad']}

术语表：
{g}
{r}
请对以下5个维度分别评分（0-10分），权重已按该领域调整：

返回JSON格式（notes 每条≤50字，最多3条；summary≤60字）：
{{
 "dimensions":[
  {{"dimension":"准确性","score":0,"weight":{w['准确性']},"notes":["具体错误1"]}},
  {{"dimension":"流畅度","score":0,"weight":{w['流畅度']},"notes":["具体错误1"]}},
  {{"dimension":"术语一致性","score":0,"weight":{w['术语一致性']},"notes":["具体错误1"]}},
  {{"dimension":"语法正确","score":0,"weight":{w['语法正确']},"notes":["具体错误1"]}},
  {{"dimension":"风格得体","score":0,"weight":{w['风格得体']},"notes":["具体错误1"]}}
 ],
 "summary":"一句话总评，≤60字，指出最关键的1-2个问题"
}}"""


def _clean_json(s):
    """JSON 容错清洗：去 markdown 包裹、去注释、去尾逗号"""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    s = re.sub(r"//.*?(?=[\r\n])", "", s)      # 去单行注释
    s = re.sub(r",\s*([}\]])", r"\1", s)       # ★ 去尾逗号 ,] ,}
    return s.strip()


def _repair_truncated(s):
    """★ 新增：修复被 max_tokens 截断的 JSON（括号栈平衡）
    能救「维度对象已完整写完、但外层没闭合」的情况；
    若字符串引号本身未闭合（notes 写一半），结构不可逆，返回 None。"""
    if not s:
        return None
    t = _clean_json(s)
    if '"dimensions"' not in t:
        return None
    try:
        json.loads(t)
        return t
    except Exception:
        pass

    stack = []          # 存 '{' / '['
    in_str = False
    esc = False
    last_good = -1      # 最后一个维度对象结束的位置
    for i, ch in enumerate(t):
        if esc:
            esc = False
            continue
        if ch == "\\":
            if in_str:
                esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                return t[:i + 1]        # 外层已闭合
            if ch == "}" and stack and stack[-1] == "[":
                last_good = i           # 维度对象完整结束
    if last_good <= 0:
        return None
    head = t[:last_good + 1].rstrip().rstrip(",")
    tail = "".join("}" if b == "{" else "]" for b in reversed(stack))
    fixed = head + tail
    try:
        json.loads(fixed)
        return fixed
    except Exception:
        return None


def _parse_json(content):
    """多级兜底解析 LLM 返回的 JSON（含截断修复）"""
    if not content:
        return None
    candidates = [content]
    m1 = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    if m1:
        candidates.append(m1.group(1))
    m2 = re.search(r"\{.*\}", content, re.S)
    if m2:
        candidates.append(m2.group(0))
    rep = _repair_truncated(content)        # ★ 截断修复候选
    if rep:
        candidates.append(rep)

    for cand in candidates:
        try:
            return json.loads(_clean_json(cand))
        except Exception:
            continue
    return None


# ★ 防极端兜底：单维度分数收敛到合理区间，避免 0 分/10 分把总分拖死
def _clamp_dim_score(score, notes):
    try:
        s = float(score)
    except Exception:
        return 0
    s = max(0, min(10, s))
    txt = " ".join(notes or [])
    if s <= 1 and ("无明显错误" in txt or "无错误" in txt):
        s = 4.0
    return int(round(s))


# ★ 维度名标准化：LLM 偶尔把"准确性"写成"准确性评分"/"Accuracy"/漏写，
#   统一成规范名，与 ui/app.py 的 _norm_dim_name 构成双保险，彻底根治 KeyError
_DIM_ALIAS = (
    ("准确", "准确性"),
    ("流畅", "流畅度"),
    ("术语", "术语一致性"),
    ("语法", "语法正确"),
    ("风格", "风格得体"),
)


def _norm_dim_name(d):
    if not isinstance(d, dict):
        return str(d) if d else "未命名维度"
    raw = str(d.get("dimension") or d.get("维度") or d.get("name") or "").strip()
    for k, v in _DIM_ALIAS:
        if k in raw:
            return v
    return raw or "未命名维度"


def _call_llm(messages, max_tokens):
    """★ 新增：调用模型，兼容 SDK 差异（extra_body / max_tokens 不被接受时逐级回落）"""
    try:
        return client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=max_tokens,
            messages=messages,
            extra_body={"enable_thinking": False},
        )
    except TypeError:
        pass
    except Exception:
        pass
    try:
        return client.chat.completions.create(
            model=MODEL,
            temperature=0,
            max_tokens=max_tokens,
            messages=messages,
        )
    except TypeError:
        return client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=messages,
        )


def llm_judge_v2(src, tgt, glossary=None, ref=None, domain_key="tech"):
    domain = get_domain(domain_key)

    messages = [
        {"role": "system",
         "content": SYS + f"\n\n当前评估领域：{domain['name']}。{domain['focus']}"},
        {"role": "user", "content": _user(src, tgt, glossary, ref, domain_key)}
    ]

    # ★ 重试机制：首次被截断/格式异常时，追加"缩短输出"提醒再试一次
    data = None
    content = None
    for attempt, tok in enumerate((3000, 2000)):
        try:
            resp = _call_llm(messages, tok)
            content = resp.choices[0].message.content
        except Exception:
            content = None
        if not content:
            continue
        data = _parse_json(content)
        if data and "dimensions" in data and data["dimensions"]:
            break
        if attempt == 0:
            messages = messages + [
                {"role": "assistant", "content": (content or "")[:1500]},
                {"role": "user",
                 "content": "上次输出被截断或不合法。请只输出完整 JSON，notes 每条≤30字、每维度最多2条，summary≤40字。"},
            ]

    # 彻底兜底：解析失败不崩页面
    if not data or "dimensions" not in data:
        return {
            "final_score": 0.0,
            "dimensions": [{
                "dimension": "解析失败",
                "score": 0,
                "weight": 0,
                "notes": ["大模型返回格式异常，请重试", (content or "")[:200]]
            }],
            "summary": "LLM 返回内容无法解析为 JSON，建议重新评估",
            "domain": domain["name"],
            "mode": "llm",
            "llm_raw": content,
        }

    # 校验兜底：分数 0-10、notes 非空、★维度名标准化
    clean_dims = []
    for d in data["dimensions"]:
        if not isinstance(d, dict):
            continue
        name = _norm_dim_name(d)
        sc = _clamp_dim_score(d.get("score"), d.get("notes"))
        try:
            wt = float(d.get("weight", 0))
        except Exception:
            wt = 0.0
        notes = [str(n) for n in (d.get("notes") or []) if str(n).strip()][:3]
        if not notes:
            notes = ["无明显错误"]
        clean_dims.append({"dimension": name, "score": sc, "weight": wt, "notes": notes})

    if not clean_dims:
        return {
            "final_score": 0.0,
            "dimensions": [{"dimension": "解析失败", "score": 0, "weight": 0,
                            "notes": ["大模型返回格式异常，请重试"]}],
            "summary": "LLM 返回内容无法解析为 JSON，建议重新评估",
            "domain": domain["name"],
            "mode": "llm",
            "llm_raw": content,
        }

    total = sum(d["weight"] for d in clean_dims)
    got = sum(d["score"] * d["weight"] for d in clean_dims)
    final = round(got / total * 10, 1) if total else 0.0

    # ★ 总分保险：不让极端值出现（0 分 / 100 分）
    if 0 < final < 2:
        final = 2.0
    if 98 < final < 100:
        final = 98.0

    return {
        "final_score": final,
        "dimensions": clean_dims,
        "summary": str(data.get("summary", ""))[:80],
        "domain": domain["name"],
        "mode": "llm",
        "llm_raw": content,
    }