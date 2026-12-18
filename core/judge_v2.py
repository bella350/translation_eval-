# core/judge_v2.py
import os
import re
import json
from openai import OpenAI
from dotenv import load_dotenv
from core.domains import get_domain

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
MODEL = os.getenv("DASHSCOPE_MODEL", "qwen3.7-plus")

SYS = """你是严格的翻译质量评审专家，熟悉 WMT/MQM，精通中英、中俄互译。
重点查：漏译/增译/误译/否定反了/数量错；俄语格、体、数、性、语序；术语语境变形；流畅与风格。

评分必须严格，禁止普遍偏高。参考锚定标准：
- 9-10分：近乎完美，仅极细微瑕疵
- 7-8分：良好，有少量不影响理解的瑕疵
- 5-6分：及格，有明显错误但不影响整体理解
- 3-4分：较差，多处错误，部分影响理解
- 0-2分：极差，大量严重错误，难以理解

只输出严格 JSON，不要散文。每个维度必须列出具体错误作为 notes（没有错误也要写"无明显错误"）。
JSON 内不要出现尾逗号，不要写注释。"""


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

返回JSON格式：
{{
 "dimensions":[
  {{"dimension":"准确性","score":0,"weight":{w['准确性']},"notes":["具体错误1"]}},
  {{"dimension":"流畅度","score":0,"weight":{w['流畅度']},"notes":["具体错误1"]}},
  {{"dimension":"术语一致性","score":0,"weight":{w['术语一致性']},"notes":["具体错误1"]}},
  {{"dimension":"语法正确","score":0,"weight":{w['语法正确']},"notes":["具体错误1"]}},
  {{"dimension":"风格得体","score":0,"weight":{w['风格得体']},"notes":["具体错误1"]}}
 ],
 "summary":"一句话总评，必须指出最关键的1-2个问题"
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


def _parse_json(content):
    """多级兜底解析 LLM 返回的 JSON"""
    candidates = [content]
    m1 = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    if m1:
        candidates.append(m1.group(1))
    m2 = re.search(r"\{.*\}", content, re.S)
    if m2:
        candidates.append(m2.group(0))

    for cand in candidates:
        try:
            return json.loads(_clean_json(cand))
        except Exception:
            continue
    return None


def llm_judge_v2(src, tgt, glossary=None, ref=None, domain_key="tech"):
    domain = get_domain(domain_key)
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYS + f"\n\n当前评估领域：{domain['name']}。{domain['focus']}"},
            {"role": "user", "content": _user(src, tgt, glossary, ref, domain_key)}
        ],
        extra_body={"enable_thinking": False},
    )
    content = resp.choices[0].message.content

    data = _parse_json(content)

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

    # 校验兜底：分数 0-10，notes 非空
    for d in data["dimensions"]:
        try:
            d["score"] = max(0, min(10, int(d.get("score", 0))))
        except Exception:
            d["score"] = 0
        d["weight"] = d.get("weight", 0)
        if not d.get("notes"):
            d["notes"] = ["无明显错误"]

    total = sum(d["weight"] for d in data["dimensions"])
    got = sum(d["score"] * d["weight"] for d in data["dimensions"])
    final = round(got / total * 10, 1) if total else 0.0

    return {
        "final_score": final,
        "dimensions": data["dimensions"],
        "summary": data.get("summary", ""),
        "domain": domain["name"],
        "mode": "llm",
        "llm_raw": content,
    }