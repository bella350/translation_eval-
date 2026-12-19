import os, json, re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
MODEL = os.getenv("DASHSCOPE_MODEL", "qwen-plus")  # 你原来 qwen3.7-plus 可能不存在

SYS = """你是严格的翻译质量评审专家，熟悉 WMT/MQM，精通中英、中俄互译。
重点查：漏译/增译/误译/否定反了/数量错；俄语格、体、数、性、语序；术语语境变形；流畅与风格。
只输出严格 JSON，不要散文，不要 markdown，不要代码块。"""

DIMS = ["准确性", "流畅度", "术语一致性", "语法正确", "风格得体"]

def _user(src, tgt, glossary, ref):
    g = "\n".join(f"{k} → {v}" for k, v in (glossary or {}).items()) or "无"
    r = f"参考译文：{ref}\n" if ref else "参考译文：无\n"
    return f"""原文：
{src}

译文：
{tgt}

术语表：
{g}
{r}
返回JSON（只返回JSON，不要其他文字）：
{{
 "dimensions":[
  {{"dimension":"准确性","score":0-10,"weight":30,"notes":[]}},
  {{"dimension":"流畅度","score":0-10,"weight":20,"notes":[]}},
  {{"dimension":"术语一致性","score":0-10,"weight":15,"notes":[]}},
  {{"dimension":"语法正确","score":0-10,"weight":15,"notes":[]}},
  {{"dimension":"风格得体","score":0-10,"weight":20,"notes":[]}}
 ],
 "summary":"一句话总评"
}}"""

# ========== 核心：5层兜底解析 ==========
def _safe_parse(content: str):
    if not content:
        return None
    s = content.strip()

    # 1) 去 markdown
    s = re.sub(r"```(?:json)?", "", s, flags=re.I).strip()

    # 2) 取第一个 { 到最后一个 }
    first, last = s.find("{"), s.rfind("}")
    if first >= 0 and last > first:
        s = s[first:last+1]

    # 3) 去尾随逗号
    s = re.sub(r",\s*([}\]])", r"\1", s)

    # 4) 标准解析
    try:
        return json.loads(s)
    except Exception:
        pass

    # 5) 截断修复（补括号）
    try:
        ob = s.count("{") - s.count("}")
        ob2 = s.count("[") - s.count("]")
        fixed = s + "]" * max(0, ob2) + "}" * max(0, ob)
        return json.loads(fixed)
    except Exception:
        pass

    # 6) 终极降级：正则抽 5 维分数
    dims = []
    for d in DIMS:
        m = re.search(rf'"dimension"\s*:\s*"{d}"[\s\S]*?"score"\s*:\s*(\d+)', s)
        dims.append({
            "dimension": d,
            "score": int(m.group(1)) if m else 0,
            "weight": {"准确性":30,"流畅度":20,"术语一致性":15,"语法正确":15,"风格得体":20}[d],
            "notes": []
        })
    if any(d["score"] > 0 for d in dims):
        return {"dimensions": dims, "summary": "解析降级成功（部分字段）"}
    return None

def llm_judge(src, tgt, glossary=None, ref=None):
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYS},
            {"role": "user", "content": _user(src, tgt, glossary, ref)}
        ],
        extra_body={"enable_thinking": False},
    )
    content = resp.choices[0].message.content or ""

    data = _safe_parse(content)
    if not data or "dimensions" not in data:
        # 不再抛异常，返回安全结构，前端不崩
        return {
            "final_score": 0.0,
            "dimensions": [{"dimension": d, "score": 0,
                            "weight": {"准确性":30,"流畅度":20,"术语一致性":15,"语法正确":15,"风格得体":20}[d],
                            "notes": ["解析失败，建议重试"]} for d in DIMS],
            "summary": "大模型返回格式异常，已降级",
            "llm_raw": content,
        }

    # 算分
    dims = data["dimensions"]
    total = sum(d.get("weight", 0) for d in dims) or 1
    got = sum(d.get("score", 0) * d.get("weight", 0) for d in dims)
    final = round(got / total * 10, 1)  # 0-100

    return {
        "final_score": final,
        "dimensions": dims,
        "summary": data.get("summary", ""),
        "llm_raw": content,
    }