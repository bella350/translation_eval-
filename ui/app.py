import sys
from pathlib import Path

# ★★★ 必须放在所有 core.* 导入之前 ★★★
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from datetime import datetime
from core.judge_v2 import llm_judge_v2
from core.domains import DOMAINS

import streamlit as st
import plotly.graph_objects as go
from docx import Document
from core.scorer import evaluate

# ================= 历史持久化 =================
HISTORY_FILE = Path(__file__).resolve().parent.parent / "history.json"

def _safe_for_json(obj):
    if isinstance(obj, dict):
        return {k: _safe_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_for_json(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj

def load_history():
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def save_history(hist):
    HISTORY_FILE.write_text(
        json.dumps(_safe_for_json(hist), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
# =============================================

def _score_color(sc):
    try:
        sc = float(sc)
    except Exception:
        return "⚪"
    if sc >= 8:
        return "🟢"
    if sc >= 6:
        return "🟠"
    return "🔴"

_ERR_KEYS = ("错", "误", "漏", "反", "缺", "不准", "不当", "生硬", "混淆", "丢失", "偏离")

def _render_dims(dims):
    for dim in dims:
        sc = dim.get("score", 0)
        wt = dim.get("weight", 0)
        st.markdown(f"{_score_color(sc)} **{dim['dimension']}**　`{sc}/{wt}`")
        notes = dim.get("notes", []) or []
        if not notes:
            st.markdown("　　- 无说明")
        for note in notes:
            if any(k in str(note) for k in _ERR_KEYS):
                st.markdown(
                    f"　　⚠️ <span style='color:#d93025'>{note}</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f"　　- {note}")

st.set_page_config(page_title="翻译评估工具", layout="wide")
st.sidebar.title("导航")

PAGES = ["上传与评估", "图表", "导出", "历史与对比"]
tab = st.sidebar.radio(
    "选择页面",
    PAGES,
    index=PAGES.index(st.session_state.get("_switch_tab", "上传与评估")),
)
if "_switch_tab" in st.session_state:
    del st.session_state["_switch_tab"]

if "history" not in st.session_state:
    st.session_state["history"] = load_history()

# ============== 页面 1：上传与评估 ==============
if tab == "上传与评估":
    st.header("上传与评估")

    prefill = st.session_state.pop("prefill", None)
    _pre_domain = prefill.get("domain_key", "tech") if prefill else "tech"

    src = st.text_area(
        "原文",
        value=prefill["src"] if prefill else st.session_state.get("src_input", ""),
        height=150,
        key="src_input",
    )
    tgt = st.text_area(
        "译文",
        value=prefill["tgt"] if prefill else st.session_state.get("tgt_input", ""),
        height=150,
        key="tgt_input",
    )
    glossary_raw = st.text_area(
        "术语表（可选，一行一对，格式：源术语 → 目标术语）",
        value=(
            "\n".join(f"{k} → {v}" for k, v in prefill["glossary"].items())
            if prefill and prefill.get("glossary")
            else st.session_state.get("glossary_input", "")
        ),
        placeholder="创新点 → инновационные моменты\n理论 → теоретический\n方法 → методический\n应用 → прикладной",
        height=100,
        key="glossary_input",
    )

    st.markdown("### 📂 评估领域")
    domain_key = st.selectbox(
        "专业领域（影响评分权重与评判侧重）",
        options=list(DOMAINS.keys()),
        format_func=lambda x: DOMAINS[x]["name"],
        index=list(DOMAINS.keys()).index(_pre_domain) if _pre_domain in DOMAINS else 0,
        help="科技/医药重术语准确，文学/艺术重风格意境，经济/生物介于两者之间",
        key="domain_select",
    )
    _dw = DOMAINS[domain_key]["weights"]
    st.caption(
        f"📐 当前权重：准确性 {_dw['准确性']}% ｜ 流畅度 {_dw['流畅度']}% ｜ "
        f"术语 {_dw['术语一致性']}% ｜ 语法 {_dw['语法正确']}% ｜ 风格 {_dw['风格得体']}%"
    )
    with st.expander("ℹ️ 本领域评判说明", expanded=False):
        st.write(f"**侧重点**：{DOMAINS[domain_key]['focus']}")
        st.write(f"**典型错误**：{', '.join(DOMAINS[domain_key]['red_flags'])}")
        st.write(f"**参考示例**：{DOMAINS[domain_key]['example_bad']}")

    ref = st.text_area(
        "参考译文（可选，用于 BLEU/chrF 对比）",
        value=prefill["ref"] if prefill else st.session_state.get("ref_input", ""),
        height=120,
        placeholder="留空则仅做5维评估；填写后额外展示 BLEU/chrF 参考指标",
        key="ref_input",
    )

    glossary = {}
    if glossary_raw.strip():
        for line in glossary_raw.strip().split("\n"):
            line = line.strip()
            if "→" in line:
                parts = line.split("→", 1)
                s, t = parts[0].strip(), parts[1].strip()
                if s and t:
                    glossary[s] = t

    if st.button("评估", key="eval_btn"):
        if not src.strip() or not tgt.strip():
            st.warning("请先填写原文和译文")
        else:
            with st.spinner(f"⏳ 正在按「{DOMAINS[domain_key]['name']}」领域评估，约 5~15 秒…"):
                result = llm_judge_v2(
                    src, tgt,
                    glossary=glossary,
                    ref=ref.strip() if ref.strip() else None,
                    domain_key=domain_key,
                )
                if ref.strip():
                    try:
                        base = evaluate(src, tgt, glossary=glossary, ref=ref.strip())
                        for d in base.get("dimensions", []):
                            if "BLEU" in d.get("dimension", "") or "参考对齐" in d.get("dimension", ""):
                                result["dimensions"].append(d)
                    except Exception:
                        pass

            mode = result.get("mode", "llm")
            _dname = result.get("domain", DOMAINS[domain_key]["name"])
            if "llm" in mode:
                st.success(
                    f"✅ 综合评分：{result['final_score']:.1f} ｜ "
                    f"领域：{_dname} ｜ 评判模式：LLM 大模型评分（通义千问）"
                )
                if result.get("summary"):
                    st.info("📋 总评：" + result["summary"])
            else:
                st.warning(f"⚠️ 综合评分：{result['final_score']:.1f} ｜ 评判模式：规则兜底")

            with st.expander("维度明细", expanded=True):
                _render_dims(result["dimensions"])

            st.session_state["score"] = float(result["final_score"])
            st.session_state["eval_details"] = result["dimensions"]
            st.session_state["eval_domain"] = domain_key

            st.session_state["history"].append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "src": src,
                "tgt": tgt,
                "glossary": glossary,
                "ref": ref.strip() if ref.strip() else None,
                "score": float(result["final_score"]),
                "dimensions": result["dimensions"],
                "mode": mode,
                "summary": result.get("summary", ""),
                "domain_key": domain_key,
                "domain_name": _dname,
            })
            st.session_state["history"] = st.session_state["history"][-50:]
            save_history(st.session_state["history"])
            st.success(f"已记录到历史（共 {len(st.session_state['history'])} 条）")

# ============== 页面 2：图表 ==============
elif tab == "图表":
    st.header("评分维度雷达图")

    _dk = st.session_state.get("eval_domain", "tech")
    dk = st.selectbox(
        "雷达图量程按领域权重",
        options=list(DOMAINS.keys()),
        format_func=lambda x: DOMAINS[x]["name"],
        index=list(DOMAINS.keys()).index(_dk) if _dk in DOMAINS else 0,
        key="radar_domain",
    )
    _w = DOMAINS[dk]["weights"]

    if "eval_details" in st.session_state:
        dims = [d for d in st.session_state["eval_details"] if d.get("weight", 0) > 0]
        vals = [d.get("score", 0) for d in dims]
        theta = [d["dimension"] for d in dims]

        fig = go.Figure(data=go.Scatterpolar(
            r=vals + vals[:1],
            theta=theta + theta[:1],
            fill="toself",
            name="得分",
        ))
        max_w = max(_w.values()) if _w else 10
        fig.add_trace(go.Scatterpolar(
            r=[_w.get(t, 0) for t in theta] + [_w.get(theta[0], 0)],
            theta=theta + theta[:1],
            mode="lines",
            line=dict(dash="dot", color="gray"),
            name="领域权重上限",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, max(max_w, max(vals) if vals else 10)])),
            showlegend=True,
            title=f"领域：{DOMAINS[dk]['name']}",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("📐 点线为当前领域各维度权重上限，实心为实际得分")
        st.dataframe(
            [{"维度": d["dimension"], "得分": d.get("score", 0),
              "权重": d.get("weight", 0)} for d in dims],
            use_container_width=True,
        )
    else:
        st.info("请先在「上传与评估」页面完成评估")

# ============== 页面 3：导出 ==============
elif tab == "导出":
    st.header("导出 Word 报告")
    if st.button("生成 docx"):
        d = Document()
        d.add_heading("翻译评估结果", 0)
        _dk = st.session_state.get("eval_domain", "tech")
        d.add_paragraph(f"评估领域：{DOMAINS.get(_dk, {}).get('name', _dk)}")
        d.add_paragraph(f"综合评分：{st.session_state.get('score', '未评估')}")
        if "eval_details" in st.session_state:
            d.add_heading("维度明细", level=1)
            for dim in st.session_state["eval_details"]:
                d.add_paragraph(f"{dim['dimension']}：{dim.get('score')}/{dim.get('weight')}")
                for note in dim.get("notes", []) or []:
                    d.add_paragraph(f"  - {note}", style="List Bullet")
        d.save("result.docx")
        st.success("已生成 result.docx（在命令执行目录下）")

# ============== 页面 4：历史与对比 ==============
else:
    st.header("历史记录与对比")
    hist = st.session_state.get("history", [])

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("清空历史"):
            st.session_state["history"] = []
            save_history([])
            st.experimental_rerun()
    with c2:
        st.write(f"共 {len(hist)} 条（保留最近 50 条）")

    if not hist:
        st.info("暂无评估记录，先去「上传与评估」跑一次")
    else:
        rows = []
        for i, h in enumerate(hist):
            rows.append({
                "#": i,
                "时间": h["time"],
                "得分": f"{h['score']:.1f}",
                "领域": h.get("domain_name", "—"),
                "模式": h.get("mode", "未知"),
                "原文(截断)": (h.get("src") or "")[:40].replace("\n", " "),
                "译文(截断)": (h.get("tgt") or "")[:40].replace("\n", " "),
            })
        st.dataframe(rows, use_container_width=True)
        st.divider()

        for i, h in enumerate(reversed(hist)):
            real_idx = len(hist) - 1 - i
            with st.expander(
                f"#{real_idx}  {h['time']}  |  得分 {h['score']:.1f}  | "
                f"{h.get('domain_name', '')}  |  {h.get('mode', '')}"
            ):
                if st.button("⬇ 回填到评估页并重测", key=f"prefill_{real_idx}"):
                    st.session_state["prefill"] = {
                        "src": h.get("src", ""),
                        "tgt": h.get("tgt", ""),
                        "glossary": h.get("glossary", {}),
                        "ref": h.get("ref", "") or "",
                        "domain_key": h.get("domain_key", "tech"),
                    }
                    st.session_state["_switch_tab"] = "上传与评估"
                    st.experimental_rerun()

                if h.get("summary"):
                    st.info("📋 " + h["summary"])
                st.write(f"**领域**：{h.get('domain_name', '—')}")
                st.write("**原文**")
                st.text_area("", h.get("src", ""), height=80, key=f"h_src_{real_idx}")
                st.write("**译文**")
                st.text_area("", h.get("tgt", ""), height=80, key=f"h_tgt_{real_idx}")
                if h.get("glossary"):
                    st.write("**术语表**")
                    st.code("\n".join(f"{k} → {v}" for k, v in h["glossary"].items()))
                st.write("**维度明细**")
                _render_dims(h["dimensions"])
            st.divider()

        st.subheader("对比两条记录")
        opts = {f"#{i}  {hist[i]['time']}  得分{hist[i]['score']:.1f}": i
                for i in range(len(hist))}
        sel_a = st.selectbox("记录 A", list(opts.keys()), index=0, key="sel_a")
        sel_b = st.selectbox("记录 B", list(opts.keys()), index=len(opts) - 1, key="sel_b")

        if st.button("对比 A vs B"):
            ia, ib = opts[sel_a], opts[sel_b]
            ha, hb = hist[ia], hist[ib]

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown(f"**A #{ia}**｜{ha['time']}｜得分 **{ha['score']:.1f}**｜{ha.get('domain_name','')}")
                st.text_area("译文 A", ha.get("tgt", ""), height=140, key="cmp_a")
                if ha.get("ref"):
                    st.caption(f"参考译文 A：{ha['ref'][:60]}")
            with cc2:
                st.markdown(f"**B #{ib}**｜{hb['time']}｜得分 **{hb['score']:.1f}**｜{hb.get('domain_name','')}")
                st.text_area("译文 B", hb.get("tgt", ""), height=140, key="cmp_b")
                if hb.get("ref"):
                    st.caption(f"参考译文 B：{hb['ref'][:60]}")

            st.markdown("**维度差异**")
            da = {d["dimension"]: d for d in ha["dimensions"]}
            db = {d["dimension"]: d for d in hb["dimensions"]}
            all_keys = list(dict.fromkeys(list(da.keys()) + list(db.keys())))
            for k in all_keys:
                sa = da[k].get("score", 0) if k in da else 0
                sb = db[k].get("score", 0) if k in db else 0
                diff = sa - sb
                if diff > 0:
                    tag = f"🟢 A 高 {diff}"
                elif diff < 0:
                    tag = f"🔴 B 高 {abs(diff)}"
                else:
                    tag = "⚪ 持平"
                st.write(f"- {k}：A={sa}  B={sb}　**{tag}**")

            for name, rec in (("A", ha), ("B", hb)):
                for d in rec["dimensions"]:
                    if "BLEU" in d.get("dimension", "") or "参考对齐" in d.get("dimension", ""):
                        bleu = d.get("bleu")
                        chrf = d.get("chrf")
                        if bleu is not None:
                            st.caption(f"{name} 的参考指标：BLEU={bleu:.2f}  chrF={chrf:.2f}")