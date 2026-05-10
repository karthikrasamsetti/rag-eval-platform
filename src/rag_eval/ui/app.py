"""
Streamlit UI for RAG Eval Platform.

Run with:
    uv run streamlit run src/rag_eval/ui/app.py
"""
import os
os.environ.setdefault("USER_AGENT", "rag-eval-platform/0.1.0")

import json
import requests
import streamlit as st

st.set_page_config(
    page_title="RAG Eval Platform",
    page_icon="🔬",
    layout="wide",
)

API_URL = "http://localhost:8000"

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        padding: 16px 20px;
        border-radius: 10px;
        background: #f8f9fa;
        text-align: center;
        border: 1px solid #e9ecef;
    }
    .score-bar-label {
        font-size: 13px;
        font-weight: 600;
        color: #374151;
        margin-bottom: 2px;
    }
    .framework-header {
        font-size: 16px;
        font-weight: 700;
        margin: 16px 0 8px 0;
    }
    .chunk-card {
        padding: 12px 14px;
        border-radius: 8px;
        background: #f0f9ff;
        border-left: 3px solid #3b82f6;
        margin: 6px 0;
        font-size: 13px;
    }
    .pass-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def score_color(score: float) -> str:
    if score >= 0.8:  return "#22c55e"
    if score >= 0.6:  return "#f59e0b"
    return "#ef4444"

def score_label(score: float) -> str:
    if score >= 0.8:  return "Good"
    if score >= 0.6:  return "Fair"
    return "Poor"

def render_score_bar(label: str, score: float, threshold: float = 0.7) -> None:
    color   = score_color(score)
    passed  = score >= threshold
    badge   = f'<span class="pass-badge" style="background:{"#dcfce7" if passed else "#fee2e2"};color:{"#166534" if passed else "#991b1b"}">{"PASS" if passed else "FAIL"}</span>'
    st.markdown(f'<div class="score-bar-label">{label} — {score:.2f} {badge}</div>', unsafe_allow_html=True)
    st.progress(min(score, 1.0))


def api_health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except Exception:
        return None


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🔬 RAG Eval Platform")
st.markdown("Ingest documents, ask questions, and evaluate RAG quality with **RAGAS · G-Eval · DeepEval**.")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔬 RAG Eval Platform")
    st.divider()

    health = api_health()
    if health:
        st.success(f"API online · {health.get('model','')}")
    else:
        st.error("API offline")
        st.caption("Start:\n`uvicorn rag_eval.api.main:app --reload --reload-dir src`")

    st.divider()
    st.markdown("**Workflow**")
    st.markdown("1️⃣ Ingest documents")
    st.markdown("2️⃣ Ask questions")
    st.markdown("3️⃣ Run evaluation")
    st.markdown("4️⃣ Read scores")

    st.divider()
    st.markdown("**Score guide**")
    st.markdown("🟢 ≥ 0.8 — Good")
    st.markdown("🟡 0.6–0.8 — Fair")
    st.markdown("🔴 < 0.6 — Needs work")

    st.divider()
    st.markdown("**Eval frameworks**")
    st.markdown("📊 **RAGAS** — RAG-specific metrics")
    st.markdown("🧑‍⚖️ **G-Eval** — Custom rubric scoring")
    st.markdown("🔍 **DeepEval** — Hallucination check")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📥 Ingest", "💬 Ask", "🧪 Evaluate"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — INGEST
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Ingest a document into ChromaDB")
    st.caption("Supported: PDF file path · URL (Wikipedia, any webpage) · Raw text")

    source_type = st.selectbox(
        "Source type",
        ["url", "text", "pdf"],
        format_func=lambda x: {"url": "🌐 URL", "text": "📝 Raw Text", "pdf": "📄 PDF Path"}[x],
    )

    if source_type == "url":
        content = st.text_input(
            "URL",
            value="https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
            placeholder="https://...",
        )
        st.caption("Try any Wikipedia article or documentation page")

    elif source_type == "text":
        content = st.text_area(
            "Raw text",
            placeholder="Paste your FAQ, product docs, or any text here...",
            height=200,
        )

    else:
        content = st.text_input(
            "PDF file path",
            placeholder="C:/documents/report.pdf",
        )

    meta_label = st.text_input("Label (optional)", placeholder="e.g. Wikipedia RAG article")

    if st.button("📥 Ingest", type="primary"):
        if not content.strip():
            st.warning("Please provide content to ingest.")
        else:
            with st.spinner("Ingesting document..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/ingest",
                        json={
                            "source_type": source_type,
                            "content": content,
                            "metadata": {"label": meta_label} if meta_label else {},
                        },
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"✅ {data['message']}")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Chunks added", data["chunks_added"])
                        c2.metric("Collection", data["collection"])
                        c3.metric("Source", data["source_type"])
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ API offline. Start the server first.")
                except Exception as e:
                    st.error(f"Error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASK
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Ask a question")
    st.caption("The RAG pipeline retrieves relevant chunks and generates a grounded answer.")

    question = st.text_input(
        "Question",
        placeholder="What is retrieval-augmented generation?",
    )
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=4)

    if st.button("💬 Ask", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving and generating..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question, "k": k},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        data = resp.json()

                        # Answer
                        st.markdown("#### Answer")
                        st.info(data["answer"])

                        # Meta
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Chunks retrieved", len(data["retrieved_chunks"]))
                        m2.metric("Input tokens", data["input_tokens"])
                        m3.metric("Output tokens", data["output_tokens"])

                        # Retrieved chunks
                        st.markdown("#### Retrieved chunks")
                        for i, chunk in enumerate(data["retrieved_chunks"]):
                            with st.expander(f"Chunk {i+1} — score: {chunk['score']:.3f}  |  source: {chunk.get('source','') or 'N/A'}"):
                                st.text(chunk["content"])
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ API offline.")
                except Exception as e:
                    st.error(f"Error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Run evaluation")
    st.caption("Provide QA pairs with ground truth. The platform runs the RAG pipeline and scores outputs across RAGAS · G-Eval · DeepEval.")

    # Input method
    input_method = st.radio(
        "Input method",
        ["Manual entry", "JSON paste"],
        horizontal=True,
    )

    qa_pairs = []

    if input_method == "Manual entry":
        n = st.number_input("Number of QA pairs", min_value=1, max_value=10, value=2)
        for i in range(int(n)):
            st.markdown(f"**Sample {i+1}**")
            c1, c2 = st.columns(2)
            q  = c1.text_input(f"Question {i+1}",     key=f"q_{i}",  placeholder="What is RAG?")
            gt = c2.text_input(f"Ground truth {i+1}", key=f"gt_{i}", placeholder="Expected answer...")
            if q and gt:
                qa_pairs.append({"question": q, "ground_truth": gt})

    else:
        sample_json = json.dumps([
            {"question": "What is retrieval-augmented generation?",
             "ground_truth": "RAG combines a language model with external memory accessed through retrieval."},
            {"question": "Why is RAG useful?",
             "ground_truth": "RAG allows models to access updated information without retraining."},
        ], indent=2)

        raw = st.text_area("QA pairs (JSON)", value=sample_json, height=200)
        try:
            qa_pairs = json.loads(raw)
        except json.JSONDecodeError:
            st.error("Invalid JSON")
            qa_pairs = []

    run_label = st.text_input("Run label (optional)", placeholder="e.g. baseline, prompt-v2")

    eval_clicked = st.button("🧪 Run Evaluation", type="primary", disabled=len(qa_pairs) == 0)

    if eval_clicked and qa_pairs:
        with st.spinner(f"Running evaluation on {len(qa_pairs)} samples — RAGAS → G-Eval → DeepEval..."):
            try:
                resp = requests.post(
                    f"{API_URL}/evaluate",
                    json={
                        "samples": qa_pairs,
                        "collection": "rag_eval_docs",
                        "run_label": run_label,
                    },
                    timeout=300,
                )

                if resp.status_code != 200:
                    st.error(f"Error {resp.status_code}: {resp.text}")
                    st.stop()

                ev = resp.json()

                # ── Overall score ─────────────────────────────────────────────
                st.divider()
                overall = ev["overall_score"]
                oc = score_color(overall)
                st.markdown(f"""
                <div style="text-align:center;padding:24px;background:#f8f9fa;border-radius:12px;margin-bottom:16px">
                    <div style="font-size:13px;color:#888;text-transform:uppercase;letter-spacing:1px">Overall Score</div>
                    <div style="font-size:52px;font-weight:800;color:{oc}">{overall:.2f}</div>
                    <div style="font-size:14px;color:#555">{ev['summary'].split(': ',1)[-1]}</div>
                    <div style="font-size:12px;color:#888;margin-top:4px">
                        Run: {ev['run_id']} · Model: {ev['model']} · Samples: {ev['n_samples']}
                    </div>
                </div>""", unsafe_allow_html=True)

                # ── Three columns — one per framework ─────────────────────────
                col1, col2, col3 = st.columns(3)

                # RAGAS
                with col1:
                    st.markdown('<div class="framework-header">📊 RAGAS</div>', unsafe_allow_html=True)
                    r = ev["ragas"]
                    render_score_bar("Faithfulness",      r["faithfulness"],      threshold=0.7)
                    render_score_bar("Answer Relevancy",  r["answer_relevancy"],  threshold=0.7)
                    render_score_bar("Context Precision", r["context_precision"], threshold=0.7)
                    render_score_bar("Context Recall",    r["context_recall"],    threshold=0.7)

                    ragas_avg = round(sum([
                        r["faithfulness"], r["answer_relevancy"],
                        r["context_precision"], r["context_recall"]
                    ]) / 4, 2)
                    st.metric("RAGAS avg", ragas_avg, delta=None)

                # G-Eval
                with col2:
                    st.markdown('<div class="framework-header">🧑‍⚖️ G-Eval</div>', unsafe_allow_html=True)
                    for g in ev["geval"]:
                        render_score_bar(g["name"], g["score"], threshold=0.6)
                        with st.expander("Judge reasoning"):
                            st.caption(g["reason"] or "No reason provided")

                    geval_avg = round(sum(g["score"] for g in ev["geval"]) / len(ev["geval"]), 2)
                    st.metric("G-Eval avg", geval_avg)

                # DeepEval
                with col3:
                    st.markdown('<div class="framework-header">🔍 DeepEval</div>', unsafe_allow_html=True)
                    d = ev["deepeval"]

                    # Note: DeepEval hallucination is inverted (0 = no hallucination = good)
                    hal_display = 1.0 - d["hallucination"]
                    render_score_bar("No Hallucination", hal_display, threshold=0.7)
                    render_score_bar("Answer Relevancy",  d["answer_relevancy"], threshold=0.7)

                    deep_passed = d["passed"]
                    badge_bg    = "#dcfce7" if deep_passed else "#fee2e2"
                    badge_color = "#166534" if deep_passed else "#991b1b"
                    badge_text  = "All passed ✓" if deep_passed else "Some failed ✗"
                    st.markdown(f'<span class="pass-badge" style="background:{badge_bg};color:{badge_color};font-size:13px;padding:4px 12px">{badge_text}</span>', unsafe_allow_html=True)

                # ── Score comparison chart ────────────────────────────────────
                st.divider()
                st.markdown("#### Score comparison")

                import pandas as pd
                chart_data = {
                    "Metric": [
                        "Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall",
                        "Groundedness", "Conciseness", "Completeness",
                        "No Hallucination", "DeepEval Relevancy",
                    ],
                    "Score": [
                        r["faithfulness"], r["answer_relevancy"], r["context_precision"], r["context_recall"],
                        *[g["score"] for g in ev["geval"]],
                        1.0 - d["hallucination"], d["answer_relevancy"],
                    ],
                    "Framework": [
                        "RAGAS", "RAGAS", "RAGAS", "RAGAS",
                        "G-Eval", "G-Eval", "G-Eval",
                        "DeepEval", "DeepEval",
                    ],
                }
                df = pd.DataFrame(chart_data)
                st.bar_chart(df.set_index("Metric")["Score"], height=300)

                # ── Raw JSON ──────────────────────────────────────────────────
                with st.expander("📄 Raw evaluation report (JSON)"):
                    st.json(ev)

            except requests.exceptions.ConnectionError:
                st.error("❌ API offline.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
                st.exception(e)