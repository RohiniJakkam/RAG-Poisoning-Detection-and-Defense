"""RAG Poisoning Detection & Defense — panel-ready Streamlit application."""
from __future__ import annotations
import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from auth import admin_exists, get_user_by_id, init_auth_db
from auth_ui import render_login, render_user_management
from config import (COLLECTION_BENCHMARK, COLLECTION_CLEAN, COLLECTION_POISONED,
                    RESULTS_DIR, TOP_K, load_detector_config)

st.set_page_config(
    page_title="RAG Security Lab | Poisoning Detection & Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Global visual system ----------
st.markdown("""
<style>
:root {
    --ink: #f1f5f9;
    --muted: #cbd5e1;
    --panel: #14243a;
    --line: #334b68;
    --blue: #60a5fa;
}

/* Main application background and default text */
.stApp,
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 85% 0%, #172b49 0%, #0b1220 45%, #0b1220 100%);
    color: #f1f5f9 !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0e1929;
    border-right: 1px solid #26364d;
}

/* High-visibility sidebar expand/collapse control.
   Streamlit versions use different test IDs, so cover both variants. */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 999999 !important;
    background: #facc15 !important;
    border: 2px solid #ffffff !important;
    border-radius: 12px !important;
    box-shadow: 0 0 0 4px rgba(250, 204, 21, 0.35), 0 5px 18px rgba(0, 0, 0, 0.55) !important;
}
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button[kind="header"],
[data-testid="stSidebarCollapsedControl"] button[kind="header"],
button[data-testid="baseButton-header"] {
    background: #facc15 !important;
    color: #111827 !important;
    border: 2px solid #ffffff !important;
    border-radius: 10px !important;
    width: 48px !important;
    height: 48px !important;
    min-width: 48px !important;
    min-height: 48px !important;
    box-shadow: 0 0 0 3px rgba(250, 204, 21, 0.30), 0 4px 14px rgba(0, 0, 0, 0.5) !important;
    opacity: 1 !important;
}
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
button[data-testid="baseButton-header"]:hover {
    background: #fde047 !important;
    border-color: #ffffff !important;
}
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
button[data-testid="baseButton-header"] svg {
    color: #111827 !important;
    fill: #111827 !important;
    stroke: #111827 !important;
    opacity: 1 !important;
}

/* Make the sidebar logout action unmistakable on the dark sidebar. */
section[data-testid="stSidebar"] .stButton > button {
    background: #f8fafc !important;
    color: #111827 !important;
    border: 2px solid #facc15 !important;
    border-radius: 10px !important;
    min-height: 48px !important;
    font-weight: 800 !important;
    opacity: 1 !important;
    box-shadow: 0 3px 12px rgba(0, 0, 0, 0.30) !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #facc15 !important;
    color: #111827 !important;
    border-color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button p,
section[data-testid="stSidebar"] .stButton > button span,
section[data-testid="stSidebar"] .stButton > button svg {
    color: #111827 !important;
    fill: #111827 !important;
    stroke: #111827 !important;
    opacity: 1 !important;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Improve contrast for headings and regular text without dimming containers */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp label,
.stApp [data-testid="stMarkdownContainer"] {
    color: #f1f5f9;
}

.stApp [data-testid="stCaptionContainer"],
.stApp .stCaption {
    color: #cbd5e1 !important;
}

h1, h2, h3 {
    letter-spacing: -0.025em;
}

/* Hero banner */
.hero {
    padding: 1.5rem 1.7rem;
    border: 1px solid #2b4261;
    border-radius: 18px;
    background: linear-gradient(120deg, rgba(37, 99, 235, 0.25), #111c2e);
    margin-bottom: 1.2rem;
}

.hero-kicker {
    color: #93c5fd !important;
    text-transform: uppercase;
    font-size: .72rem;
    letter-spacing: .16em;
    font-weight: 700;
}

.hero-title {
    font-size: 2rem;
    line-height: 1.15;
    font-weight: 800;
    margin: .35rem 0;
    color: #ffffff !important;
}

.hero-copy {
    color: #cbd5e1 !important;
    max-width: 900px;
}

/* Login/content bordered cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #14243a;
    border-color: #334b68;
    border-radius: 16px;
}

/* Inputs: light field with dark, readable text */
.stTextInput input,
.stTextArea textarea {
    background: #f8fafc !important;
    color: #111827 !important;
    border: 1px solid #94a3b8 !important;
    border-radius: 9px !important;
    opacity: 1 !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #64748b !important;
}

/* Dashboard metric cards */
.metric-card {
    background: linear-gradient(145deg, #14243a, #101a2a);
    border: 1px solid #2a3c54;
    border-radius: 15px;
    padding: 1rem 1.1rem;
    min-height: 112px;
}

.metric-label {
    color: #cbd5e1;
    font-size: .78rem;
}

.metric-value {
    color: #ffffff;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: .25rem;
}

.metric-note {
    color: #b6c6da;
    font-size: .72rem;
    margin-top: .15rem;
}

.section-label {
    color: #93c5fd;
    font-size: .73rem;
    font-weight: 800;
    letter-spacing: .13em;
    text-transform: uppercase;
}

.stage {
    background: #111e30;
    border: 1px solid #2a3b52;
    border-radius: 12px;
    padding: .9rem;
    text-align: center;
    min-height: 100px;
}

.stage b {
    color: #ffffff;
    display: block;
    margin: .25rem 0;
}

.stage small {
    color: #cbd5e1;
}

.status-pill {
    display: inline-block;
    border-radius: 30px;
    padding: .25rem .65rem;
    font-size: .75rem;
    font-weight: 700;
}

div[data-testid="stTabs"] button {
    font-weight: 650;
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 700;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    border-radius: 10px;
}


/* Strong contrast for Streamlit's sidebar toggle (expanded and collapsed states). */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
button[data-testid="baseButton-header"] {
    background: #00d9ff !important;
    color: #061326 !important;
    border: 3px solid #ffffff !important;
    border-radius: 10px !important;
    opacity: 1 !important;
    visibility: visible !important;
    box-shadow: 0 0 0 4px rgba(0, 217, 255, 0.35), 0 4px 16px rgba(0, 0, 0, 0.65) !important;
    z-index: 1000000 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] button,
button[data-testid="baseButton-header"] {
    background: #00d9ff !important;
    color: #061326 !important;
    border: 3px solid #ffffff !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
button[data-testid="baseButton-header"] svg {
    color: #061326 !important;
    fill: #061326 !important;
    stroke: #061326 !important;
    opacity: 1 !important;
}

/* Force sidebar expand/collapse arrow to WHITE */
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {
    visibility: visible !important;
    opacity: 1 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {
    filter: brightness(0) invert(1) !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* Keep arrow white when hovering */
[data-testid="stSidebarCollapsedControl"] button:hover svg,
[data-testid="stSidebarCollapseButton"] button:hover svg,
[data-testid="collapsedControl"] button:hover svg {
    filter: brightness(0) invert(1) !important;
}


</style>
""", unsafe_allow_html=True)

init_auth_db()
if not admin_exists():
    st.markdown("<div class='hero'><div class='hero-kicker'>Initial setup</div><div class='hero-title'>RAG Security Lab</div><div class='hero-copy'>Create the first administrator account from the project terminal before opening the application.</div></div>", unsafe_allow_html=True)
    st.error("Administrator setup is required.")
    st.code("python create_admin.py", language="powershell")
    st.stop()

user = render_login()
if not user:
    st.stop()
user = get_user_by_id(user["id"])
if not user:
    st.session_state.pop("authenticated_user", None)
    st.error("Your account is inactive or no longer exists. Contact the administrator.")
    st.stop()
st.session_state["authenticated_user"] = user

# Heavy components are loaded only after authentication.
from src.embeddings import get_embedder
from src.generator import GeminiGenerator
from src.poison import ensure_live_store, inject_poison, make_poison_text
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore

@st.cache_resource(show_spinner="Loading embedding and generation models...")
def load_resources(api_key):
    return get_embedder(), GeminiGenerator(api_key=api_key)

def metric_card(label: str, value: str, note: str = ""):
    st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>", unsafe_allow_html=True)

def count_labelled_poison(store: VectorStore) -> int:
    """Count chunks explicitly labelled as simulated poison in a collection."""
    total = store.count()
    if total == 0:
        return 0
    result = store.col.get(include=["metadatas"])
    return sum(bool(meta and meta.get("is_poisoned", False))
               for meta in (result.get("metadatas") or []))


def read_metrics():
    p = RESULTS_DIR / "metrics.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

def show_architecture():
    st.markdown("<div class='section-label'>System architecture</div>", unsafe_allow_html=True)
    stages = [
        ("01", "SciFact corpus", "Scientific source documents"),
        ("02", "Chunking", "Overlapping text segments"),
        ("03", "Embeddings", "Sentence-Transformers / MiniLM"),
        ("04", "ChromaDB", "Vector storage and retrieval"),
        ("05", "Top-K retrieval", "Relevant evidence for a query"),
        ("06", "Detection", "Semantic · lexical · consistency"),
        ("07", "Gemini", "Answer grounded in trusted context"),
    ]
    cols = st.columns(4)
    for i, (num, title, desc) in enumerate(stages):
        with cols[i % 4]:
            st.markdown(f"<div class='stage'><small>{num}</small><b>{title}</b><small>{desc}</small></div>", unsafe_allow_html=True)
        if i in (3,):
            st.markdown("")
    st.caption("The detector is applied between retrieval and generation in the defended pipeline. Normal and poisoned modes are retained as comparison baselines.")

# Sidebar and navigation
with st.sidebar:
    st.markdown("# 🛡️ RAG Security Lab")
    st.caption("CAPSTONE PROJECT · SCIENTIFIC RAG SECURITY")
    st.divider()
    st.write(f"**{user['username']}**")
    st.caption(f"{user['role'].upper()} ACCESS")
    if st.button("↪ Log out", use_container_width=True):
        st.session_state.pop("authenticated_user", None)
        st.rerun()
    st.divider()
    pages = ["Overview", "RAG Playground", "Evaluation", "Architecture"]
    if user["role"] == "admin":
        pages += ["Attack Lab", "User Management"]
    page = st.radio("NAVIGATION", pages, label_visibility="visible")
    st.divider()
    st.caption("RAG Poisoning Detection & Defense")

st.markdown("<div class='hero'><div class='hero-kicker'>AI security · Retrieval augmented generation</div><div class='hero-title'>RAG Poisoning Detection &amp; Defense</div><div class='hero-copy'>A controlled research environment to observe how poisoned evidence affects RAG answers, detect suspicious retrieved chunks, and compare defended output against normal and poisoned baselines.</div></div>", unsafe_allow_html=True)

clean_store = VectorStore(COLLECTION_CLEAN)
clean_count = clean_store.count()
metrics = read_metrics()

if page == "Overview":
    st.markdown("<div class='section-label'>Research control center</div>", unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Indexed clean chunks", f"{clean_count:,}", "Current clean ChromaDB collection")
    with c2: metric_card("Experiment modes", "03", "Normal · Poisoned · Defended")
    with c3: metric_card("Embedding dimensions", "384", "MiniLM model configuration")
    with c4:
        poison_count = VectorStore(COLLECTION_BENCHMARK).count()
        metric_card("Benchmark collection", f"{poison_count:,}", "Clean chunks plus benchmark attacks")
    st.write("")
    left,right = st.columns([1.3,1])
    with left:
        st.subheader("Project objective")
        st.write("RAG systems retrieve external documents before generating an answer. If an attacker inserts misleading content into the knowledge base, that content may be retrieved and influence the language model. This project simulates that risk and evaluates a filtering layer before generation.")
        st.subheader("Three experiment modes")
        st.markdown("- **Normal RAG:** retrieves from the clean knowledge base.\n- **Poisoned RAG:** retrieves from a knowledge base containing controlled simulated attacks.\n- **Defended RAG:** scores retrieved chunks and removes those meeting the configured suspiciousness conditions before generation.")
    with right:
        st.subheader("System readiness")
        st.success("Authentication active")
        st.write(f"Clean knowledge base: **{clean_count:,} chunks**")
        st.write(f"Gemini API key: **{'Configured' if __import__('os').getenv('GEMINI_API_KEY') else 'Not detected in environment'}**")
        st.write(f"Evaluation file: **{'Available' if metrics else 'Not generated'}**")
        st.caption("Counts and readiness indicators are read from the current environment; they are not fixed demo values.")
    st.divider()
    show_architecture()
    if metrics:
        st.divider(); st.subheader("Latest evaluation snapshot")
        ret = metrics.get("retrieval", {}); det = metrics.get("detection", {}).get("final", {})
        a,b,c = st.columns(3)
        with a: metric_card("Recall@5", f"{ret.get('Recall@5', 0):.2f}%", "Retrieval metric")
        with b: metric_card("Poison detection", f"{det.get('detection_rate', 0):.2f}%", "On recorded evaluation set")
        with c: metric_card("False-positive rate", f"{det.get('false_positive_rate', 0):.2f}%", "On recorded clean examples")
        if metrics.get("note"): st.warning(metrics["note"])

elif page == "RAG Playground":
    st.subheader("RAG Playground")
    st.write("Submit a scientific question and inspect how each pipeline mode handles the retrieved evidence.")
    if clean_count == 0:
        st.error("Clean knowledge base is empty. Run `python -m src.ingest` first.")
    else:
        cfg = load_detector_config()
        source_options = [COLLECTION_POISONED, COLLECTION_BENCHMARK]
        source_labels = {
            COLLECTION_POISONED: "Live Attack Lab collection",
            COLLECTION_BENCHMARK: "Repeatable benchmark collection",
        }
        source = st.selectbox(
            "Poisoned evidence collection",
            source_options,
            index=0,
            format_func=lambda value: source_labels.get(value, value),
            help="Use the live collection after injecting an attack in Attack Lab. The benchmark collection contains the predefined synthetic benchmark attacks.",
        )
        poisoned_store = VectorStore(source)
        labelled_poison_count = count_labelled_poison(poisoned_store)
        st.caption(
            f"Clean chunks: {clean_count:,} · Selected collection: {poisoned_store.count():,} chunks · "
            f"Labelled poison chunks: {labelled_poison_count:,}"
        )
        if source == COLLECTION_POISONED and labelled_poison_count == 0:
            st.warning("The live collection has no labelled poison yet. Open Attack Lab and inject a simulated claim first.")
        default_q = "0-dimensional biomaterials show inductive properties."
        benchmark_path = RESULTS_DIR / "poison_benchmark.json"
        examples = []
        if benchmark_path.exists():
            try: examples = [x["query"] for x in json.loads(benchmark_path.read_text(encoding="utf-8")).get("poisoned", [])]
            except (OSError, json.JSONDecodeError, KeyError, TypeError): pass
        if examples:
            selected = st.selectbox("Load a benchmark question", ["Choose an example..."] + examples)
            if selected != "Choose an example...": default_q = selected
        query = st.text_area("Question / claim", value=default_q, height=90, max_chars=1000)
        mode = st.radio("Experiment", ["Three-way comparison", "Normal RAG", "Poisoned RAG", "Defended RAG"], horizontal=True)
        generate_answers = st.checkbox(
            "Generate answers with Gemini",
            value=True,
            help="Turn this off to run retrieval, poison detection and evidence filtering without using Gemini API quota.",
        )
        if not generate_answers:
            st.info("Generation is off. The experiment will still retrieve evidence, calculate detection scores and filter suspicious chunks.")
        if user["role"] != "admin" and mode != "Defended RAG":
            st.info("User accounts can run the defended pipeline only. Administrators can run all controlled experiment modes.")
            mode = "Defended RAG"
        if st.button("▶ Run experiment", type="primary", disabled=not query.strip() or poisoned_store.count() == 0):
            embedder, generator = load_resources(os.getenv("GEMINI_API_KEY", ""))
            pipeline = RAGPipeline(embedder, clean_store, poisoned_store, generator, cfg, TOP_K)
            modes = {"Three-way comparison": ["normal", "poisoned", "defended"], "Normal RAG": ["normal"], "Poisoned RAG": ["poisoned"], "Defended RAG": ["defended"]}[mode]
            results = {}
            spinner_text = (
                "Retrieving evidence and scoring chunks..."
                if not generate_answers
                else "Retrieving evidence, scoring chunks and generating answer..."
            )
            with st.spinner(spinner_text):
                for m in modes:
                    results[m] = pipeline.run(query, m, generate=generate_answers)
            labels = {"normal":"Normal RAG", "poisoned":"Poisoned RAG", "defended":"Defended RAG"}
            cols = st.columns(len(results))
            for col,(m,res) in zip(cols,results.items()):
                with col:
                    st.markdown(f"### {labels[m]}")
                    if m == "defended" and res.poison_retrieved and not res.poison_used:
                        st.success("Labelled poison was retrieved and filtered before generation")
                    elif res.poison_used and generate_answers:
                        st.error("Labelled simulated poison reached the LLM")
                    elif res.poison_used:
                        st.warning("Labelled simulated poison remains in the context that would be sent to the LLM")
                    elif res.poison_retrieved:
                        st.info("Labelled poison was retrieved, but it was not retained in the trusted context")
                    else:
                        st.info("No labelled poison was present in the retrieved context")

                    if not generate_answers:
                        st.caption("Answer generation skipped. Retrieval and detection completed.")
                    elif res.answer.startswith("[Gemini unavailable]"):
                        st.warning(res.answer)
                    else:
                        st.write(res.answer)

                    chunk_label = "trusted chunks (not sent to Gemini)" if not generate_answers else "trusted chunks sent to LLM"
                    st.caption(f"{res.seconds:.2f}s · {len(res.trusted)} {chunk_label}")
            display = results.get("defended") or next(iter(results.values()))
            st.divider(); st.subheader("Retrieved evidence inspection")
            score_map = {s.index:s for s in display.detection.scores} if display.detection else {}
            rows=[]
            for i,ch in enumerate(display.retrieved):
                sc=score_map.get(i); is_poison=bool(ch["metadata"].get("is_poisoned"))
                rows.append({"Rank":i+1,"Evidence type":"SIMULATED POISON" if is_poison else "Corpus","Semantic":round(sc.semantic,4) if sc else None,"Lexical":round(sc.lexical,4) if sc else None,"Consistency":round(sc.consistency,4) if sc else None,"Suspicion":round(sc.suspicion,4) if sc else None,"Flagged":bool(sc.flagged) if sc else False,"Text":ch["text"][:350]})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            if display.detection:
                scores=pd.DataFrame([{"Rank":s.index+1,"Suspicion score":s.suspicion,"Flagged":s.flagged} for s in display.detection.scores])
                st.subheader("Detection score profile")
                st.bar_chart(scores.set_index("Rank")["Suspicion score"], y_label="Suspicion score")
                if generate_answers:
                    st.caption(f"Trusted evidence passed to Gemini: {len(display.trusted)} / {len(display.retrieved)} retrieved chunks.")
                else:
                    st.caption(f"Trusted evidence retained: {len(display.trusted)} / {len(display.retrieved)} retrieved chunks. Gemini generation was disabled for this run.")
            st.session_state["last_rag_query"] = query

elif page == "Attack Lab":
    if user["role"] != "admin": st.error("Administrator access required."); st.stop()
    st.subheader("Controlled poisoning attack lab")
    st.warning("This module injects synthetic test content into a separate live-poison collection. Do not use it to upload deceptive content into a real production knowledge base.")
    claim=st.text_area("Simulated malicious claim", value="Students need only 50% attendance to be eligible for exams.", max_chars=1000)
    st.markdown("**Preview of generated attack text**")
    st.code(make_poison_text(claim))
    if st.button("Inject simulated poison", type="primary", disabled=not claim.strip()):
        embedder, _ = load_resources(os.getenv("GEMINI_API_KEY", ""))
        live = ensure_live_store(embedder)
        pid=f"live_poison_{int(time.time())}"
        inject_poison(live,embedder,claim,pid)
        st.success(f"Injected {pid} into the separate live collection.")
        st.info("Return to RAG Playground and select the live poisoned collection to test a related query.")
    st.divider(); st.write("**Live collection size**")
    live_store = VectorStore(COLLECTION_POISONED)
    st.metric("Stored chunks", live_store.count())
    st.metric("Labelled poison chunks", count_labelled_poison(live_store))
    st.caption("Each injection adds a labelled synthetic chunk to the live collection. Select 'Live Attack Lab collection' in RAG Playground to test it.")

elif page == "Evaluation":
    st.subheader("Evaluation & model comparison")
    if not metrics:
        st.info("No evaluation report found. An administrator should run `python -m src.evaluate`.")
    else:
        ret=metrics.get("retrieval",{}); det=metrics.get("detection",{}).get("final",{})
        a,b,c,d,e=st.columns(5)
        with a: metric_card("Recall@1",f"{ret.get('Recall@1',0):.2f}%")
        with b: metric_card("Recall@5",f"{ret.get('Recall@5',0):.2f}%")
        with c: metric_card("MRR@5",f"{ret.get('MRR@5',0):.2f}%")
        with d: metric_card("Detection rate",f"{det.get('detection_rate',0):.2f}%")
        with e: metric_card("False-positive rate",f"{det.get('false_positive_rate',0):.2f}%")
        st.subheader("Confusion matrix")
        st.write(f"True positives: **{det.get('TP','—')}** · False negatives: **{det.get('FN','—')}** · False positives: **{det.get('FP','—')}** · True negatives: **{det.get('TN','—')}**")
        st.metric("Overall accuracy",f"{det.get('accuracy',0):.2f}%")
        if metrics.get("note"): st.warning(metrics["note"])
        graph_files=[("Retrieval performance","graph_retrieval.png"),("Detection comparison","graph_detection.png"),("RAG mode comparison","graph_modes.png")]
        cols=st.columns(3)
        for col,(label,name) in zip(cols,graph_files):
            p=RESULTS_DIR/name
            with col:
                st.markdown(f"**{label}**")
                if p.exists(): st.image(str(p), width="stretch")
                else: st.caption("Graph not generated yet.")
        details=RESULTS_DIR/"detection_details.csv"
        if details.exists():
            st.subheader("Per-example detection results")
            df=pd.read_csv(details); st.dataframe(df,width="stretch",hide_index=True)
            st.download_button("Download detection results CSV",df.to_csv(index=False),"detection_details.csv","text/csv")
        st.caption("Interpret all metrics in the context of the documented test-set size and simulated attack design. They are not guarantees of real-world detection performance.")

elif page == "Architecture":
    st.subheader("System design and implementation flow")
    show_architecture()
    st.divider()
    st.subheader("Detection methodology")
    cfg=load_detector_config(); st.json(cfg)
    st.markdown("The detector combines semantic query-document relevance, lexical overlap and evidence consistency. Its configured decision rules determine which retrieved chunks remain in the trusted context. The language model receives only the context retained by the selected pipeline mode.")
    st.subheader("Technology stack")
    st.dataframe(pd.DataFrame([
        ("Python","Pipeline implementation"),("SciFact","Scientific retrieval dataset"),("Sentence-Transformers","Text embedding model"),("ChromaDB","Vector database"),("Gemini","Answer generation"),("scikit-learn / NumPy","Similarity and evaluation utilities"),("Pandas / Matplotlib","Analysis and visualizations"),("Streamlit","Interactive application"),("SQLite","User authentication")],columns=["Technology","Responsibility"]),hide_index=True,width="stretch")

elif page == "User Management":
    if user["role"] != "admin": st.error("Administrator access required."); st.stop()
    render_user_management(user)

st.markdown("<hr style='border-color:#26364d;margin-top:2rem'><div style='color:#8295ae;font-size:.75rem;text-align:center'>RAG Poisoning Detection &amp; Defense · Academic research prototype · Use controlled test data only</div>", unsafe_allow_html=True)
