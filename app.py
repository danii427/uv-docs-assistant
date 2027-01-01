"""Web interface: streamlit run app.py"""
import csv
import json
import threading
import time

import streamlit as st

GGUF = ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
DOCS = "https://github.com/astral-sh/uv/blob/0.14.0/docs/"
EXAMPLES = [
    "How do I clear the uv cache only for the ruff package?",
    "How do I create a library project with uv?",
    "Which file wins if I have both uv.toml and pyproject.toml?",
    "How much does a uv enterprise licence cost?",
]

st.set_page_config(page_title="uv docs assistant", page_icon=":material/menu_book:", layout="wide")
with st.spinner("Starting up..."):  # the first import of torch is slow, so show something before it
    from assistant import REFUSAL, ROOT, TOP_K, Index, messages


@st.cache_resource(show_spinner="Loading the language model (first start takes a few minutes)...")
def load_llm():
    import torch
    if torch.cuda.is_available():
        from assistant import LLM
        llm = LLM()
        return "Qwen2.5-1.5B-Instruct, 16-bit, GPU", lambda m: llm.generate([m])[0]
    # Free hosting has no GPU and little memory, so it runs the 4-bit build of the same model.
    from llama_cpp import Llama
    # The host reports all its cores but the app only gets about two. More threads than that stall each other.
    torch.set_num_threads(2)
    # use_mmap=False keeps peak memory near 2.1 GB; mapping the file goes past the host's 2.7 GB limit.
    llm = Llama.from_pretrained(repo_id=GGUF[0], filename=GGUF[1], n_ctx=8192, n_threads=2, n_threads_batch=2,
                                use_mmap=False, verbose=False)
    return "Qwen2.5-1.5B-Instruct, 4-bit, CPU", lambda m: llm.create_chat_completion(
        m, temperature=0.0, max_tokens=200)["choices"][0]["message"]["content"].strip()


@st.cache_resource
def model_lock():
    return threading.Lock()  # all visitors share one model, which handles one question at a time


@st.cache_resource(show_spinner="Indexing the documentation...")
def load_index():
    return Index()


@st.cache_resource
def load_urls():
    return json.loads((ROOT / "sources" / "urls.json").read_text("utf-8"))


def answer(question, use_docs):
    start = time.perf_counter()
    hits = load_index().search(question, TOP_K) if use_docs else None
    with model_lock():
        text = load_llm()[1](messages(question, hits))
    return {"title": "With documentation" if use_docs else "Model only", "text": text, "hits": hits,
            "seconds": time.perf_counter() - start}


def show(result):
    st.caption(f"{result['title']}, {result['seconds']:.1f} s")
    if result["text"].startswith(REFUSAL):
        st.info(result["text"], icon=":material/help:")
    else:
        st.markdown(result["text"])
    if result["hits"] is None:
        st.caption("No sources: this answer comes from the model's memory and may be wrong.")
        return
    with st.expander(f"Passages the model was given ({len(result['hits'])})", icon=":material/description:"):
        for source, text, score in result["hits"]:
            heading, _, body = text.partition("\n")
            st.markdown(f"[{heading}]({DOCS}{load_urls()[source]}) (similarity {score:.2f})")
            st.code(body, language="markdown", wrap_lines=True)


def chat():
    history = st.session_state.setdefault("history", [])
    clicked = None
    if not history:
        st.write("Ask about installing uv, projects, scripts, tools, Python versions, caching or publishing.")
        for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if col.button(example, width="stretch"):
                clicked = example
    for question, results in history:
        render(question, results)
    question = st.chat_input("Ask a question about uv", max_chars=500) or clicked
    if question:
        modes = {"With documentation": [True], "Model only": [False], "Compare both": [False, True]}[st.session_state.mode]
        with st.chat_message("user"):
            st.text(question)
        with st.spinner("Searching the documentation and writing an answer..."):
            results = [answer(question, use_docs) for use_docs in modes]
        history.append((question, results))
        st.rerun()


def render(question, results):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        for col, result in zip(st.columns(len(results)), results):
            with col:
                show(result)


def evaluation():
    with open(ROOT / "results" / "results_table.csv", encoding="utf-8") as f:
        base, improved = csv.DictReader(f)
    st.subheader("40 held-out test questions, 10 with no answer in the sources")
    labels = {"accuracy_%": "Answer accuracy (%)", "hallucination_%": "Hallucination rate (%)",
              "correct_refusals": "Correct refusals", "false_refusals": "Answerable questions refused",
              "avg_seconds": "Average response time (s)"}
    st.table([{"Metric": label, "Model only": base[k], "With documentation": improved[k]} for k, label in labels.items()])
    st.caption("Measured with the 16-bit model on an RTX 4050 laptop GPU. The hosted app runs a 4-bit build on a "
               "shared CPU. It is slower, and in a small check it refused unanswerable questions less often (2 of 5, against 4 of 5).")


with st.sidebar:
    st.title("uv docs assistant")
    st.write("Answers questions about the uv Python package manager from 17 pages of its official documentation "
             "(version 0.14.0), and says so when the pages do not cover something.")
    st.radio("Answer mode", ["With documentation", "Model only", "Compare both"], key="mode")
    if st.button("Clear chat", icon=":material/delete:"):
        st.session_state.history = []
    st.caption("Small models make mistakes. Check a command against the linked page before running it. "
               "Do not type passwords or tokens.")
    model_name = st.empty()

chat_tab, eval_tab = st.tabs(["Ask", "Test results"])
with eval_tab:
    evaluation()
with chat_tab:
    chat()
    model_name.caption(f"Model: {load_llm()[0]}")
