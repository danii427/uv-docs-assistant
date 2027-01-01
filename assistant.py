"""uv documentation assistant: plain LLM baseline and a retrieval-augmented (RAG) version."""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
REFUSAL = "I don't know based on the uv documentation I have."
CHUNK_WORDS, TOP_K, PROMPT = 200, 8, "strict"  # chosen on the dev questions, see results/

BASELINE = "You are a helpful assistant. Answer the question about uv, the Python package manager."
PROMPTS = {
    "plain": BASELINE + " Use the context.",
    "strict": (
        "You answer questions about uv, the Python package manager, using ONLY the context. "
        "Answer in one to three sentences and copy commands, flags and names exactly as written. "
        f"If the context does not contain the answer, reply exactly: {REFUSAL} Never guess."
    ),
    "quote": (
        "You answer questions about uv, the Python package manager, using ONLY the context. "
        "First write 'Evidence:' and copy the one sentence or command from the context that answers the question. "
        "Then write 'Answer:' and answer in one or two sentences. "
        f"If no sentence in the context answers the question, reply exactly: {REFUSAL} Never guess."
    ),
}


def chunk(text, size):
    """Split markdown into chunks of about `size` words, never crossing a heading, keeping the heading path."""
    chunks, path, paras = [], [], []

    def flush():
        buf = []
        for p in paras + [None]:
            if buf and (p is None or len(" ".join(buf + [p]).split()) > size):
                chunks.append(" > ".join(path) + "\n" + "\n\n".join(buf))
                buf = []
            if p:
                buf.append(p)
        paras.clear()

    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    in_code, para = False, []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"(#+) (.+)", line)
        if (heading or not line.strip()) and not in_code:
            if para:
                paras.append("\n".join(para))
                para = []
            if heading:
                flush()
                path[len(heading[1]) - 1:] = [heading[2]]
        else:
            para.append(line)
    flush()
    return chunks


def load_chunks(size=CHUNK_WORDS):
    return [(f.stem, c) for f in sorted((ROOT / "sources").glob("*.md")) for c in chunk(f.read_text("utf-8"), size)]


class Index:
    def __init__(self, size=CHUNK_WORDS, embedder=None):
        self.embedder = embedder or SentenceTransformer(EMBEDDER)
        self.chunks = load_chunks(size)
        # shortcut: brute-force cosine search, switch to FAISS above ~100k chunks
        self.vectors = self.embedder.encode([c for _, c in self.chunks], normalize_embeddings=True, batch_size=8)

    def search(self, question, k=TOP_K):
        scores = self.vectors @ self.embedder.encode(question, normalize_embeddings=True)
        return [(*self.chunks[i], float(scores[i])) for i in np.argsort(-scores)[:k]]


def messages(question, hits=None, prompt=PROMPT):
    """Baseline when hits is None, otherwise RAG."""
    if hits is None:
        return [{"role": "system", "content": BASELINE}, {"role": "user", "content": question}]
    context = "\n\n".join(f"[{src}]\n{text}" for src, text, _ in hits)
    return [{"role": "system", "content": PROMPTS[prompt]},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]


class LLM:
    def __init__(self, name=MODEL):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()

    def generate(self, batch, temperature=0.0, max_new_tokens=200):
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        sampling = {"do_sample": True, "temperature": temperature} if temperature else {"do_sample": False}
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id, **sampling)
        return [self.tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="*", help="leave empty for interactive mode")
    ap.add_argument("--baseline", action="store_true", help="plain LLM without retrieval")
    args = ap.parse_args()
    llm, index = LLM(), None if args.baseline else Index()

    def ask(q):
        start = time.perf_counter()
        hits = index.search(q) if index else None
        print("\n" + llm.generate([messages(q, hits)])[0])
        if hits:
            print("\nRetrieved from: " + ", ".join(dict.fromkeys(h[0] for h in hits)))
        print(f"({time.perf_counter() - start:.1f} s)")

    if args.question:
        return ask(" ".join(args.question))
    print("Ask about uv. Empty line to quit.")
    while q := input("\n> ").strip():
        ask(q)


if __name__ == "__main__":
    main()
