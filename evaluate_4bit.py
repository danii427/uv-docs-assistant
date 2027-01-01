"""Dev questions on the 4-bit CPU model that the hosted app uses: python evaluate_4bit.py"""
import time
from statistics import mean

from llama_cpp import Llama

from assistant import Index, messages
from evaluate import OUT, auto_grade, questions, write_csv

index = Index()
llm = Llama.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                            n_ctx=8192, n_threads=2, n_threads_batch=2, verbose=False)
rows = []
for q in questions("dev"):
    start = time.perf_counter()
    reply = llm.create_chat_completion(messages(q["q"], index.search(q["q"])), temperature=0.0, max_tokens=200)
    answer = reply["choices"][0]["message"]["content"].strip()
    rows.append({"id": q["id"], "grade": auto_grade(q, answer), "seconds": round(time.perf_counter() - start, 1), "answer": answer})
    print(rows[-1], flush=True)
write_csv(OUT / "dev_4bit_cpu.csv", rows)
print("average seconds", round(mean(r["seconds"] for r in rows), 1))
