"""Experiments.
  python evaluate.py dev [--model NAME]   sweep one factor at a time on the 16 dev questions (auto-scored)
  python evaluate.py test                 run both systems on the 40 held-out test questions
  python evaluate.py score                results table from the hand grades in results/grades.csv
"""
import argparse
import csv
import json
import re
import time
from statistics import mean

from assistant import BASELINE, MODEL, REFUSAL, ROOT, LLM, Index, messages

OUT = ROOT / "results"
REFUSED = re.compile(r"don.t know|do not know|does not (contain|provide|mention|specify)|not (mentioned|provided|specified) in", re.I)


def questions(split):
    rows = map(json.loads, (ROOT / "questions.jsonl").read_text("utf-8").splitlines())
    return [r for r in rows if r["split"] == split]


def auto_grade(q, answer):
    """Keyword check, used only for dev tuning. Test answers are graded by hand."""
    if REFUSED.search(answer):
        return "refused"
    ok = q["ref"] and all(re.search(k, answer, re.I) for k in q["keys"])
    return "correct" if ok else "wrong"


def dev(model):
    qs, llm, indexes = questions("dev"), LLM(model), {}
    default = dict(chunk=200, k=5, prompt="strict", temp=0.0)  # sweep starting point, the final system uses k=8
    runs = [("baseline", None), ("no retrieval, told to refuse", "refuse"), ("default", default)]
    if model == MODEL:
        runs += [(f"{f}={v}", {**default, f: v}) for f, vs in
                 [("chunk", (100, 400)), ("k", (1, 3, 8)), ("prompt", ("plain", "quote")), ("temp", (0.7,))] for v in vs]
    embedder, rows, log = None, [], []
    for name, cfg in runs:
        if isinstance(cfg, dict):
            if cfg["chunk"] not in indexes:
                indexes[cfg["chunk"]] = Index(cfg["chunk"], embedder)
                embedder = indexes[cfg["chunk"]].embedder
            hits = [indexes[cfg["chunk"]].search(q["q"], cfg["k"]) for q in qs]
            batch = [messages(q["q"], h, cfg["prompt"]) for q, h in zip(qs, hits)]
            found = mean(any(s == q["source"] and all(re.search(k, t, re.I) for k in q["keys"]) for s, t, _ in h)
                         for q, h in zip(qs, hits) if q["ref"])
        else:
            batch, found = [messages(q["q"]) for q in qs], None
            if cfg:
                for m in batch:
                    m[0]["content"] = f"{BASELINE} If you are not sure, reply exactly: {REFUSAL} Never guess."
        answers = [a for i in range(0, len(batch), 4)
                   for a in llm.generate(batch[i:i + 4], cfg["temp"] if isinstance(cfg, dict) else 0.0)]
        g = [auto_grade(q, a) for q, a in zip(qs, answers)]
        ans, un = [x for q, x in zip(qs, g) if q["ref"]], [x for q, x in zip(qs, g) if not q["ref"]]
        rows.append({"model": model, "config": name, "correct": f"{ans.count('correct')}/{len(ans)}",
                     "wrong": f"{g.count('wrong')}/{len(g)}", "correct_refusals": f"{un.count('refused')}/{len(un)}",
                     "false_refusals": f"{ans.count('refused')}/{len(ans)}",
                     "retrieval_hit": "" if found is None else f"{found:.0%}"})
        print(rows[-1], flush=True)
        log += [{"config": name, "id": q["id"], "q": q["q"], "grade": x, "answer": a} for q, x, a in zip(qs, g, answers)]
    tag = model.split("/")[-1]
    write_csv(OUT / f"dev_{tag}.csv", rows)
    (OUT / f"dev_{tag}_answers.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), "utf-8")


def test():
    qs, llm, index, rows = questions("test"), LLM(), Index(), []
    for system in ("baseline", "improved"):
        llm.generate([messages("warm up", index.search("warm up") if system == "improved" else None)])
        for q in qs:
            start = time.perf_counter()
            hits = index.search(q["q"]) if system == "improved" else None
            answer = llm.generate([messages(q["q"], hits)])[0]
            rows.append({"id": q["id"], "system": system, "seconds": round(time.perf_counter() - start, 3),
                         "q": q["q"], "ref": q["ref"], "answer": answer,
                         "retrieved": [(s, t.split("\n")[0], round(x, 3)) for s, t, x in hits or []],
                         "source_found": bool(q["ref"]) and any(
                             s == q["source"] and all(re.search(k, t, re.I) for k in q["keys"]) for s, t, _ in hits or [])})
    (OUT / "test_answers.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), "utf-8")


def score():
    """grade is correct / wrong / refused. Strict rule: any false claim about uv makes an answer wrong.
    main_point_right is 1 when the main point is right, even if a false detail was added."""
    runs = {(r["id"], r["system"]): r for r in json.loads((OUT / "test_answers.json").read_text("utf-8"))}
    with open(OUT / "grades.csv", encoding="utf-8", newline="") as f:
        grades = list(csv.DictReader(f))
    assert {(g["id"], g["system"]) for g in grades} == set(runs), "every answer needs exactly one grade"
    assert all(g["grade"] in ("correct", "wrong", "refused") for g in grades)
    rows = []
    for system in ("baseline", "improved"):
        gs = [(runs[g["id"], system]["ref"], g["grade"]) for g in grades if g["system"] == system]
        ans, un = [g for r, g in gs if r], [g for r, g in gs if not r]
        rows.append({"system": system, "accuracy_%": round(100 * ans.count("correct") / len(ans), 1),
                     "accuracy_main_point_%": round(100 * mean(int(g["main_point_right"]) for g in grades
                                                               if g["system"] == system and runs[g["id"], system]["ref"]), 1),
                     "hallucination_%": round(100 * (ans + un).count("wrong") / len(gs), 1),
                     "correct_refusals": f"{un.count('refused')}/{len(un)}",
                     "false_refusals": f"{ans.count('refused')}/{len(ans)}",
                     "avg_seconds": round(mean(r["seconds"] for (_, s), r in runs.items() if s == system), 2)})
        print(rows[-1])
    write_csv(OUT / "results_table.csv", rows)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["dev", "test", "score"])
    ap.add_argument("--model", default=MODEL, help="dev only")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dev(a.model) if a.step == "dev" else test() if a.step == "test" else score()
