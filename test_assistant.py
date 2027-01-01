"""Fast checks without a model: python test_assistant.py"""
import json
from assistant import ROOT, chunk, load_chunks

c = chunk("---\ntitle: x\n---\n# A\n\none two\n\n## B\n\n```\n# not a heading\n\nx\n```\n\nthree four five", 4)
assert c == ["A\none two", "A > B\n```\n# not a heading\n\nx\n```", "A > B\nthree four five"], c

# Chunking must not lose source text, at any size used in the experiments.
for size in (100, 200, 400):
    joined = "\n".join(t for _, t in load_chunks(size))
    for f in (ROOT / "sources").glob("*.md"):
        body = f.read_text("utf-8").split("\n---\n", 1)[-1]
        missing = [l for l in body.splitlines() if l.strip() and not l.startswith("#") and l not in joined]
        assert not missing, (size, f.name, missing[:3])

qs = [json.loads(l) for l in (ROOT / "questions.jsonl").read_text("utf-8").splitlines()]
test = [q for q in qs if q["split"] == "test"]
assert len(test) == 40 and sum(q["ref"] is None for q in test) == 10
assert not {q["q"] for q in test} & {q["q"] for q in qs if q["split"] == "dev"}
assert all(q["source"] is None or (ROOT / "sources" / f"{q['source']}.md").exists() for q in qs)
print("ok")
