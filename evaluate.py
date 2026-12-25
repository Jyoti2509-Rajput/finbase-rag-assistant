"""Retrieval hit rate, MRR, answer correctness and abstention."""
import json, time
from app import retrieve, answer, NOT_FOUND

cases = json.load(open("questions.json", encoding="utf-8"))
hit = mrr = correct = known = 0
for c in cases:
    sources = [h["source"] for h in retrieve(c["q"])]
    text = answer(c["q"])["answer"]
    if c["source"]:
        known += 1
        if c["source"] in sources:
            hit += 1
            mrr += 1 / (sources.index(c["source"]) + 1)
        ok = all(x.lower() in text.lower().replace(".0%", "%") for x in c["expect"])
    else:
        ok = NOT_FOUND in text
    correct += ok
    print("PASS" if ok else "FAIL", c["q"], "->", text[:150])
    time.sleep(6)  # stay inside free-tier rate limits
print(f"Hit@8 {hit/known:.2f} | MRR {mrr/known:.2f} | Correct {correct}/{len(cases)}")