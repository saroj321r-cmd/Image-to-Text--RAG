import csv
from pathlib import Path
from config import OUTPUT_DIR, TOP_K
from pipeline import build_pipeline

def load_tests():
    path = Path(__file__).parent / "data" / "golden_test_set.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def reciprocal_rank(ids, expected):
    for rank, item in enumerate(ids, start=1):
        if item == expected:
            return 1.0 / rank
    return 0.0

def evaluate():
    pipeline = build_pipeline(verbose=False)
    chunks = pipeline["chunks"]
    retriever = pipeline["retriever"]
    tests = load_tests()
    rows = []
    dense_hits = hybrid_hits = dense_rr = hybrid_rr = 0
    for test in tests:
        q, expected = test["question"], test["expected_page"]
        expected = int(expected)
        dense = retriever.naive_search(q, TOP_K)
        hybrid = retriever.hybrid_search(q, TOP_K)
        dense_pages = [str(c["page"]) for c in dense]
        hybrid_pages = [str(c["page"]) for c in hybrid]
        dh = str(expected) in dense_pages
        hh = str(expected) in hybrid_pages
        dense_hits += int(dh); hybrid_hits += int(hh)
        dense_rr += reciprocal_rank(dense_pages, str(expected))
        hybrid_rr += reciprocal_rank(hybrid_pages, str(expected))
        rows.append({
            "question": q, "expected_page": expected,
            "dense_retrieved_pages": ";".join(dense_pages),
            "hybrid_retrieved_pages": ";".join(hybrid_pages),
            "dense_hit_at_k": int(dh), "hybrid_hit_at_k": int(hh)
        })
    n = max(len(tests), 1)
    out = OUTPUT_DIR / "evaluation_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print("\nSTEP 8 | EVALUATION (K={})".format(TOP_K))
    print("-" * 58)
    print(f"{'Metric':<25}{'Dense baseline':>16}{'Hybrid RAG':>16}")
    print(f"{'Hit Rate@K':<25}{dense_hits/n:>16.3f}{hybrid_hits/n:>16.3f}")
    print(f"{'MRR':<25}{dense_rr/n:>16.3f}{hybrid_rr/n:>16.3f}")
    print("\nNote: These are retrieval metrics on a small, editable test set.")
    print("They do not measure answer correctness or faithfulness.")
    print(f"Saved detailed results: {out}")
    print("\nRUN COMPLETE")

if __name__ == "__main__":
    evaluate()
