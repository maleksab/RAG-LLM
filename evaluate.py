"""IR evaluation 
python evaluate.py pool  -> creates qrels.csv, to be judged by hand
python evaluate.py       -> computes the measures
"""
import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
QRELS = RESULTS / "qrels.csv"

# Load code.py by path ("import code" would give Python's own module).
spec = importlib.util.spec_from_file_location("engine", HERE / "code.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


def run_setup(docs, queries, stemming=True, stopping=True):
    """Return {query_number: ranked list of docnos} for one configuration."""
    stemmer, stopwords = engine.STEMMER, engine.STOPWORDS
    if not stemming:
        engine.STEMMER = SimpleNamespace(stem=lambda t: t)
    if not stopping:
        engine.STOPWORDS = set()
    index = engine.build_index(docs)
    run = {n: [d for d, _ in engine.ranked_search(index, len(docs), q)]
           for n, q in queries}
    engine.STEMMER, engine.STOPWORDS = stemmer, stopwords
    return run


def measures(ranking, judged, k=10):
    """judged = {docno: grade 0..3}; a grade of 1 or more is relevant."""
    rel = [1 if judged.get(d, 0) > 0 else 0 for d in ranking]
    r = sum(1 for g in judged.values() if g > 0)
    if r == 0:
        return None
    p = sum(rel[:k]) / k
    recall = sum(rel[:k]) / r
    f1 = 2 * p * recall / (p + recall) if p + recall else 0
    return {"P@5": sum(rel[:5]) / 5, "P@10": p, "R@10": recall, "F1@10": f1}


SETUPS = {
    "Stemming + stopping": {},
    "No stemming": {"stemming": False},
    "No stopword removal": {"stopping": False},
}


def make_pool(docs, queries, runs):
    if QRELS.exists():
        sys.exit("qrels.csv already exists. Rename it first to avoid losing your grades.")
    RESULTS.mkdir(exist_ok=True)
    with open(QRELS, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, delimiter=";")
        out.writerow(["query", "docno", "grade", "question", "headline", "text"])
        for n, question in queries:
            pool = sorted({d for run in runs.values() for d in run[n][:10]})
            for d in pool:
                out.writerow([n, d, "", question, docs[d]["headline"],
                              " ".join(docs[d]["text"].split())])
    print("Created qrels.csv. Fill the grade column with 0, 1, 2 or 3.")


def read_qrels():
    with open(QRELS, encoding="utf-8-sig", newline="") as f:
        delimiter = ";" if ";" in f.readline() else ","
        f.seek(0)
        qrels = {}
        for row in csv.DictReader(f, delimiter=delimiter):
            if row["grade"].strip() not in {"0", "1", "2", "3"}:
                sys.exit(f"Missing or invalid grade: query {row['query']}, doc {row['docno']}")
            qrels.setdefault(row["query"], {})[int(row["docno"])] = int(row["grade"])
    return qrels


if __name__ == "__main__":
    docs = engine.load_documents(DATA / "student_guide_collection.xml")
    queries = engine.read_queries(DATA / "queries.ranked.txt")
    runs = {name: run_setup(docs, queries, **options) for name, options in SETUPS.items()}
    if "pool" in sys.argv:
        make_pool(docs, queries, runs)
        sys.exit()
    qrels = read_qrels()
    for name, run in runs.items():
        results = []
        print(f"\n{name}")
        for n, _ in queries:
            m = measures(run[n], qrels.get(n, {}))
            if m is None:
                print(f"  query {n}: no relevant document, skipped")
                continue
            results.append(m)
            print(f"  query {n}: " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
        if results:
            mean = {k: sum(m[k] for m in results) / len(results) for k in results[0]}
            print("  MEAN: " + "  ".join(f"{k}={v:.3f}" for k, v in mean.items()))
