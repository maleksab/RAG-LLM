"""Write DRAFT grades into qrels.csv. Check them by hand before using them."""
import csv
import shutil
from pathlib import Path

PATH = Path(__file__).resolve().parent / "results" / "qrels.csv"

# {query: {docno: grade}} ; every document not listed gets 0.
G = {
    1: {152: 1, 73: 2, 2: 2, 3: 1, 74: 1, 75: 1},
    2: {4: 3, 5: 2, 6: 2, 1: 1, 2: 1, 3: 1},
    3: {79: 2, 73: 1, 76: 1},
    4: {73: 3, 74: 2, 152: 2, 2: 1, 3: 1, 75: 1},
    5: {32: 3, 34: 3, 4: 2, 5: 2, 33: 2, 31: 1},
    6: {258: 3, 171: 2},
    7: {154: 2, 155: 2, 156: 2},
    8: {253: 3, 254: 3, 255: 2, 171: 1},
    9: {162: 1},
    10: {166: 2, 160: 1},
    11: {237: 3, 238: 3, 239: 3, 170: 1},
    12: {154: 3},
    13: {136: 3, 138: 3},
    14: {152: 3, 153: 2},
    15: {157: 2, 158: 2, 159: 2},
}

shutil.copy(PATH, PATH.with_name("qrels_empty_backup.csv"))
with open(PATH, encoding="utf-8-sig", newline="") as f:
    delimiter = ";" if ";" in f.readline() else ","
    f.seek(0)
    reader = csv.DictReader(f, delimiter=delimiter)
    fields, rows = reader.fieldnames, list(reader)

for row in rows:
    row["grade"] = G.get(int(row["query"]), {}).get(int(row["docno"]), 0)

# Relevant documents that no setup put in its top 10.
seen = {(int(r["query"]), int(r["docno"])) for r in rows}
for query, grades in G.items():
    for docno, grade in grades.items():
        if (query, docno) not in seen:
            rows.append({"query": query, "docno": docno, "grade": grade})
            print(f"Added outside the pool: query {query}, document {docno}")

with open(PATH, "w", encoding="utf-8-sig", newline="") as f:
    out = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
    out.writeheader()
    out.writerows(rows)
print("Draft grades written to qrels.csv")
