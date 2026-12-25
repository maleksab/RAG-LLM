"""Search engine and RAG assistant for a university student guide.

The module preprocesses French documents, builds a positional inverted index,
and supports Boolean, phrase, proximity and TF-IDF ranked retrieval. A chat
mode answers questions with llama3, based on the retrieved documents.

Usage:
    python code.py         build the index and run the query files
    python code.py chat    do the same, then start an interactive chat
"""
import math
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET

# This file shares its name with the standard library module "code". Removing
# its folder from the import path ensures libraries load the standard module.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]

# Input files are read from DATA; generated files are written to RESULTS.
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")

from nltk.corpus import stopwords
from nltk.stem.snowball import FrenchStemmer

# Loaded once and shared by document and query preprocessing.
STOPWORDS = set(stopwords.words("french"))
STEMMER = FrenchStemmer()


# ---------------------------------------------------------------------------
# Loading and preprocessing
# ---------------------------------------------------------------------------

def load_documents(path):
    """Read the XML collection.

    Returns {docno: {"headline", "text", "source", "page"}}.
    """
    docs = {}
    for doc in ET.parse(path).getroot().findall("DOC"):
        docno = int(doc.findtext("DOCNO"))
        docs[docno] = {
            name.lower(): (doc.findtext(name) or "").strip()
            for name in ("HEADLINE", "TEXT", "SOURCE", "PAGE")
        }
    return docs


def tokenize(text):
    """Lowercase the text and extract runs of letters and digits."""
    # NFC gives accented characters a single, consistent representation.
    text = unicodedata.normalize("NFC", text.lower())
    return re.findall(r"[^\W_]+", text)


def preprocess(text):
    """Turn raw text into index terms: tokenize, remove stopwords, stem."""
    return [STEMMER.stem(t) for t in tokenize(text) if t not in STOPWORDS]


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_index(docs):
    """Build a positional inverted index: {term: {docno: [positions]}}."""
    index = {}
    for docno, doc in docs.items():
        terms = preprocess(doc["headline"] + " " + doc["text"])
        # Positions start at 1 and are counted after stopword removal.
        for position, term in enumerate(terms, start=1):
            index.setdefault(term, {}).setdefault(docno, []).append(position)
    return index


def save_index(index, path):
    """Write the index as text.

    Each term is followed by its document frequency, then by one
    tab-indented line of positions per document.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for term in sorted(index):
            postings = index[term]
            f.write(f"{term}:{len(postings)}\n")
            for docno in sorted(postings):
                positions = ",".join(map(str, postings[docno]))
                f.write(f"\t{docno}: {positions}\n")


# ---------------------------------------------------------------------------
# Boolean, phrase and proximity search
# ---------------------------------------------------------------------------

def phrase_search(index, text):
    """Return the documents where the terms of the text appear consecutively.

    A single word is treated as a phrase of length one.
    """
    terms = preprocess(text)
    if not terms:
        return set()
    result = set()
    for docno, positions in index.get(terms[0], {}).items():
        # Check, from each occurrence of the first term, that the others follow.
        for start in positions:
            if all(start + i in index.get(t, {}).get(docno, [])
                   for i, t in enumerate(terms[1:], start=1)):
                result.add(docno)
                break
    return result


def proximity_search(index, distance, word1, word2):
    """Return the documents where two words are close to each other.

    The words may appear in either order, at most `distance` positions apart.
    """
    terms1, terms2 = preprocess(word1), preprocess(word2)
    if not terms1 or not terms2:
        return set()
    post1 = index.get(terms1[0], {})
    post2 = index.get(terms2[0], {})
    # Only documents containing both terms can match.
    return {
        docno for docno in post1.keys() & post2.keys()
        if any(abs(a - b) <= distance
               for a in post1[docno] for b in post2[docno])
    }


def boolean_search(index, all_docs, query):
    """Evaluate a query with AND, OR, NOT, "phrases" or #n(word1,word2).

    The query is split at its operator and each side is evaluated recursively.
    """
    query = query.strip()
    if " AND " in query:
        left, right = query.split(" AND ", 1)
        return (boolean_search(index, all_docs, left)
                & boolean_search(index, all_docs, right))
    if " OR " in query:
        left, right = query.split(" OR ", 1)
        return (boolean_search(index, all_docs, left)
                | boolean_search(index, all_docs, right))
    if query.startswith("NOT "):
        return all_docs - boolean_search(index, all_docs, query[4:])
    # Proximity syntax, for example #5(licence,master).
    match = re.fullmatch(r"#(\d+)\(\s*(.+?)\s*,\s*(.+?)\s*\)", query)
    if match:
        distance, word1, word2 = match.groups()
        return proximity_search(index, int(distance), word1, word2)
    return phrase_search(index, query.strip('"'))


def read_queries(path):
    """Read a query file with one "number query" pair per line."""
    # "utf-8-sig" ignores the byte order mark that some editors add.
    with open(path, encoding="utf-8-sig") as f:
        return [line.strip().split(" ", 1) for line in f if line.strip()]


def run_boolean(index, all_docs, queries_path, output_path):
    """Run all Boolean queries and save "query,docno" lines."""
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        for number, query in read_queries(queries_path):
            results = sorted(boolean_search(index, all_docs, query))
            print(f"Query {number}: {query} -> {len(results)} documents")
            for docno in results:
                f.write(f"{number},{docno}\n")


# ---------------------------------------------------------------------------
# Ranked retrieval
# ---------------------------------------------------------------------------

def ranked_search(index, n_docs, query, top=150):
    """Rank documents by TF-IDF.

    score = sum over query terms of (1 + log10 tf) * log10(N / df)

    Returns a list of (docno, score) pairs, best first.
    """
    scores = {}
    for term in preprocess(query):
        postings = index.get(term, {})
        if not postings:
            continue
        # Rare terms receive a higher weight.
        idf = math.log10(n_docs / len(postings))
        for docno, positions in postings.items():
            weight = (1 + math.log10(len(positions))) * idf
            scores[docno] = scores.get(docno, 0) + weight
    # Highest score first; ties are ordered by document number.
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top]


def run_ranked(index, n_docs, queries_path, output_path):
    """Run all ranked queries and save "query,docno,score" lines."""
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        for number, query in read_queries(queries_path):
            for docno, score in ranked_search(index, n_docs, query):
                f.write(f"{number},{docno},{score:.4f}\n")


# ---------------------------------------------------------------------------
# Retrieval-Augmented Generation
# ---------------------------------------------------------------------------

def answer(index, docs, question, k=4):
    """Answer a question from the k best documents.

    Returns the answer text and the numbers of the documents used as context.
    """
    # Imported here so that indexing and search work without Ollama.
    import ollama

    # Step 1: retrieve.
    found = ranked_search(index, len(docs), question, top=k)
    if not found:
        return "Aucun document trouvé.", []

    # Step 2: augment the prompt with the retrieved documents.
    context = "\n\n".join(
        f"[{d}] {docs[d]['headline']}\n{docs[d]['text']}" for d, _ in found
    )
    system = (
        "Tu es un guide pour les étudiants universitaires. Réponds en français, "
        "uniquement à partir des extraits fournis. Cite le numéro des extraits "
        "utilisés, par exemple [12]. Si la réponse n'y est pas, dis-le."
    )

    # Step 3: generate. A temperature of 0 limits variation between answers.
    reply = ollama.chat(
        model="llama3",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Extraits :\n{context}\n\nQuestion : {question}"},
        ],
        options={"temperature": 0},
    )
    return reply["message"]["content"], [d for d, _ in found]


def chat(index, docs):
    """Ask questions in the terminal until an empty line is entered."""
    while True:
        question = input("\nQuestion (Entrée pour quitter) : ").strip()
        if not question:
            break
        text, sources = answer(index, docs, question)
        print(text)
        for d in sources:
            print(f"  [{d}] {docs[d]['source']}, page {docs[d]['page']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    docs = load_documents(os.path.join(DATA, "student_guide_collection.xml"))
    index = build_index(docs)
    save_index(index, os.path.join(RESULTS, "index.txt"))
    print(len(docs), "documents,", len(index), "terms")
    run_boolean(index, set(docs),
                os.path.join(DATA, "queries.boolean.txt"),
                os.path.join(RESULTS, "results.boolean.txt"))
    run_ranked(index, len(docs),
               os.path.join(DATA, "queries.ranked.txt"),
               os.path.join(RESULTS, "results.ranked.txt"))
    if "chat" in sys.argv:
        chat(index, docs)
