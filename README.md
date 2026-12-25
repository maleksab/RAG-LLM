# RAG-LLM
# University Student Guide: IR and RAG_LLM

A search tool and question-answering assistant over 258 French documents from university regulations and programme guides. It offers Boolean, phrase, proximity and TF-IDF search, and uses llama3 (through Ollama) to answer questions from the retrieved documents.

## Project structure

```
RAGstudent/
├── code.py          preprocessing, index, searches, RAG chat
├── app.py           web interface (Streamlit)
├── evaluate.py      P@5, P@10, R@10, F1@10
├── fill_grades.py   draft relevance grades for the current 15 queries
├── data/
│   ├── student_guide_collection.xml
│   ├── queries.boolean.txt
│   └── queries.ranked.txt
└── results/         index, search results and qrels.csv
```

## Installation

You need Python and [Ollama](https://ollama.com).

```powershell
ollama pull llama3
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install nltk ollama streamlit
python -c "import nltk; nltk.download('stopwords')"
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Usage

| Command | What it does |
|---|---|
| `python code.py` | creates `index.txt`, `results.boolean.txt` and `results.ranked.txt` in `results/` |
| `python code.py chat` | same, then lets you ask questions in the terminal |
| `streamlit run app.py --theme.base light` | opens the web interface |
| `python evaluate.py` | evaluates ranked search using `results/qrels.csv` |

Ollama must be running for the chat and the Assistant tab.

## Query formats

Each line starts with the query number.

```
1 inscription en master
2 inscription AND NOT master
3 "attestation provisoire"
4 #5(licence,master)
```

Free text goes in `queries.ranked.txt`. Boolean, phrase and proximity queries go in `queries.boolean.txt`.

## Evaluation after changing the ranked queries

1. Rename the old `results/qrels.csv`.
2. Run `python evaluate.py pool`.
3. Grade each row from 0 (not relevant) to 3 (answers fully).
4. Run `python evaluate.py`.

`fill_grades.py` overwrites grades with AI-proposed ones for the original queries. Do not run it on new queries or on grades you have corrected.

## Methods

- **Preprocessing:** lowercase, split on non-alphanumeric characters, NLTK French stopwords, French Snowball stemmer.
- **Index:** positional inverted index, positions counted after stopword removal.
- **Ranking:** sum of (1 + log10 tf) × log10(N / df) over the query terms.
- **RAG:** the 4 best documents are given to llama3, which answers in French and cites them.

## Limitations

Search matches word stems, not meaning. llama3 can make mistakes, so check answers against the source documents.