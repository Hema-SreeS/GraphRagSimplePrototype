# Graph RAG vs Traditional RAG — Prototype

A minimal Streamlit app demonstrating why **relationship-aware retrieval (Graph RAG)** outperforms flat document search (Traditional RAG).

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## What It Shows

| Approach | Behaviour |
|---|---|
| **Traditional RAG** | Returns only the single best-matching document via TF-IDF cosine similarity |
| **Graph RAG** | Finds the best match, then traverses a knowledge graph (1–2 hops) to surface connected documents |

Try the query **"GPS signal dropout procedure"** to see the difference.

## Tech Stack

- **Streamlit** — UI
- **scikit-learn** — TF-IDF vectorisation & cosine similarity
- **NetworkX** — Knowledge graph construction & traversal
