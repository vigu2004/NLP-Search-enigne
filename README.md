# Mini Search Engine (NLP Participative Learning)

A simple search engine using TF-IDF and cosine similarity.

## Features
- Index 5-10+ text/HTML documents
- Query input
- Cosine-similarity ranking
- Highlighted snippets
- Streamlit UI + CLI demo

## How to Run (UI)
```bash
cd mini_search_engine
pip install -r requirements.txt
streamlit run app.py
```

## How to Run (CLI)
```bash
cd mini_search_engine
python demo_cli.py
```

## Project Structure
- `search_engine.py` – core indexing/search
- `app.py` – Streamlit web UI
- `sample_docs/` – example documents
- `demo_cli.py` – quick demo
- `documentation.pdf` – short write-up for submission

## Extra Ideas
- Search suggestions (prefix matches from the vocabulary)
- Sentiment analysis for result docs
- Export results to CSV
