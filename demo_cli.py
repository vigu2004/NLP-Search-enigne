
# Quick command-line demo (run: python demo_cli.py)
from search_engine import MiniSearchEngine
from pprint import pprint

if __name__ == "__main__":
    engine = MiniSearchEngine("sample_docs")
    q = "search engine tf-idf cosine"
    results = engine.search(q, top_n=5)
    pprint(results)
