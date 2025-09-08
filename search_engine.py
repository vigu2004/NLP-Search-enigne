
from typing import List, Tuple, Optional, Dict
import os, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MiniSearchEngine:
    """
    Mini Search Engine using TF-IDF and cosine similarity.
    - Loads documents from a folder (txt or html).
    - Builds an index (TF-IDF vectors).
    - Searches queries and returns top-N results with scores and snippets.
    """
    def __init__(self, docs_path: str, use_english_stopwords: bool = True):
        self.docs_path = docs_path
        self.doc_names: List[str] = []
        self.raw_docs: List[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_matrix = None
        self._load_documents()
        self._build_index(use_english_stopwords=use_english_stopwords)

    def _read_file(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _strip_html(self, text: str) -> str:
        # basic HTML tag removal
        return re.sub(r"<[^>]+>", " ", text)

    def _load_documents(self) -> None:
        files = [f for f in os.listdir(self.docs_path) if f.lower().endswith((".txt", ".html"))]
        files.sort()
        self.doc_names = files
        for fn in files:
            full = os.path.join(self.docs_path, fn)
            txt = self._read_file(full)
            if fn.lower().endswith(".html"):
                txt = self._strip_html(txt)
            self.raw_docs.append(txt)

    def _build_index(self, use_english_stopwords: bool = True) -> None:
        stop = "english" if use_english_stopwords else None
        self.vectorizer = TfidfVectorizer(stop_words=stop)
        self.doc_matrix = self.vectorizer.fit_transform(self.raw_docs)

    def _make_snippet(self, text: str, query_terms: List[str], window: int = 30) -> str:
        # Find first occurrence of any term; build a short snippet around it
        text_tokens = text.split()
        lower_tokens = [t.lower() for t in text_tokens]
        positions = []
        for term in query_terms:
            term = term.lower()
            for i, tok in enumerate(lower_tokens):
                if term in tok:
                    positions.append(i)
                    break
        if not positions:
            # default snippet start
            start = 0
        else:
            start = max(min(positions) - 5, 0)
        end = min(start + window, len(text_tokens))
        snippet = " ".join(text_tokens[start:end])
        # highlight terms (simple case-insensitive)
        for term in query_terms:
            if not term.strip():
                continue
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            snippet = pattern.sub(lambda m: f"**{m.group(0)}**", snippet)
        return snippet

    def search(self, query: str, top_n: int = 5) -> List[Dict[str, str]]:
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.doc_matrix).ravel()
        order = np.argsort(-sims)
        results = []
        terms = [t for t in re.split(r"\W+", query) if t]
        for idx in order[:top_n]:
            results.append({
                "document": self.doc_names[idx],
                "score": float(sims[idx]),
                "snippet": self._make_snippet(self.raw_docs[idx], terms),
            })
        return results

if __name__ == "__main__":
    # Quick manual test
    docs_path = "sample_docs"
    engine = MiniSearchEngine(docs_path)
    q = "tf-idf cosine similarity search"
    for r in engine.search(q, top_n=5):
        print(r["document"], r["score"], r["snippet"])
