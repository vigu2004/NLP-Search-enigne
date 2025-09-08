
import os
import streamlit as st
from search_engine import MiniSearchEngine

st.set_page_config(page_title="Mini Search Engine", page_icon="🔎", layout="wide")

st.title("🔎 Mini Search Engine (TF-IDF + Cosine Similarity)")

st.markdown(
    "Type a query below. Results are ranked using TF-IDF vectors and cosine similarity. "
    "Sample docs are bundled, or select your own folder of .txt/.html files."
)

# Controls
col1, col2 = st.columns([2,1])
with col1:
    query = st.text_input("Enter your search query:", value="tf-idf cosine similarity search")
with col2:
    top_n = st.number_input("Top N results", min_value=1, max_value=20, value=5, step=1)

st.divider()

# Option to choose custom docs folder (requires running locally)
st.subheader("📁 Document Source")
sample_path = os.path.join(os.path.dirname(__file__), "sample_docs")
use_sample = st.checkbox("Use bundled sample documents", value=True)
custom_path = st.text_input("Or provide a custom folder path with .txt/.html files:", value=sample_path)

docs_path = sample_path if use_sample else custom_path

# Build/refresh engine
if os.path.isdir(docs_path):
    engine = MiniSearchEngine(docs_path)
    st.success(f"Indexed {len(engine.doc_names)} documents from: {docs_path}")
else:
    st.error("Documents folder not found. Please check the path above.")
    st.stop()

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a query.")
    else:
        results = engine.search(query, top_n=int(top_n))
        if not results:
            st.info("No results found.")
        else:
            for i, r in enumerate(results, start=1):
                with st.container():
                    st.markdown(f"### {i}. {r['document']}  \nScore: `{r['score']:.4f}`")
                    st.markdown(r["snippet"])
                    with st.expander("Show full document"):
                        # Display the full document text
                        full_path = os.path.join(docs_path, r["document"])
                        try:
                            txt = open(full_path, "r", encoding="utf-8", errors="ignore").read()
                        except Exception as e:
                            txt = f"Could not read file: {e}"
                        st.text(txt)
else:
    st.caption("Click **Search** to see results.")
