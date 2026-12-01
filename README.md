# Self-RAG Agent — Streamlit App

This app wraps the Self-RAG LangGraph pipeline from `self_rag_7.ipynb` in a
Streamlit UI. **No RAG logic or parameters were changed** — the state
schema, prompts, node functions, routing logic, graph wiring, and every
parameter (chunk size 600 / overlap 150, retriever k=4, model
`openai/gpt-oss-120b`, temperature 0, `max_results=5` for Tavily,
`MAX_RETRIES=10`, `MAX_REWRITE_TRIES=3`, `recursion_limit=80`) are exactly
as in the notebook.

The only changes are how inputs are supplied:
- **Groq API key** and **Tavily API key** are entered in the sidebar
  instead of being read from a `.env` file.
- **Source PDFs** are uploaded by the user in the sidebar instead of being
  loaded from a fixed `./documents/` folder.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then in the browser:
1. Enter your Groq API key and Tavily API key in the sidebar.
2. Upload one or more PDF documents.
3. Click **Build Knowledge Base** (this chunks the PDFs, builds embeddings
   with `sentence-transformers/all-MiniLM-L6-v2`, and creates a FAISS
   vector store + compiles the LangGraph agent).
4. Ask a question in the main panel and click **Ask**.
5. Expand **Execution details** to see the same trace info the notebook
   printed (retrieval decision, retrieved/relevant docs, IsSUP grounding
   check + evidence, IsUSE usefulness check, retry counts, etc.).

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to a GitHub repo.
2. On [streamlit.io/cloud](https://streamlit.io/cloud), create a new app
   pointing to that repo/branch and `app.py` as the entry point.
3. No secrets need to be pre-configured — users supply their own Groq and
   Tavily API keys at runtime via the sidebar (nothing is stored server-side).

## Notes

- Embeddings use the public `sentence-transformers/all-MiniLM-L6-v2` model,
  which does not require a Hugging Face token. If you have one set as the
  `HF_TOKEN` environment variable, it will be picked up automatically
  (same as the original notebook), but it isn't required.
- Rebuilding the knowledge base (new PDFs or a fresh session) clears
  previous chat history so retrieval always reflects the current uploads.
