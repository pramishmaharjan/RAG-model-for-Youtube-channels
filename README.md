# RAG Model for YouTube Channels

A Retrieval-Augmented Generation (RAG) system that answers questions about any YouTube channel's video content.

Built with ChromaDB (vector store), Streamlit (UI), and LLMs (Ollama or API-based).

## How it works

1. **Ingest** — Fetches transcripts from YouTube videos via `youtube-transcript-api` with `yt-dlp` fallback
2. **Chunk & Embed** — Splits transcripts into chunks and indexes them into ChromaDB using local embeddings
3. **Retrieve** — Finds the most relevant chunks for a user query
4. **Generate** — Sends context to an LLM (local Ollama or API) for answer generation

## Features

- **Channel-agnostic** — Works with any YouTube channel URL
- **API key input** — Enter your own API key in the UI (OpenAI-compatible endpoints like NVIDIA, OpenAI, etc.)
- **Local fallback** — Works with Ollama for fully offline generation
- **Rate-limit resilient** — Jitter delays + multiple fallback methods bypass YouTube blocking

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Rebuild the vector database

```bash
python index_data.py
```

This reads `.txt` transcript files from `data/` and indexes them into the ChromaDB collection.

## Requirements

- Python 3.10+
- Ollama (optional, for local generation)
- API key from NVIDIA, OpenAI, or other provider (optional, for API generation)

## Project structure

```
├── app.py              # Streamlit app with RAG pipeline
├── index_data.py       # Re-index transcripts into ChromaDB
├── requirements.txt
├── .env                # API keys (gitignored)
├── chroma_db/          # Vector store (gitignored, auto-created)
├── data/               # Transcript files (gitignored, auto-created)
└── README.md
```

## Note

YouTube imposes rate limits on transcript fetching. The app includes jitter delays and multiple fallback methods to mitigate this, but indexing large channels may still hit 429 errors. Already-transcribed videos are cached locally, so subsequent runs skip previously indexed content.
