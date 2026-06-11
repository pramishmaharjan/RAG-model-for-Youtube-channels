import streamlit as st
import os
import re
import random
import time
import tempfile
import requests
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL
from typing import Optional

load_dotenv(dotenv_path=Path(__file__).parent / ".env")
DB_DIR = Path(__file__).parent / "chroma_db"
DATA_DIR = Path(__file__).parent / "data"
DB_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
CHROMA_COLLECTION = "youtube_rag_v3"

def get_collection():
    ef = embedding_functions.DefaultEmbeddingFunction()
    return chromadb.PersistentClient(path=str(DB_DIR)).get_or_create_collection(
        name=CHROMA_COLLECTION, embedding_function=ef
    )

def collection_stats():
    try:
        c = get_collection()
        count = c.count()
        data = c.get(limit=10000)
        vids = len(set(m.get("video_id", "?") for m in data["metadatas"]))
        return count, vids
    except:
        return 0, 0

def clean_vtt(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and "-->" not in l and "WEBVTT" not in l
             and "Kind:" not in l and "Language:" not in l]
    result = []
    for l in lines:
        if not result or l != result[-1]:
            result.append(l)
    return " ".join(result)

def get_transcript(video_id: str) -> Optional[str]:
    local = DATA_DIR / f"{video_id}.txt"
    if local.exists():
        return local.read_text(encoding="utf-8")
    time.sleep(random.uniform(2, 5))
    try:
        ts = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US"])
        text = " ".join(t["text"] for t in ts)
        local.write_text(text, encoding="utf-8")
        return text
    except:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        opts = {
            "writeautomaticsub": True, "skip_download": True, "quiet": True,
            "outtmpl": f"{tmp}/%(id)s.%(ext)s", "subtitleslangs": ["en"],
            "extractor_args": {"youtube": {"player_client": ["ios", "android"]}},
            "http_headers": {"User-Agent": "Mozilla/5.0"}
        }
        with YoutubeDL(opts) as ydl:
            try:
                ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
                for f in Path(tmp).glob("*.vtt"):
                    text = clean_vtt(f.read_text(encoding="utf-8"))
                    local.write_text(text, encoding="utf-8")
                    return text
            except:
                pass
    return None

def ask_ollama(prompt: str) -> Optional[str]:
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3", "prompt": prompt, "stream": False},
            timeout=30
        )
        resp.raise_for_status()
        return resp.json().get("response")
    except:
        return None

def ask_nvidia(prompt: str, key: str) -> Optional[str]:
    try:
        resp = requests.post(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": "meta/llama-3.2-3b-instruct",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 512
            },
            timeout=90
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except:
        return None

def generate_answer(prompt: str, backend: str, api_key: str = "") -> str:
    if backend == "Ollama (Local)":
        ans = ask_ollama(prompt)
        if ans:
            return ans
        return "Ollama unavailable. Select another backend or start Ollama."
    elif backend == "API":
        if not api_key:
            return "Enter an API key in the sidebar."
        ans = ask_nvidia(prompt, api_key)
        if ans:
            return ans
        return "NVIDIA API request failed. Try again or switch to Ollama."
    return "No backend selected."

st.set_page_config(page_title="YouTube RAG Explorer", page_icon="🧠", layout="wide")
st.title("🧠 YouTube RAG Explorer")
st.markdown("Ask questions about **any YouTube channel** using RAG + LLM.")

chunk_count, vid_count = collection_stats()

with st.sidebar:
    st.header("🔑 LLM Backend")
    backend = st.radio("LLM", ["Ollama (Local)", "API"], index=0)

    nvidia_key = ""
    if backend == "API":
        nvidia_key = st.text_input(
            "Your API", type="password",
            value=os.getenv("NVIDIA_API_KEY", ""),
            help="OpenAI-compatible API key (e.g. NVIDIA, OpenAI, etc.)"
        )
        if not nvidia_key:
            st.warning("Enter an API key.")

    st.divider()
    st.header("📊 Database")
    st.metric("Chunks indexed", chunk_count)
    st.metric("Videos", vid_count)

    st.divider()
    st.header("📥 Index Videos")
    channel_url = st.text_input("YouTube Channel URL", placeholder="https://www.youtube.com/@channel/videos")
    num_videos = st.number_input("Count", min_value=1, max_value=200, value=10)

    if st.button("Index"):
        with st.spinner("Fetching videos..."):
            ydl_opts = {"extract_flat": True, "quiet": True, "playlistend": num_videos,
                        "extractor_args": {"youtube": {"player_client": ["ios", "android"]}}}
            with YoutubeDL(ydl_opts) as ydl:
                try:
                    info = ydl.extract_info(channel_url, download=False)
                    video_ids = [e["id"] for e in info["entries"] if e.get("id")]
                except Exception as e:
                    st.error(f"Channel fetch failed: {e}")
                    video_ids = []
        if video_ids:
            col = get_collection()
            bar = st.progress(0)
            status = st.empty()
            indexed = 0
            for i, vid in enumerate(video_ids):
                status.text(f"[{i+1}/{len(video_ids)}] {vid}")
                if col.get(where={"video_id": vid})["ids"]:
                    bar.progress((i + 1) / len(video_ids))
                    continue
                text = get_transcript(vid)
                if text and len(text) > 200:
                    chunks = [text[j:j+3000] for j in range(0, len(text), 2700)]
                    col.add(
                        documents=chunks,
                        ids=[f"{vid}_{j}" for j in range(len(chunks))],
                        metadatas=[{"video_id": vid, "url": f"https://youtube.com/watch?v={vid}"} for _ in chunks]
                    )
                    indexed += 1
                bar.progress((i + 1) / len(video_ids))
            st.success(f"Indexed {indexed} new videos. Total: {col.count()} chunks.")
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Ask something about this channel..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        col = get_collection()
        results = col.query(query_texts=[query], n_results=5)

        if not results["documents"] or not results["documents"][0]:
            answer = "No matching transcripts found in the database. Index videos first or try a different question."
            sources = []
        else:
            ctx = "\n\n".join(results["documents"][0])
            sources = list(set(m["url"] for m in results["metadatas"][0]))
            prompt = (
                "Answer the question based ONLY on the YouTube transcript snippets below. "
                "If the context doesn't contain the answer, say so.\n\n"
                f"Context:\n{ctx}\n\nQuestion: {query}\n\nAnswer:"
            )
            with st.spinner("Generating answer..."):
                answer = generate_answer(prompt, backend, nvidia_key)

        st.markdown(answer)
        if sources:
            with st.expander("📚 Sources"):
                for s in sources:
                    st.markdown(f"- [{s}]({s})")

    st.session_state.messages.append({"role": "assistant", "content": answer})
