import os
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

DATA_DIR = Path(__file__).parent / "data"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "vsauce_transcripts_v3"

def main():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    ef = embedding_functions.DefaultEmbeddingFunction()
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass
    collection = client.create_collection(name=COLLECTION_NAME, embedding_function=ef)

    txt_files = list(DATA_DIR.glob("*.txt"))
    if not txt_files:
        print("No transcript files found in data/")
        return

    total_chunks = 0
    for fpath in txt_files:
        video_id = fpath.stem
        text = fpath.read_text(encoding="utf-8")
        if len(text) < 100:
            continue
        chunks = [text[i:i+3000] for i in range(0, len(text), 2700)]
        ids = [f"{video_id}_{j}" for j in range(len(chunks))]
        metadatas = [{"video_id": video_id, "url": f"https://youtube.com/watch?v={video_id}"} for _ in chunks]
        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        total_chunks += len(chunks)
        print(f"  {video_id}: {len(chunks)} chunks")

    print(f"\nDone. {total_chunks} chunks indexed across {len(txt_files)} videos.")

if __name__ == "__main__":
    main()
