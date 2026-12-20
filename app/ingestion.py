import os
import json
import uuid
import hashlib
import logging
from typing import List, Dict
from app.chunking import chunk_text, recursive_char_text_splitting
from app import embeddings, vector_store
from app.config import settings

logger = logging.getLogger("edgeclaw")

# Which file types we accept for now.
ALLOWED_EXTENSIONS = {".txt", ".md"}

# Where to save chunks on disk so you can open and inspect them.
CHUNKS_DIR = os.path.join("data", "chunks")

# A simple in-memory store: every chunk we've ingested this session.
# Each item looks like: {"doc_id", "source", "chunk_id", "text"}

# underscore means The var is intended for internal use in this module
_INGESTED: List[Dict] = []  # -> Means _INGESTED is a list which is expected to stores dicts

def load_document(path: str) -> str:
    """Read a text file from disk and return its contents as a string."""
    _, ext = os.path.splitext(path)   # -> "_" means ignore the 1st val.
    if ext.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

    
def ingest_file(path: str) -> Dict:
    """
    Full ingestion for one file:
    read -> chunk -> store in memory -> save a JSON copy to disk.
    Returns a small summary dictionary.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    text = load_document(path)

    if settings.chunking_strategy == "recursive" :
        pieces = recursive_char_text_splitting(text, settings.chunk_size,
                                                settings.chunk_overlap)
    elif settings.chunking_strategy == "fixed" : 
        pieces = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    else :
        raise ValueError(f"unknown CHUNKING STRATEGY: {settings.chunking_strategy}")

# using hashlib to create doc_id with absolute path of file
    abs_path = os.path.abspath(path)
    doc_id = hashlib.md5(abs_path.encode()).hexdigest()[:8]
    num_records_deleted = vector_store.delete_by_doc_id(doc_id)
    logger.info(f"Number of records deleted by doc_id {doc_id} : {num_records_deleted}")

    source = os.path.basename(path)    # just the filename, e.g. "sample.md"
    records = []

    #enumerate helps here to know which chunk is the 1st, 2nd, or 3rd 
    # by conveniently providing that index as i.
    for i, piece in enumerate(pieces):
        records.append({
            "doc_id": doc_id,
            "source": source,
            "chunk_id": i,
            "text": piece,
            "chunking_strat" : settings.chunking_strategy
        })

    # Remove records in _INGESTED which have same doc_id as current file
    _INGESTED[:] = [x for x in _INGESTED if x.get("doc_id") != doc_id]

    # Add to the in-memory store.
    _INGESTED.extend(records)

    # Also save a copy to disk so you can open it and see the chunks.
    os.makedirs(CHUNKS_DIR, exist_ok=True)
    out_path = os.path.join(CHUNKS_DIR, f"{doc_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    logger.info("Ingested '%s' -> %d chunks (doc_id=%s)", source, len(records), doc_id)

    chunked_texts = []
    for i in range(0, len(records)):
        chunked_texts.append(records[i]["text"])

    embedded_texts = embeddings.embed_texts(chunked_texts)  # returns List[List[float]]
    num_records = vector_store.add_chunks(records , embedded_texts)  #adds to collection and return num of records

    return {
        "doc_id": doc_id,
        "source": source,
        "num_chunks": len(records),
        "saved_to": out_path,
        "num_embedded" : num_records
    }


def get_chunks() -> List[Dict]:
    """Return all chunks ingested so far this session."""
    return _INGESTED