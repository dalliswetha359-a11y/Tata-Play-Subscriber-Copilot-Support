"""rag.py -- chunking, vector store (ChromaDB, cosine) and grounded answering for the policy assistant."""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

import llm_client as c

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
_ef = None
_default = None


def get_ef():
    """Return the SentenceTransformer embedding function (all-MiniLM-L6-v2), created once."""
    global _ef
    if _ef is None:
        _ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return _ef


def load_policies():
    """Read the five policy files and return {file name: text}, sorted by file name."""
    out = {}
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(path) as f:
            out[os.path.basename(path)] = f.read()
    return out


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters starting every size-overlap characters.
    A start position is used only while start + overlap < len(text)."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_collection(size=400, overlap=60, name="policies"):
    """Chunk all policy files and store them in an in-memory Chroma collection that uses cosine distance."""
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=get_ef(),
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def get_default():
    """Return the default collection (size 400, overlap 60), building it on first use."""
    global _default
    if _default is None:
        _default = build_collection(400, 60, "policies_default")
    return _default


def retrieve(query, k=3, collection=None):
    """Return the top-k chunks for a query as dicts with source, similarity (1 - cosine distance) and text."""
    col = collection or get_default()
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def answer(question, threshold=None, grounded=True, collection=None):
    """Answer a policy question. Grounded: reject below the similarity threshold without calling the model,
    otherwise send the retrieved context with a 'use only the context' instruction. Ungrounded: no threshold,
    no grounding instruction. Returns {'answer': ..., 'sources': [...]}."""
    hits = retrieve(question, 3, collection)
    sources = [h["source"] for h in hits]
    if grounded and threshold is not None and hits[0]["similarity"] < threshold:
        return {"answer": FALLBACK, "sources": sources}
    if grounded:
        system = ("POLICY ASSISTANT. Answer using only the context below. "
                  "If the context does not contain the answer, say you do not have enough information.")
    else:
        system = "POLICY ASSISTANT. Answer the question."
    blocks = "\n\n".join("[%s]\n%s" % (h["source"], h["text"]) for h in hits)
    user = "CONTEXT:\n" + blocks + "\nQUESTION:\n" + question
    reply = c.call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}])
    return {"answer": reply, "sources": sources}