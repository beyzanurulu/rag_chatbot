import os
from typing import Any, List

from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)


VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")


def get_retriever(embeddings: Any):
    vs = load_vectorstore(embeddings)
    return vs.as_retriever(search_kwargs={"k": int(os.getenv("RETRIEVAL_K", "4"))})


def load_vectorstore(embeddings: Any) -> FAISS:
    if not os.path.isdir(VECTORSTORE_DIR):
        raise RuntimeError(
            "Vectorstore not found. Run the ingestion step first to build FAISS index."
        )
    return FAISS.load_local(
        VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True
    )


def _build_docs_from_paths(paths: List[str]) -> List:
    docs = []
    for path in paths:
        lower = path.lower()
        try:
            if lower.endswith(".pdf"):
                # Try robust first, then fallback
                try:
                    docs.extend(PyMuPDFLoader(path).load())
                except Exception:
                    docs.extend(PyPDFLoader(path).load())
            elif lower.endswith(".docx"):
                docs.extend(Docx2txtLoader(path).load())
            elif lower.endswith(".txt") or lower.endswith(".md"):
                docs.extend(TextLoader(path).load())
        except Exception:
            # Skip bad file but continue
            continue
    return docs


def build_faiss_from_paths(
    paths: List[str], embeddings: Any, chunk_size: int = 1200, chunk_overlap: int = 200
) -> FAISS:
    docs = _build_docs_from_paths(paths)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    return FAISS.from_documents(chunks, embeddings)


