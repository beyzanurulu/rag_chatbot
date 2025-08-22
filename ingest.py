import argparse
import glob
import os
from typing import Iterable, List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyMuPDFLoader,  # more robust for many PDFs (requires: pymupdf)
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import FAISS

from .llm import get_embeddings


def _load_pdf_docs(corpus_dir: str) -> List:
    pdf_paths = glob.glob(os.path.join(corpus_dir, "**", "*.pdf"), recursive=True)
    docs: List = []
    failed: List[str] = []
    for pdf_path in pdf_paths:
        try:
            docs.extend(PyMuPDFLoader(pdf_path).load())
            continue
        except Exception:
            pass
        try:
            docs.extend(PyPDFLoader(pdf_path).load())
            continue
        except Exception:
            failed.append(pdf_path)
    if failed:
        print(f"Skipped {len(failed)} PDFs due to load errors. Examples: {failed[:3]}")
    return docs


def _load_docs_from_directory(corpus_dir: str) -> List:
    docs: List = []
    # PDFs (robust per-file attempts)
    docs.extend(_load_pdf_docs(corpus_dir))
    # Other formats via DirectoryLoader
    other_loaders: List[DirectoryLoader] = [
        DirectoryLoader(corpus_dir, glob="**/*.docx", loader_cls=Docx2txtLoader),
        DirectoryLoader(corpus_dir, glob="**/*.txt", loader_cls=TextLoader),
        DirectoryLoader(corpus_dir, glob="**/*.md", loader_cls=TextLoader),
    ]
    for loader in other_loaders:
        try:
            docs.extend(loader.load())
        except Exception:
            pass
    return docs


def build_vectorstore_from_dir(
    corpus_dir: str,
    vectorstore_dir: str,
    embeddings=None,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> None:
    if not os.path.isdir(corpus_dir):
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    if embeddings is None:
        embeddings = get_embeddings()

    docs = _load_docs_from_directory(corpus_dir)
    if not docs:
        raise RuntimeError(
            f"No documents found in {corpus_dir}. Supported: pdf, docx, txt, md"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    vs = FAISS.from_documents(chunks, embeddings)
    os.makedirs(vectorstore_dir, exist_ok=True)
    vs.save_local(vectorstore_dir)


def main():
    parser = argparse.ArgumentParser(description="Build FAISS vectorstore from a folder")
    parser.add_argument(
        "--dir",
        dest="corpus_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "data"),
        help="Path to a folder containing documents (pdf, docx, txt, md)",
    )
    parser.add_argument(
        "--out",
        dest="vectorstore_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "vectorstore"),
        help="Output directory for FAISS index",
    )
    parser.add_argument("--chunk", dest="chunk", type=int, default=1200)
    parser.add_argument("--overlap", dest="overlap", type=int, default=200)

    args = parser.parse_args()

    build_vectorstore_from_dir(
        corpus_dir=args.corpus_dir,
        vectorstore_dir=args.vectorstore_dir,
        embeddings=get_embeddings(),
        chunk_size=args.chunk,
        chunk_overlap=args.overlap,
    )


if __name__ == "__main__":
    main()


