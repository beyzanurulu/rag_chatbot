import os
from typing import Optional

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)


def _require_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Get a free key from Google AI Studio and set it as an environment variable."
        )
    return api_key


def get_llm(model: Optional[str] = None, temperature: float = 0.2):
    _require_api_key()
    # Default back to fast text model
    model_name = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def get_embeddings(model: Optional[str] = None) -> GoogleGenerativeAIEmbeddings:
    _require_api_key()
    embed_model = model or os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
    return GoogleGenerativeAIEmbeddings(model=embed_model)


