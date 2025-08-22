import os
import traceback
from typing import Any, AsyncGenerator, Dict, List

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from .llm import get_llm, get_embeddings
from .retriever import get_retriever, load_vectorstore, build_faiss_from_paths
from .utilities import MemoryManager, MessageRole


VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")


class Chatbot:
    def __init__(self):
        self.memory_manager = MemoryManager(memory_dict={}, max_messages=100, verbose=False)
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        # Ensure vectorstore exists (user should run ingest first). If missing, we try to create from data/ folder.
        self._ensure_vectorstore()
        self.retriever = get_retriever(self.embeddings)
        self._uploaded_vs = None  # session-scoped FAISS built from user-uploaded files

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful assistant. Use the provided context to answer the user's question. "
                    "If the answer is not in the context, say you don't know succinctly. Answer in Turkish when the user speaks Turkish.\n\n"
                    "Context:\n{context}",
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )

        self.doc_chain = create_stuff_documents_chain(self.llm, self.prompt)
        self.qa_chain = create_retrieval_chain(self.retriever, self.doc_chain)

    def set_uploaded_files(self, file_paths: List[str], chunk_size: int = 1200, chunk_overlap: int = 200) -> None:
        if not file_paths:
            self._uploaded_vs = None
            return
        self._uploaded_vs = build_faiss_from_paths(
            paths=file_paths,
            embeddings=self.embeddings,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def _get_active_retriever(self):
        if self._uploaded_vs is not None:
            return self._uploaded_vs.as_retriever(search_kwargs={"k": int(os.getenv("RETRIEVAL_K", "4"))})
        return self.retriever

    def _ensure_vectorstore(self) -> None:
        try:
            if not os.path.isdir(VECTORSTORE_DIR):
                os.makedirs(VECTORSTORE_DIR, exist_ok=True)

            # Try load; if fail and data/ exists, auto-ingest
            try:
                FAISS.load_local(VECTORSTORE_DIR, self.embeddings, allow_dangerous_deserialization=True)
            except Exception:
                data_dir = os.path.join(os.path.dirname(__file__), "data")
                if os.path.isdir(data_dir):
                    from .ingest import build_vectorstore_from_dir

                    build_vectorstore_from_dir(
                        corpus_dir=data_dir,
                        vectorstore_dir=VECTORSTORE_DIR,
                        embeddings=self.embeddings,
                    )
        except Exception:
            # Failing to auto-build shouldn't crash initialization; retrieval will error later with a clear message
            pass

    def get_user_chats(self, user_id: str) -> List[str]:
        return self.memory_manager.get_user_chat_list(user_id)

    def get_chat_summary(self, user_id: str, chat_id: str) -> Dict[str, Any]:
        return self.memory_manager.get_chat_summary(user_id, chat_id)

    def clear_chat(self, user_id: str, chat_id: str) -> None:
        self.memory_manager.clear_chat(user_id, chat_id)

    async def chat(
        self,
        user_id: str,
        chat_id: str,
        message: str,
    ) -> AsyncGenerator[str, None]:
        self.memory_manager.add_message(user_id, chat_id, MessageRole.USER, message)

        try:
            chat_history = self.memory_manager.get_langchain_messages(user_id, chat_id)

            # Use session-scoped retriever if uploaded files exist
            active_doc_chain = create_stuff_documents_chain(self.llm, self.prompt)
            active_retriever = self._get_active_retriever()
            active_chain = create_retrieval_chain(active_retriever, active_doc_chain)

            result = active_chain.invoke({
                "input": message,
                "chat_history": chat_history,
            })

            response = result.get("answer") or result.get("output_text") or "Üzgünüm, bu soruya şu an yanıt veremiyorum."
            yield response
            self.memory_manager.add_message(user_id, chat_id, MessageRole.ASSISTANT, response)
        except Exception:
            traceback.print_exc()
            error_message = "Bir hata oluştu. Lütfen daha sonra tekrar deneyin."
            yield error_message
            self.memory_manager.add_message(user_id, chat_id, MessageRole.ASSISTANT, error_message)
