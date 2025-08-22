import os
import sys
import asyncio
from typing import List

import gradio as gr

try:
    from . import Chatbot  # type: ignore
except Exception:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from rag_chatbot import Chatbot  # type: ignore


class GradioChatSession:
    def __init__(self):
        self.bot = Chatbot()
        self.user_id = "u1"
        self.chat_id = "c1"

    def set_k(self, k: int):
        os.environ["RETRIEVAL_K"] = str(k)

    def set_uploaded_files(self, files: List[gr.File]):
        paths = [f.name for f in files] if files else []
        self.bot.set_uploaded_files(paths)

    async def ask(self, message: str):
        chunks = []
        async for s in self.bot.chat(self.user_id, self.chat_id, message):
            chunks.append(s)
        return "".join(chunks)

    # vision path removed


def build_ui() -> gr.Blocks:
    session = GradioChatSession()

    with gr.Blocks(title="RAG Chatbot (Gemini + FAISS)") as demo:
        gr.Markdown("**RAG Chatbot** — Belgelerinizden yanıt üretir. Sol taraftan dosya yükleyebilir veya parametreleri ayarlayabilirsiniz.")

        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.Files(label="Dosya yükle (PDF/DOCX/TXT/MD)")
                k_slider = gr.Slider(minimum=1, maximum=10, value=4, step=1, label="RETRIEVAL_K (kaç parça getirilsin)")
                clear_btn = gr.Button("Yüklenen dosyaları temizle")

            with gr.Column(scale=2):
                chat_in = gr.Textbox(label="Soru", placeholder="Belgelerden ne öğrenmek istersiniz?", lines=2)
                chat_out = gr.Textbox(label="Yanıt", lines=10)
                send_btn = gr.Button("Gönder")

        def _on_upload(files):
            session.set_uploaded_files(files)
            return gr.update()

        upload.change(_on_upload, inputs=upload, outputs=[])
        k_slider.change(lambda k: session.set_k(int(k)), inputs=k_slider, outputs=[])
        clear_btn.click(lambda: session.set_uploaded_files([]), inputs=None, outputs=[])

        send_btn.click(fn=session.ask, inputs=chat_in, outputs=chat_out)

    return demo


def main():
    demo = build_ui()
    demo.launch()


if __name__ == "__main__":
    main()


