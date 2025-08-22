# RAG Chatbot: Document-Based AI Assistant

> A powerful RAG (Retrieval-Augmented Generation) chatbot built with Gemini, LangChain, and FAISS that allows you to chat with your own documents.

## 🚀 Features

- **Document Processing**: Support for PDF, DOCX, TXT, and MD files
- **Intelligent Search**: FAISS vector database for fast similarity search
- **AI-Powered Responses**: Google Gemini model for natural language understanding
- **Flexible Interface**: Both CLI and Gradio web interface
- **Session Management**: Upload documents on-the-fly for temporary analysis
- **Memory System**: Conversation history and context preservation

## 🏗️ Architecture

This project implements a complete RAG pipeline:

1. **Document Ingestion** (`ingest.py`): Processes and chunks documents into searchable vectors
2. **Vector Storage** (`retriever.py`): FAISS-based similarity search engine
3. **AI Processing** (`llm.py`): Gemini integration for natural language understanding
4. **Chat Interface** (`chatbot.py`): Core conversation logic with LangChain chains
5. **User Interface** (`ui_gradio.py`): Web-based chat interface

## 📋 Prerequisites

- Python 3.11+
- Google AI Studio API key (free tier available)
- 4GB+ RAM for document processing

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/rag_chatbot.git
   cd rag_chatbot
   ```
   > **Note:** Replace `YOUR_USERNAME` with your actual GitHub username

2. **Set up environment**
   ```bash
   # Create virtual environment
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
   
   # Install dependencies
   pip install -e .
   ```

3. **Configure API key**
   ```bash
   # Set your Google AI Studio API key
   export GOOGLE_API_KEY="your-api-key-here"
   # On Windows: $env:GOOGLE_API_KEY="your-api-key-here"
   ```

## 📚 Usage

### 1. Prepare Your Documents
Place your documents in the `rag_chatbot/data/` folder:
```
rag_chatbot/
├── data/
│   ├── document1.pdf
│   ├── report.docx
│   └── notes.txt
```

### 2. Build Vector Database
```bash
python -m rag_chatbot.ingest --dir rag_chatbot/data --out rag_chatbot/vectorstore
```

### 3. Start Chatting

**Web Interface (Recommended):**
```bash
python -m rag_chatbot.ui_gradio
```
Open your browser and start chatting with your documents!

**Command Line:**
```bash
# Interactive mode
python -m rag_chatbot

# Single question
python -m rag_chatbot --question "What is the main topic of these documents?"
```

## 🔧 Configuration

### Environment Variables
- `GOOGLE_API_KEY`: Your Google AI Studio API key
- `RETRIEVAL_K`: Number of document chunks to retrieve (default: 4)
- `GEMINI_MODEL`: Gemini model to use (default: gemini-1.5-flash)

### Customization
- **Chunk Size**: Modify `chunk_size` in ingest command (default: 1200 characters)
- **Overlap**: Adjust `chunk_overlap` for better context (default: 200 characters)
- **Model**: Change Gemini model in `llm.py`

## 📁 Project Structure

```
rag_chatbot/
├── rag_chatbot/
│   ├── __init__.py          # Package initialization
│   ├── chatbot.py           # Core chat logic
│   ├── ingest.py            # Document processing pipeline
│   ├── llm.py               # AI model integration
│   ├── retriever.py         # Vector search engine
│   ├── ui_gradio.py         # Web interface
│   ├── __main__.py          # CLI interface
│   ├── utilities/           # Memory management
│   └── tools/               # Custom tool examples
├── data/                    # Your documents go here
├── vectorstore/             # Generated FAISS index
├── pyproject.toml           # Dependencies and metadata
└── README.md                # This file
```

## 🎯 How It Works

1. **Document Processing**: Documents are split into chunks and converted to embeddings using Google's text-embedding-004 model
2. **Vector Storage**: Chunks are stored in FAISS for fast similarity search
3. **Query Processing**: User questions are embedded and matched against document chunks
4. **Response Generation**: Relevant chunks are sent to Gemini along with the question for context-aware responses
5. **Memory Management**: Conversation history is maintained for contextual understanding

## 🚨 Troubleshooting

### Common Issues
- **"API key not set"**: Ensure `GOOGLE_API_KEY` environment variable is set
- **"No documents found"**: Check if documents are in the correct folder and ingest was successful
- **PDF loading errors**: Try converting problematic PDFs to DOCX or TXT format

### Performance Tips
- Use smaller chunk sizes for technical documents
- Increase `RETRIEVAL_K` for complex questions
- Process documents in batches for large collections

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [LangChain](https://python.langchain.com/) for the RAG framework
- [Google AI Studio](https://aistudio.google.com/) for Gemini models
- [FAISS](https://github.com/facebookresearch/faiss) for vector similarity search
- [Gradio](https://gradio.app/) for the web interface

---

**Made with ❤️ for document-based AI conversations**


