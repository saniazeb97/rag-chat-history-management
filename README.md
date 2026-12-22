# RAG with Chat History for PDF Q&A

A history-aware Retrieval-Augmented Generation (RAG) chatbot for PDFs, built using **FastAPI, Streamlit, LangChain, FAISS, and Ollama**.

Users can upload a PDF, ask questions, and submit follow-up queries that reference previous conversation turns.

## Features

- PDF text extraction, chunking, and vector indexing.
- Semantic similarity search using FAISS.
- History-aware query reformulation.
- Session-specific chat history management.
- Document-grounded responses and out-of-context handling.
- RAG chain caching for reduced initialization overhead.
- Local LLM inference and embeddings using Ollama.
- Backend logging and response time monitoring.

## Architecture

```
Streamlit Frontend
        |
   FastAPI Backend
        |
        |-- /upload_pdf/
        |     PDF → Chunking → Embeddings → FAISS
        |
        |-- /chat/
              Question + Chat History
                       |
              Query Reformulation
                       |
              FAISS Retrieval
                       |
              LLM Answer Generation
                       |
              Update Chat History
```

The FastAPI backend handles document processing, retrieval, answer generation, and conversation history, while Streamlit provides the user interface.

## Setup

### Installation

```bash
git clone https://github.com/saniazeb97/rag-chat-history-management.git
cd rag-chat-history-management
pip install -r requirements.txt
```

### Configure Ollama

Install [Ollama](https://ollama.com/download) and download the embedding model:

```bash
ollama pull nomic-embed-text
```

Download the generation model configured in `app/services.py` and start Ollama:

```bash
ollama serve
```

### Run the Application

**Start the FastAPI backend:**

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Start the Streamlit frontend in a separate terminal:**

```bash
cd streamlit
streamlit run main.py
```


The system uses previous conversation turns to resolve contextual references and retrieve relevant document information.

**Note:** Conversation history is maintained in memory and is reset when the backend restarts.
