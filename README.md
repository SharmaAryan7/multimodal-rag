# Multimodal RAG System

A production-ready **Multimodal Retrieval-Augmented Generation (RAG)** application that enables users to upload PDF documents, extract both textual and visual information, build semantic embeddings, and ask natural language questions grounded entirely in the uploaded documents.

The application supports multimodal document understanding by combining text extraction, image captioning, vector search, and Large Language Models into a single interactive Streamlit interface.

---

# Features

-  PDF document ingestion
-  Intelligent text extraction using PyMuPDF
-  Automatic image extraction
-  Table detection
-  Smart document chunking
-  Semantic search using ChromaDB
-  Context-aware retrieval
-  Gemini-powered response generation
-  Vision-language image captioning (Florence-2)
-  Streaming responses
-  Conversation history
-  Source attribution for every answer
-  Interactive Streamlit interface

---

# Tech Stack

## Frontend

- Streamlit

## Backend

- Python
- LangChain
- ChromaDB
- PyMuPDF

## AI Models

### Large Language Model

- Gemini 2.5 Flash

### Vision-Language Model

- Microsoft Florence-2-Large

### Embedding Model

- Google text-embedding-004

---

# System Architecture

```text
                PDF Documents
                      │
                      ▼
         ┌───────────────────────────┐
         │ Document Parsing          │
         │ Text Extraction           │
         │ Image Extraction          │
         │ Table Detection           │
         └───────────────────────────┘
                      │
                      ▼
              Image Captioning
              (Florence-2)
                      │
                      ▼
              Document Chunking
                      │
                      ▼
        Gemini Embedding Generation
                      │
                      ▼
                 ChromaDB
                      │
          Semantic Similarity Search
                      │
                      ▼
           Retrieved Relevant Context
                      │
                      ▼
              Gemini 2.5 Flash
                      │
                      ▼
               Generated Answer
```

---

# Project Structure

```text
multimodal-rag-share/
│
├── src/
│   ├── captioner.py
│   ├── parser.py
│   ├── embedder.py
│   ├── retriever.py
│   ├── rag.py
│   ├── llm_provider.py
│   ├── config.py
│   └── ...
│
├── chroma_db/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

---

# Installation

Clone the repository.

```bash
git clone https://github.com/<your-username>/multimodal-rag.git

cd multimodal-rag
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Create a `.env` file.

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

# Running the Application

Start the application.

```bash
streamlit run app.py
```

The application will be available at:

```
http://localhost:8501
```

---

# Workflow

1. Upload one or more PDF documents.
2. Extract text, tables, and images.
3. Generate captions for extracted visuals.
4. Split content into semantic chunks.
5. Generate embeddings.
6. Store embeddings in ChromaDB.
7. Accept a user query.
8. Retrieve the most relevant chunks.
9. Generate a grounded response using Gemini.
10. Display the answer with source references.

---

# Key Capabilities

- Multimodal document understanding
- Retrieval-Augmented Generation (RAG)
- Semantic vector search
- Image-aware document reasoning
- Context-aware conversations
- Source-grounded responses
- Persistent vector database
- Streaming answer generation

---

# Future Improvements

- OCR support for scanned PDFs
- Hybrid Search (BM25 + Vector Search)
- Metadata filtering
- Multi-user authentication
- Document collections
- Citation highlighting
- Cloud storage integration
- Multi-modal retrieval optimization

---

# Deployment

The application can be deployed on platforms such as:

- Railway
- Streamlit Community Cloud
- Hugging Face Spaces
- Render

Environment variables required:

```env
GOOGLE_API_KEY=
```

---

# License

This project is licensed under the MIT License.
