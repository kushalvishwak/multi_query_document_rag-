# Modular PDF RAG Project

This project is a modular Retrieval-Augmented Generation (RAG) system designed for processing and querying PDF documents. It transforms a notebook-based pipeline into a structured codebase that handles multi-query document retrieval, enabling efficient and accurate responses to user queries with citations.

The system supports:
- **Multi-Query Approach**: Generates multiple query variations for comprehensive retrieval
- **Modular Architecture**: Separated concerns for ingestion, embedding, retrieval, and generation
- **Agentic Components**: Includes policy agents for specialized document handling
- **Vector Storage**: Uses ChromaDB for efficient vector similarity search

## RAG Pipeline Workflow

```mermaid
graph TD
    A[User Uploads PDF] --> B[Data Ingestion]
    B --> C[Parsing]
    C --> D[Chunking]
    D --> E[Embedding Generation]
    E --> F[Store in ChromaDB Vector Store]
    
    G[User Query] --> H[Multi-Query Generation]
    H --> I[Parallel Retrieval from Vector DB]
    I --> J[Context Augmentation]
    J --> K[LLM Generation]
    K --> L[Answer with Citations]
```

The workflow consists of two main phases:

1. **Ingestion Pipeline**: Processes uploaded PDFs through parsing, chunking, embedding, and storage
2. **Query Pipeline**: Handles user queries by generating multiple queries, retrieving relevant chunks, augmenting context, and generating cited answers

## Project Structure

```text
rag_modular_project/
├── app.py
├── requirements.txt
├── .env.example
├── chroma_db/
├── data/
│   └── uploads/
└── src/
    ├── config/
    │   └── settings.py
    ├── embeddings/
    │   └── manager.py
    ├── ingestion/
    │   ├── chunker.py
    │   └── loaders.py
    ├── llm/
    │   └── groq_client.py
    ├── pipeline/
    │   ├── indexing.py
    │   └── rag_pipeline.py
    ├── retrieval/
    │   └── retriever.py
    ├── utils/
    │   └── file_utils.py
    └── vectorstore/
        └── chroma_store.py
```

## Run

```bash
pip install -r requirements.txt
cp .env.example .env
# update GROQ_API_KEY in .env
streamlit run app.py
```

## Notes

- The code keeps the same notebook logic and reorganizes it into modules.
- The frontend uploads one PDF, indexes it into ChromaDB, and answers questions using the indexed context.
- The vector store is reset for each newly indexed uploaded PDF to keep the session focused on the current file.
