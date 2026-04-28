# Modular PDF RAG Project

This project converts the notebook pipeline into a modular codebase with these stages:

1. Data Ingestion  
2. Parsing  
3. Chunking  
4. Embedding  
5. Store to Vector DB  
6. User Query  
7. Retrieval  
8. Augmentation + Prompt via LLM  
9. Context-based Answer + Citations  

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
