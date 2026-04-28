from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]

@dataclass
class Settings:
    groq_api_key: str | None = os.getenv('GROQ_API_KEY')
    groq_model: str = os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')
    groq_vision_model: str = os.getenv('GROQ_VISION_MODEL', 'meta-llama/llama-4-scout-17b-16e-instruct')
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'BAAI/bge-large-en-v1.5')
    chunk_size: int = int(os.getenv('CHUNK_SIZE', '500'))
    chunk_overlap: int = int(os.getenv('CHUNK_OVERLAP', '100'))
    collection_name: str = os.getenv('COLLECTION_NAME', 'pdf_documents')
    persist_directory: str = os.getenv('PERSIST_DIRECTORY', str(BASE_DIR / 'chroma_db'))
    upload_directory: str = os.getenv('UPLOAD_DIRECTORY', str(BASE_DIR / 'data' / 'uploads'))
    max_tokens: int = int(os.getenv('MAX_TOKENS', '1024'))
    temperature: float = float(os.getenv('TEMPERATURE', '0.1'))

settings = Settings()
