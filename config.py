"""Central configuration for Smart Agri RAG system."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Data & artifact directories
RAW_DOCUMENTS_DIR = BASE_DIR / "data" / "raw_documents"
PROCESSED_CHUNKS_DIR = BASE_DIR / "data" / "processed_chunks"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
MODELS_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "evaluation"
LOGS_DIR = BASE_DIR / "logs"

# Model artifacts (Section 8)
MODEL_PATH = MODELS_DIR / "catboost_yield_model.cbm"
SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
CROP_ENCODING_PATH = MODELS_DIR / "crop_encoding.json"
CALIBRATION_PATH = MODELS_DIR / "calibration.json"
EXAMPLE_IO_PATH = MODELS_DIR / "example_io.json"

# Evaluation & audit logs
TEST_QUESTIONS_PATH = EVALUATION_DIR / "test_questions.csv"
AUDIT_LOG_PATH = LOGS_DIR / "audit.jsonl"

# Token-aware chunking (Section 6: 400-800 tokens, 10-20% overlap)
CHUNK_TOKENS = 450
CHUNK_OVERLAP_TOKENS = 70
MIN_CHUNK_TOKENS = 40

# Retrieval & reranking (Section 7)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 6
RERANK_CANDIDATES = 25
MIN_SIMILARITY = 0.20
HYBRID_VECTOR_WEIGHT = 0.65
HYBRID_BM25_WEIGHT = 0.35

# Offline & local LLM configuration
OFFLINE_MODE = os.environ.get("SMART_AGRI_OFFLINE", "").strip().lower() in ("1", "true", "yes")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "").strip()

# Supported crops (must match [R1] training data)
SUPPORTED_CROPS = [
    "rice",
    "maize",
    "chickpea",
    "jute",
    "coffee",
    "banana",
    "apple",
    "pigeon pea",
    "kidney bean",
    "blackgram",
]

# Alias normalisation: alternate names -> canonical training name
CROP_ALIASES = {
    "paddy": "rice",
    "corn": "maize",
    "gram": "chickpea",
    "bengal gram": "chickpea",
    "black gram": "blackgram",
    "urad": "blackgram",
    "pigeonpea": "pigeon pea",
    "arhar": "pigeon pea",
    "toor": "pigeon pea",
    "kidney beans": "kidney bean",
    "rajma": "kidney bean",
}

SUPPORTED_LANGUAGES = ["en", "si", "ta"]

# ChromaDB collection name & version
COLLECTION_NAME = "smart_agri_documents_v1"
