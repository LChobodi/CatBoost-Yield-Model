"""
FastAPI REST service for Smart Agri RAG & CatBoost Yield Prediction.

Run locally with:
    uvicorn api:app --host 127.0.0.1 --port 8000 --reload
"""

from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import COLLECTION_NAME, SUPPORTED_CROPS, SUPPORTED_LANGUAGES
from rag_pipeline import answer_question, get_backend_status
from retrieve_context import _get_collection
from yield_model_service import model_available, predict_yield

app = FastAPI(
    title="Smart Agri RAG & Yield Prediction API",
    version="1.0.0",
    description="Grounded agricultural advisory and schema-validated CatBoost yield estimation.",
)


class YieldRequest(BaseModel):
    crop: str = Field(..., description=f"Supported crops: {', '.join(SUPPORTED_CROPS)}")
    area_ha: float = Field(..., gt=0)
    nitrogen_kg_ha: float = Field(..., ge=0)
    phosphorus_kg_ha: float = Field(..., ge=0)
    potassium_kg_ha: float = Field(..., ge=0)
    soil_ph: float = Field(..., ge=3.0, le=10.0)
    temperature_c: float
    humidity_pct: float = Field(..., ge=0, le=100)
    rainfall_mm: float = Field(..., ge=0)


class QueryFilters(BaseModel):
    crop: Optional[str] = None
    language: str = Field(default="en", description=f"One of {SUPPORTED_LANGUAGES}")
    district: Optional[str] = None
    zone: Optional[str] = None
    season: Optional[str] = None
    irrigation: Optional[str] = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    filters: Optional[QueryFilters] = None
    yield_payload: Optional[YieldRequest] = None
    llm_mode: Literal["auto", "ollama", "gemini", "extractive"] = "auto"
    ollama_model: Optional[str] = None
    offline_only: Optional[bool] = None


@app.get("/health")
def health():
    chunk_count = 0
    vectorstore_ok = False
    try:
        col = _get_collection()
        chunk_count = col.count()
        vectorstore_ok = True
    except Exception:
        pass

    return {
        "status": "ok",
        "vectorstore": {
            "ready": vectorstore_ok,
            "collection": COLLECTION_NAME,
            "chunk_count": chunk_count,
        },
        "yield_model_available": model_available(),
        "backends": get_backend_status(),
    }


@app.post("/predict-yield")
def predict_yield_endpoint(req: YieldRequest):
    result = predict_yield(req.model_dump())
    if not result.get("available"):
        raise HTTPException(status_code=400, detail=result.get("error", "Prediction failed"))
    return result


@app.post("/query")
def query_endpoint(req: QueryRequest):
    filters = req.filters.model_dump() if req.filters else {}
    yield_payload = req.yield_payload.model_dump() if req.yield_payload else None
    return answer_question(
        question=req.question,
        filters=filters,
        yield_payload=yield_payload,
        llm_mode=req.llm_mode,
        ollama_model=req.ollama_model,
        offline_only=req.offline_only,
    )
