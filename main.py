
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import generate_chat_response

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Initialisation de FastAPI
app = FastAPI(
    title="CareBridge API",
    description="API d'un assistant intelligent d'information médicale",
    version="1.0"
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CAREBRIDGE_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Structure de la question
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    language: Literal["auto", "fr", "tn"] = "auto"


class FeedbackRequest(BaseModel):
    rating: Literal["useful", "not_useful"]

# Route principale
@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "API opérationnelle"}

# Route de conversation
@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="La question ne peut pas être vide."
        )

    try:
        response = generate_chat_response(question, request.language)
        return {
            "question": question,
            **response,
        }

    except Exception:
        logger.exception("Échec de la génération de réponse.")
        raise HTTPException(
            status_code=500,
            detail=(
                "Le service n'a pas pu générer la réponse. "
                "Réessayez plus tard."
            ),
        )


@app.post("/api/feedback")
def feedback(request: FeedbackRequest):
    logger.info("CareBridge response feedback received: %s", request.rating)
    return {"status": "received"}
