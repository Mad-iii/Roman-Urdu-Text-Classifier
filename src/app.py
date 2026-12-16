"""Sentiment service for Roman Urdu text.

Backends, chosen at startup:
  * a fine-tuned transformer, if MODEL_DIR points at a saved model (local path or Hub id)
  * otherwise the TF-IDF model in MODEL_PATH (default models/tfidf.joblib), made by train_baseline.py
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
state: dict = {}


class TfidfBackend:
    def __init__(self, path):
        import joblib
        bundle = joblib.load(path)
        self.model, self.labels = bundle["model"], bundle["labels"]
        self.name = f"tfidf:{bundle.get('config', 'unknown')}"

    def predict(self, texts):
        probs = self.model.predict_proba(texts)
        return [{"label": self.labels[int(p.argmax())], "confidence": round(float(p.max()), 4)} for p in probs]


class TransformerBackend:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))
        self.name = f"transformer:{model_dir}"

    def predict(self, texts):
        enc = self.tok(texts, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)
        return [{"label": self.model.config.id2label[int(p.argmax())], "confidence": round(float(p.max()), 4)}
                for p in probs]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = os.getenv("MODEL_DIR")
    if model_dir and (Path(model_dir).exists() or "/" in model_dir and not model_dir.startswith(("/", "."))):
        state["backend"] = TransformerBackend(model_dir)
    else:
        path = Path(os.getenv("MODEL_PATH", "models/tfidf.joblib"))
        if not path.is_file():
            raise RuntimeError(f"No model found at {path}. Run: python src/train_baseline.py")
        state["backend"] = TfidfBackend(path)
    yield
    state.clear()


app = FastAPI(title="Roman Urdu sentiment classifier", lifespan=lifespan)


class Req(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok", "backend": state["backend"].name}


@app.post("/predict")
def predict(req: Req):
    try:
        return {"predictions": state["backend"].predict(req.texts)}
    except Exception as e:  # surface a clean error instead of a stack trace
        raise HTTPException(status_code=500, detail=f"prediction failed: {type(e).__name__}") from e
