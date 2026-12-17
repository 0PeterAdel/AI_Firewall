from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from ai_firewall.predict import load_model, predict
from ai_firewall.schemas import Prompt, Prediction

@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.threshold = load_model()
    yield

app = FastAPI(title="AI Firewall", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
def predict_prompt(prompt: Prompt):
    return predict(app.state.model, app.state.threshold, prompt.text)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HTMLResponse(Path(__file__).with_name("index.html").read_text(encoding="utf-8"))
