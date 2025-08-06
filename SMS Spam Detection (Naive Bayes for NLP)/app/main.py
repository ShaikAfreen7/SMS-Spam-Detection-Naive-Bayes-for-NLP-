from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
import pandas as pd
import io
from src.infer import predict_texts

app = FastAPI(title="SMS Spam Detection — Naive Bayes")

@app.get("/", response_class=HTMLResponse)
async def index():
    html = open("app/templates/index.html", "r", encoding="utf-8").read()
    return HTMLResponse(html)

@app.post("/predict_text")
async def predict_text(text: str = Form(...)):
    preds, proba = predict_texts([text])
    out = {"prediction": int(preds[0])}  # 0=ham,1=spam
    if proba is not None:
        out["spam_probability"] = float(proba[0])
    return JSONResponse(out)

@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    if 'text' not in df.columns:
        return {"error": "CSV must contain a 'text' column."}
    preds, proba = predict_texts(df['text'].astype(str).tolist())
    res = {"n_rows": len(df), "predictions": preds}
    if proba is not None:
        res["spam_probability"] = proba
    return JSONResponse(res)



## pip install python-multipart
## python -m uvicorn app.main:app --reload
