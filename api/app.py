from contextlib import asynccontextmanager
from pathlib import Path
import json, re, joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
ROOT=Path(__file__).resolve().parents[1]
models={}
@asynccontextmanager
async def lifespan(app):
    artifact=joblib.load(ROOT/'models/baseline.joblib')
    models['baseline']=(artifact['model'],None,artifact['threshold'])
    for name in ['DistilBERT','BERT','RoBERTa','ALBERT','ELECTRA']:
        folder=ROOT/'models'/name
        if (folder/'threshold.json').exists():
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            models[name]=(AutoModelForSequenceClassification.from_pretrained(folder).eval(),AutoTokenizer.from_pretrained(folder),json.loads((folder/'threshold.json').read_text())['threshold'])
    yield
    models.clear()
app=FastAPI(title='JobGuard AI',lifespan=lifespan)
class Request(BaseModel):
    text:str=Field(min_length=1,max_length=30000)
    model:str|None=None
@app.get('/health')
def health(): return {'status':'ok','models':list(models)}
@app.post('/predict')
def predict(req:Request):
    text=re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',req.text)).strip()
    if not text: raise HTTPException(422,'Text cannot be empty')
    best=ROOT/'results/best.json'
    name=req.model or (json.loads(best.read_text())['model'] if best.exists() else 'baseline')
    if name not in models: raise HTTPException(404,'Model not available')
    m,tok,threshold=models[name]
    if tok is None: p=float(m.predict_proba([text])[0,1])
    else:
        import torch
        with torch.inference_mode(): p=float(m(**tok(text,truncation=True,max_length=256,return_tensors='pt')).logits.softmax(-1)[0,1])
    fake=p>=threshold
    return {'model':name,'label':'FAKE' if fake else 'REAL','confidence':p if fake else 1-p,'fraud_probability':p,'threshold':threshold,'warning':'Model score is not proof of fraud.'}
@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'api/index.html').read_text()
