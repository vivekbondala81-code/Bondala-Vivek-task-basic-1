"""Local educational API; do not expose to public networks without hardening."""
import argparse
from pathlib import Path
import joblib
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field,StrictStr
from predict import predict
class Request(BaseModel):
    text:StrictStr=Field(min_length=1,max_length=5000)
def create_app(model_path):
    bundle=joblib.load(model_path)
    app=FastAPI(title='Three-class sentiment explorer')
    @app.get('/',response_class=HTMLResponse)
    def index(): return Path(__file__).with_name('static').joinpath('index.html').read_text(encoding='utf-8')
    @app.get('/health')
    def health(): return {'status':'ok','dataset':bundle['metrics']['dataset']}
    @app.post('/api/predict')
    def classify(req:Request):
        try: return {**predict(bundle,req.text),'dataset':bundle['metrics']['dataset']}
        except ValueError as e: raise HTTPException(status_code=400,detail=str(e)) from e
        except RuntimeError as e: raise HTTPException(status_code=503,detail=str(e)) from e
    return app
if __name__=='__main__':
    import uvicorn
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    uvicorn.run(create_app('outputs/demo/sentiment_model.joblib' if a.demo else 'outputs/real/sentiment_model.joblib'),host='127.0.0.1',port=8000)
