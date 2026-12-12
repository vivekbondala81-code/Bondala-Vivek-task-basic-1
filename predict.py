"""Inference on a locally trained, trusted model artifact."""
import argparse
import joblib
from preprocessing import normalize

def predict(bundle,text):
    if not isinstance(text,str) or not text.strip() or len(text)>5000: raise ValueError('Provide text of 1–5000 characters')
    if not normalize(text) or not bundle['pipeline'].named_steps['tfidf'].tokenizer(text): raise ValueError('No usable tokens after preprocessing')
    pipe=bundle['pipeline']; pred=pipe.predict([text])[0]
    if not pipe.named_steps['tfidf'].transform([text]).nnz: return {'sentiment':'unknown','note':'No vocabulary match; cannot infer sentiment reliably.'}
    return {'sentiment':str(pred),'note':'Model prediction, not a verified interpretation.'}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--text',required=True); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    try: print(predict(joblib.load('outputs/demo/sentiment_model.joblib' if a.demo else 'outputs/real/sentiment_model.joblib'),a.text))
    except (ValueError,OSError,RuntimeError) as e: p.exit(1,f'{e}\n')
