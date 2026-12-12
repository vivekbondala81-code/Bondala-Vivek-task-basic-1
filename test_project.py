import unittest,tempfile
from pathlib import Path
import pandas as pd,joblib
from fastapi.testclient import TestClient
from preprocessing import normalize,TextTokenizer,clean_data,wordnet_ready
from download_data import convert
from predict import predict
from app import create_app
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path='outputs/demo/sentiment_model.joblib'; cls.bundle=joblib.load(cls.path); cls.client=TestClient(create_app(cls.path))
    def test_normalize(self): self.assertEqual(normalize('@user I CAN’T like it https://a.co'), 'i can not like it')
    def test_negation(self): self.assertIn('not',TextTokenizer('stem')('I do not like this'))
    def test_stopwords(self): self.assertNotIn('the',TextTokenizer('stem')('the service'))
    def test_wordnet(self):
        if not wordnet_ready(): self.skipTest('WordNet corpus unavailable')
        self.assertIn('car',TextTokenizer('wordnet')('cars'))
    def test_clean(self):
        d,l=clean_data(pd.read_csv('data/demo_sentiment.csv')); self.assertEqual(len(d),156); self.assertEqual(l['invalid_removed'],2); self.assertEqual(l['duplicate_rows_removed'],1)
    def test_conflict(self):
        d=pd.DataFrame([['bad','positive','train'],['bad','negative','test']],columns=['text','label','split']); x,l=clean_data(d); self.assertTrue(x.empty); self.assertEqual(l['conflicting_rows_removed'],2)
    def test_split_leakage(self):
        d=pd.DataFrame([['hello','neutral','train'],['hello','neutral','test']],columns=['text','label','split']); x,_=clean_data(d); self.assertEqual(x.split.tolist(),['test'])
    def test_invalid_schema(self):
        with self.assertRaises(ValueError): clean_data(pd.DataFrame({'x':[1]}))
    def test_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            for s in ['train','val','test']:
                (Path(folder)/(s+'_text.txt')).write_text('example\n'); (Path(folder)/(s+'_labels.txt')).write_text('1\n')
            self.assertEqual(convert(folder).label.tolist(),['neutral']*3)
    def test_prediction(self): self.assertIn(predict(self.bundle,'I love the product')['sentiment'],['positive','negative','neutral'])
    def test_unknown(self): self.assertEqual(predict(self.bundle,'xyzzyqwerty')['sentiment'],'unknown')
    def test_blank(self):
        with self.assertRaises(ValueError): predict(self.bundle,'   ')
    def test_api(self):
        r=self.client.post('/api/predict',json={'text':'Excellent service'}); self.assertEqual(r.status_code,200); self.assertIn('sentiment',r.json()); self.assertIn('fictional',r.json()['dataset'])
    def test_api_invalid(self):
        self.assertEqual(self.client.post('/api/predict',json={'text':12}).status_code,422); self.assertEqual(self.client.post('/api/predict',json={'text':'   '}).status_code,400)
    def test_health(self): self.assertEqual(self.client.get('/health').json()['status'],'ok'); self.assertEqual(self.client.get('/').status_code,200)
