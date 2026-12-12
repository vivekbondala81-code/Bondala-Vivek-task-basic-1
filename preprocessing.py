"""Deterministic text normalization and NLTK token processing."""
import re, unicodedata
from functools import lru_cache
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from nltk.stem import WordNetLemmatizer, SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
LABELS=['negative','neutral','positive']
STOP=set(ENGLISH_STOP_WORDS)-{'not','no','never','nor','none','nothing','neither','very','too','without','against','cannot'}
TOKENIZER=RegexpTokenizer(r"[a-z]+|\d+|[!?]+")
@lru_cache(maxsize=1)
def wordnet_ready():
    try: WordNetLemmatizer().lemmatize('cars'); return True
    except LookupError: return False

def normalize(text):
    if not isinstance(text,str): raise ValueError('Text must be a string')
    text=unicodedata.normalize('NFKC',text).casefold().replace('’',"'")
    text=re.sub(r'https?://\S+|www\.\S+|@\w+',' ',text)
    text=re.sub(r'<[^>]*>',' ',text)
    text=text.replace("can't",'can not').replace("won't",'will not')
    text=re.sub(r"n't\b",' not',text)
    return ' '.join(text.split())

class TextTokenizer:
    """Persist the preprocessing mode alongside the fitted model."""
    def __init__(self, mode='stem'):
        if mode not in ('stem','wordnet'): raise ValueError('Unknown mode')
        self.mode=mode
    def __call__(self,text):
        words=[w for w in TOKENIZER.tokenize(normalize(text)) if w not in STOP]
        if self.mode=='wordnet':
            if not wordnet_ready(): raise RuntimeError('Install NLTK wordnet corpus for this model')
            lem=WordNetLemmatizer()
            return [lem.lemmatize(lem.lemmatize(w,'v'),'n') if w.isalpha() else w for w in words]
        stem=SnowballStemmer('english')
        return [stem.stem(w) if w.isalpha() else w for w in words]

def clean_data(df):
    required={'text','label','split'}
    if not required.issubset(df.columns): raise ValueError('Required columns: text, label, split')
    x=df[list(['text','label','split'])].copy(); raw=len(x)
    x=x[x.text.map(lambda t:isinstance(t,str)) & x.label.isin(LABELS) & x.split.isin(['train','val','test'])].copy()
    x['normalized']=x.text.map(normalize)
    x=x[x.normalized.str.contains(r'[a-z0-9]',regex=True)].copy()
    invalid=raw-len(x)
    conflict=x.groupby('normalized').label.nunique(); bad=set(conflict[conflict>1].index)
    nconf=int(x.normalized.isin(bad).sum()); x=x[~x.normalized.isin(bad)]
    # Prefer test, then validation, then training for identical texts.
    x=x.assign(priority=x.split.map({'test':0,'val':1,'train':2})).sort_values('priority',kind='stable')
    before=len(x); x=x.drop_duplicates('normalized').drop(columns='priority').reset_index(drop=True)
    return x,{'raw':raw,'invalid_removed':invalid,'conflicting_rows_removed':nconf,'duplicate_rows_removed':before-len(x),'cleaned':len(x)}
