"""Download official TweetEval sentiment splits; no silent synthetic fallback."""
import argparse
from pathlib import Path
from urllib.request import urlopen
import pandas as pd
BASE='https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment/'
LABELS={0:'negative',1:'neutral',2:'positive'}
def convert(folder=None):
    rows=[]
    for split in ('train','val','test'):
        def read(name):
            if folder: return (Path(folder)/name).read_text(encoding='utf-8').splitlines()
            with urlopen(BASE+name,timeout=30) as r: return r.read().decode('utf-8').splitlines()
        text=read(split+'_text.txt'); labels=read(split+'_labels.txt')
        if len(text)!=len(labels) or not text: raise ValueError(f'Invalid {split} files')
        rows.extend({'text':t,'label':LABELS[int(y)],'split':split} for t,y in zip(text,labels))
    return pd.DataFrame(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--folder',help='Local official sentiment directory'); args=p.parse_args()
    try:
        df=convert(args.folder); Path('data').mkdir(exist_ok=True); df.to_csv('data/tweeteval.csv',index=False); print(df.groupby(['split','label']).size())
    except Exception as e: p.exit(1,f'Dataset unavailable: {e}\nDownload files manually and use --folder.\n')
