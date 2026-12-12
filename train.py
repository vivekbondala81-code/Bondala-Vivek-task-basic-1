"""Fit text classifiers using training-only CV, then evaluate untouched test data."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold,cross_validate
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
from preprocessing import LABELS,TextTokenizer,wordnet_ready,clean_data

def run(demo=False,mode='auto'):
    mode=('wordnet' if wordnet_ready() else 'stem') if mode=='auto' else mode
    if mode=='wordnet' and not wordnet_ready(): raise ValueError('WordNet unavailable; run python -m nltk.downloader wordnet')
    out=Path('outputs/demo' if demo else 'outputs/real'); out.mkdir(parents=True,exist_ok=True)
    data,log=clean_data(pd.read_csv('data/demo_sentiment.csv' if demo else 'data/tweeteval.csv'))
    tr=data[data.split=='train']; te=data[data.split=='test']; va=data[data.split=='val']
    if min(tr.label.value_counts().reindex(LABELS,fill_value=0))<5 or set(te.label)!=set(LABELS): raise ValueError('Need >=5 training examples and test examples for each class')
    data['tokens']=data.text.map(lambda s:len(TextTokenizer(mode)(s)))
    q=data.tokens.quantile([.25,.75]); log['length_outliers_retained']=int(((data.tokens<q.iloc[0]-1.5*(q.iloc[1]-q.iloc[0]))|(data.tokens>q.iloc[1]+1.5*(q.iloc[1]-q.iloc[0]))).sum())
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    models={'Dummy':DummyClassifier(strategy='most_frequent'),'Logistic Regression':LogisticRegression(max_iter=1000,C=3,class_weight='balanced',random_state=42),'Linear SVM':LinearSVC(C=1,class_weight='balanced',random_state=42,max_iter=5000)}
    pipes={}; rows=[]
    for name,clf in models.items():
        pipe=Pipeline([('tfidf',TfidfVectorizer(tokenizer=TextTokenizer(mode),token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True,max_features=50000)),('model',clf)])
        scores=cross_validate(pipe,tr.text,tr.label,cv=cv,scoring=['accuracy','f1_macro'],error_score='raise')
        rows.append({'model':name,'cv_accuracy':scores['test_accuracy'].mean(),'cv_macro_f1':scores['test_f1_macro'].mean()}); pipes[name]=pipe
    comp=pd.DataFrame(rows).sort_values('cv_macro_f1',ascending=False); best=comp[comp.model!='Dummy'].iloc[0].model
    model=pipes[best].fit(tr.text,tr.label); pred=model.predict(te.text)
    report=pd.DataFrame(classification_report(te.label,pred,labels=LABELS,output_dict=True,zero_division=0)).T
    metrics={'dataset':'original fictional demo' if demo else 'TweetEval (cleaned splits, not official benchmark score)','preprocessing':mode,'selected_model':best,'train':len(tr),'validation':len(va),'test':len(te),'accuracy':accuracy_score(te.label,pred),'macro_f1':f1_score(te.label,pred,labels=LABELS,average='macro'),'cv_macro_f1':float(comp[comp.model==best].cv_macro_f1.iloc[0]),'dummy_cv_macro_f1':float(comp[comp.model=='Dummy'].cv_macro_f1.iloc[0])}
    if len(va): metrics['validation_macro_f1']=f1_score(va.label,model.predict(va.text),labels=LABELS,average='macro',zero_division=0)
    for name,obj in [('metrics',metrics),('cleaning_log',log)]: (out/f'{name}.json').write_text(json.dumps(obj,indent=2))
    comp.to_csv(out/'model_comparison.csv',index=False); report.to_csv(out/'classification_report.csv'); data.to_csv(out/'cleaned_data.csv',index=False)
    te.assign(prediction=pred).to_csv(out/'test_predictions.csv',index=False)
    joblib.dump({'pipeline':model,'metrics':metrics},out/'sentiment_model.joblib')
    def save(name): plt.tight_layout(); plt.savefig(out/name,dpi=130); plt.close()
    data.groupby(['label','split']).size().unstack(fill_value=0).reindex(LABELS).plot.bar(); plt.title('Class counts by split'); plt.ylabel('Messages'); save('01_class_distribution.png')
    data.boxplot(column='tokens',by='label'); plt.suptitle(''); plt.title('Token counts by sentiment'); save('02_text_lengths.png')
    comp.set_index('model')[['cv_accuracy','cv_macro_f1']].plot.bar(rot=15); plt.ylim(0,1); plt.title('Training-only five-fold CV'); save('03_model_comparison.png')
    ConfusionMatrixDisplay.from_predictions(te.label,pred,labels=LABELS,cmap='Blues'); plt.title('Held-out confusion matrix'); save('04_confusion_matrix.png')
    report.loc[LABELS,['precision','recall','f1-score']].plot.bar(rot=0); plt.ylim(0,1); plt.title('Held-out per-class metrics'); save('05_class_metrics.png')
    feature=model.named_steps['tfidf'].get_feature_names_out(); coef=model.named_steps['model'].coef_; classes=model.named_steps['model'].classes_
    fig,axs=plt.subplots(1,3,figsize=(12,4));
    for ax,cl,c in zip(axs,classes,coef):
        idx=np.argsort(c)[-8:]; ax.barh(feature[idx],c[idx]); ax.set_title(cl)
    save('06_top_features.png')
    (out/'insights.md').write_text(f"# Findings\n\n- {len(data)} valid messages; {log['invalid_removed']} invalid and {log['duplicate_rows_removed']} duplicate rows removed.\n- {best} selected using training CV macro F1 ({metrics['cv_macro_f1']:.4f}); dummy baseline {metrics['dummy_cv_macro_f1']:.4f}.\n- Held-out accuracy {metrics['accuracy']:.2%}, macro F1 {metrics['macro_f1']:.4f}.\n- Token-length outliers retained because long messages need not be invalid.\n- Negation tokens are retained; sarcasm and mixed sentiment remain challenging.\n- Dataset: {metrics['dataset']}. Demo metrics do not establish real-world performance.\n")
    print(json.dumps(metrics,indent=2)); return metrics
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--mode',choices=['auto','stem','wordnet'],default='auto'); a=p.parse_args(); run(a.demo,a.mode)
