# Three-class Sentiment Analysis

Classify English social posts and reviews as negative, neutral or positive using NLTK preprocessing, TF-IDF and scikit-learn classifiers. A local FastAPI web application and CLI use the saved model. Unknown is an abstention when all features are out of vocabulary, not a fourth trained class.

## Setup (Python 3.11 or 3.12)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
```

The WordNet corpus is required for true lemmatization. `--mode auto` uses WordNet if present and otherwise uses NLTK Snowball stemming (a different operation); `--mode wordnet` requires the corpus. The selected preprocessing mode is stored with the model to prevent inference-time drift. WordNet applies a simple verb/noun heuristic, not POS-aware linguistic analysis.

## Reproduce the included fictional demonstration

```bash
python make_demo.py
python train.py --demo --mode stem
python predict.py --demo --text "Excellent service and friendly staff"
python -m unittest discover -s tests -v
python app.py --demo
```

Open http://127.0.0.1:8000 in a browser. Interactive API documentation: http://127.0.0.1:8000/docs. Close the server with Ctrl+C. Example POST /api/predict body: `{"text":"Excellent service"}`. API rejects empty, invalid or overly long messages and abstains on all-OOV messages. The API is bound to localhost; no external LLM, GPU or credentials are needed. Only load trusted joblib files. Never send personal information or deploy publicly without authentication, TLS, rate limits, privacy review, logging controls and independent performance validation.

## Train on actual data

Source: [TweetEval sentiment task](https://github.com/cardiffnlp/tweeteval/tree/main/datasets/sentiment), based on SemEval Twitter sentiment data. Official source labels 0=negative, 1=neutral, 2=positive. Download failed here due to unavailable network/DNS; real dataset is not included. Follow original data terms and avoid redistributing raw tweets without checking permissions.

```bash
python download_data.py
python train.py --mode wordnet
python predict.py --text "The delivery arrived today"
python app.py
```

If download is blocked, obtain the six official `train`, `val`, `test` text and label files manually and run `python download_data.py --folder PATH_TO_SENTIMENT_FOLDER`. Training retains split membership, removes invalid and conflicting rows and prioritizes test then validation for duplicates. Consequently the cleaned test set may differ from the official benchmark; report these metrics as cleaned-split results, not official leaderboard scores. Validation is reported separately, not used for model selection. The real download and WordNet execution remain unverified here.

## Notebook

Run `jupyter notebook` and open `three_class_sentiment.ipynb`. For real evaluation set `DEMO = False` after downloading the corpus and dataset. The included executed notebook records the fictional demo results. Run scripts from the project root. The saved demo model was created with scikit-learn 1.8.0; retrain if using a different version.

## Approach

Raw text → Unicode normalization, lowercase, URL/mention/HTML removal → tokenization → stop-word removal preserving negation → WordNet lemma or Snowball stem → TF-IDF (unigrams/bigrams) → Logistic Regression or Linear SVM → class prediction. A dummy baseline is also compared. Five-fold stratified CV runs on the training data alone; the pipeline fits TF-IDF independently per fold. Select the best learned model by CV macro F1, then report held-out accuracy and class metrics. Token-length IQR flags are retained, not automatically removed.

## Recorded demonstration results

Original fictional sample messages in `make_demo.py`: 159 raw, 156 clean, two invalid and one duplicate removed. Training 120 (40/class), test 36 (12/class), distinct authored examples. One length outlier retained. Linear SVM selected. Five-fold CV macro F1 0.1832; dummy 0.1667; Logistic Regression 0.1663. Held-out accuracy 77.78% (28/36) and macro F1 0.7632. Negative recall 50%, neutral recall 100%, positive recall 83.33%. The low CV score and the large test/CV gap mean the model is not reliably validated; contrasting and closely related authored examples can create unstable results. The 36-message test is not independent real-world evidence. Do not treat demo results as expected TweetEval performance.

14 tests passed, one WordNet test skipped. Notebook executed successfully. FastAPI TestClient verified valid requests and input errors. The screenshot is rendered with a real API test response, not a live browser-network capture: browser navigation was restricted. Verify local browser interactions before submission.

## Outputs

- `outputs/demo/metrics.json`, `cleaning_log.json`, `classification_report.csv`, `model_comparison.csv`, `test_predictions.csv`, `insights.md`
- Six charts for class distribution, text lengths, CV comparison, confusion matrix, per-class metrics and model feature weights.
- `outputs/demo/web_app_screenshot.png` (rendered UI with actual API response).
- `outputs/demo/sentiment_model.joblib` and test logs.
- Real results appear under `outputs/real/`; review and publish appropriate aggregate results manually, not raw data.

![Application screenshot](outputs/demo/web_app_screenshot.png)

## GitHub submission

Create a public repository `three-class-sentiment-analysis` and run:

```bash
git init
git add .
git commit -m "Three-class sentiment analysis with NLP and FastAPI"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/three-class-sentiment-analysis.git
git push -u origin main
```

Before submitting, run real-data evaluation, confirm WordNet and local UI functionality, update the README with actual results, commit changes and submit the repository URL. Repository publication is not performed by this package.

## References

- https://github.com/cardiffnlp/tweeteval
- https://www.nltk.org/api/nltk.stem.wordnet.html
- https://scikit-learn.org/stable/modules/feature_extraction.html
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://fastapi.tiangolo.com/tutorial/
- https://docs.github.com/en/get-started
