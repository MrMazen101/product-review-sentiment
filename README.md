# Product Review Sentiment

![tests](https://github.com/MrMazen101/product-review-sentiment/actions/workflows/tests.yml/badge.svg)

Tells whether an English review is positive or negative, and shows the words behind the answer. It has a Streamlit
app and an API.

![Rating four reviews and seeing which words decided each answer](docs/demo.gif)

## Results

Trained on 50,000 IMDB film reviews, and tested on the 20% held out:

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **88.80%** | **88.99%** | **95.74%** |
| SVM (LinearSVC) | 88.40% | 88.50% | 95.42% |
| Naive Bayes | 85.47% | 85.78% | 93.10% |

## Run it

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py       # the app
uvicorn api.app:app --reload         # the API, docs at http://localhost:8000/docs
```

The trained logistic regression is included. The app can also use DistilBERT. For that, run
`pip install -r requirements-train.txt`. The model (about 270 MB) downloads the first time.

## How it works

```mermaid
graph LR
    A[Review] --> B[Clean and lemmatise with spaCy]
    B --> C[TF-IDF word weights]
    C --> D[Logistic regression]
    D --> E[Positive or negative]
    D --> F[Words that decided it]
```

Cleaning keeps words such as "not" and "never", and turns emojis into words.

## Limits

- The model mostly weighs words one by one, so it can miss their meaning together. It rates "Not bad at all, I would
  buy it again" as negative.
- It learned from film reviews, so it knows less about product words.

## Train it again

Install `requirements-train.txt`, save the
[IMDB reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) as
`data/raw/IMDB Dataset.csv`, and run `python main.py`.

| File | Purpose |
|---|---|
| `src/preprocessing.py` | Cleans the text |
| `src/features.py` | TF-IDF word weights |
| `src/train.py`, `src/evaluate.py` | Train and compare the three models |
| `src/predictor.py` | Rates one review and explains it |
| `run_word2vec.py`, `demo_bert.py` | Experiments with Word2Vec and BERT |

## Tests

```bash
pip install pytest
pytest
```
