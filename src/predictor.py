"""Rate a review with the trained word count model."""
import os

import joblib

from src import config
from src.preprocessing import TextPreprocessor


class SentimentPredictor:
    def __init__(self):
        self.model = joblib.load(os.path.join(config.MODEL_DIR, "best_sentiment_model.pkl"))
        self.vectorizer = joblib.load(os.path.join(config.MODEL_DIR, "tfidf_vectorizer.pkl"))
        self.preprocessor = TextPreprocessor()
        self.words = self.vectorizer.get_feature_names_out()

    def predict(self, review):
        """Return the chance that the review is positive, and how much each known word pushed the answer."""
        features = self.vectorizer.transform([self.preprocessor.clean_text(review)])
        pushes = features.multiply(self.model.coef_[0]).tocoo()
        effect = {self.words[column]: float(push) for column, push in zip(pushes.col, pushes.data)}
        chance = float(self.model.predict_proba(features)[0, 1])
        return chance, dict(sorted(effect.items(), key=lambda item: -abs(item[1])))
