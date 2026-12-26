import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import SentimentPredictor  # noqa: E402


@pytest.fixture(scope="module")
def predictor():
    return SentimentPredictor()


@pytest.mark.parametrize("review, positive", [
    ("I love it. The best phone I have ever had, and excellent value.", True),
    ("Terrible. It broke after two days and support never answered.", False),
    ("It is not good.", False),
])
def test_obvious_reviews(predictor, review, positive):
    chance, _ = predictor.predict(review)
    assert (chance > 0.5) == positive


def test_words_explain_the_answer(predictor):
    _, effect = predictor.predict("Awful plot, but great music.")
    assert effect["awful"] < 0 < effect["great"]


def test_app_rates_every_example():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()
    answers = {}
    for example in app.selectbox[0].options:
        app.selectbox[0].set_value(example).run()
        assert not app.exception
        answers[example] = app.metric[0].value.split()[0]
    assert answers["Happy customer"] == "Positive"
    assert answers["Angry customer"] == "Negative"


def test_unknown_words_and_empty_reviews_are_handled():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()
    for review in ("", "zzzqq"):
        app.text_area[0].set_value(review).run()
        assert not app.exception and app.info and not app.metric
