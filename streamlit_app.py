import altair as alt
import pandas as pd
import streamlit as st

from src.predictor import SentimentPredictor

FAST, BERT = "Word counts (fast)", "DistilBERT"
EXAMPLES = {
    "Happy customer": "I was skeptical, but now I love it! The battery lasts for days.",
    "Angry customer": "Terrible. It broke after two days and support never answered.",
    "Mixed review": "The plot was boring and the acting was awful, but the music was great.",
}

st.set_page_config(page_title="Review Sentiment", page_icon="🎭")
st.title("🎭 Review Sentiment")
st.write("Paste an English review to find out if it is positive or negative.")


@st.cache_resource(show_spinner="Loading the model...")
def load_fast_model():
    return SentimentPredictor()


@st.cache_resource(show_spinner="Loading DistilBERT. The first time downloads about 270 MB...")
def load_bert_model():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


choice = st.radio("Model", [FAST, BERT], horizontal=True)
example = st.selectbox("Start from an example", EXAMPLES)
review = st.text_area("Review", EXAMPLES[example], height=110)

if not review.strip():
    st.info("Write a review first.")
    st.stop()

effect = {}
if choice == FAST:
    chance, effect = load_fast_model().predict(review)
    if not effect:
        st.info("The model does not know any of these words. Try a longer review.")
        st.stop()
else:
    try:
        result = load_bert_model()(review, truncation=True)[0]
    except ImportError:
        st.error("DistilBERT needs more packages: `pip install -r requirements-train.txt`")
        st.stop()
    chance = result["score"] if result["label"] == "POSITIVE" else 1 - result["score"]

cells = st.columns(2)
cells[0].metric("Sentiment", "Positive 😊" if chance >= 0.5 else "Negative 😞")
cells[1].metric("Confidence", f"{max(chance, 1 - chance):.0%}")

if effect:
    st.subheader("Words that decided it")
    words = pd.DataFrame({"Word": list(effect)[:8], "Effect": list(effect.values())[:8]})
    st.altair_chart(alt.Chart(words).mark_bar().encode(
        x=alt.X("Effect:Q", title="Negative  ←  effect  →  Positive"),
        y=alt.Y("Word:N", sort="-x", title=None),
        color=alt.condition("datum.Effect > 0", alt.value("#16a34a"), alt.value("#dc2626")),
    ), use_container_width=True)
