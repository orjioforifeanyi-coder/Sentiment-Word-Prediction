import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="AI Text Analyzer",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Text Analyzer")
st.write("Analyze sentiments and predict missing words using AI.")

@st.cache_resource
def load_sentiment():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

@st.cache_resource
def load_word_prediction():
    return pipeline(
        "fill-mask",
        model="distilbert-base-uncased"
    )

# SENTIMENT ANALYSIS
st.header("1. Sentiment Analysis")

text = st.text_area("Enter your sentence:")

if st.button("Analyze Sentiment"):
    if text.strip():
        model = load_sentiment()
        result = model(text)[0]

        st.success(f"Sentiment: {result['label']}")
        st.write(f"Confidence: {result['score']:.2%}")
    else:
        st.warning("Please enter a sentence.")

st.divider()

# MISSING WORD PREDICTION
st.header("2. Missing Word Prediction")

masked_text = st.text_input(
    "Enter a sentence containing [MASK]:",
    placeholder="I love to [MASK] football."
)

if st.button("Predict Missing Word"):
    if "[MASK]" in masked_text:
        model = load_word_prediction()
        predictions = model(masked_text)

        for item in predictions:
            st.write(
                f"**{item['token_str']}** — "
                f"{item['score']:.2%} confidence"
            )
    else:
        st.warning("Please include [MASK] in your sentence.")