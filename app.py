# Step 2: Import libraries
import streamlit as st
from transformers import pipeline

# Step 3: Load pre-trained sentiment analysis model
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

model = load_model()

# Step 4: Streamlit App UI
st.set_page_config(page_title="GlobalMart Review Sentiment Analyzer", page_icon="🛒", layout="centered")

# Header
st.markdown("""
    <div style='text-align: center; background-color:#F0F8FF; padding:20px; border-radius:10px'>
    <h1 style='color:#4B0082;'>🛒 GlobalMart Review Sentiment Analyzer 🛒</h1>
    <p style='font-size:18px;'>Analyze customer reviews with a modern transformer model!</p>
    </div>
""", unsafe_allow_html=True)

# Input box
review_text = st.text_area("Enter a customer review:", placeholder="Type your review here...", height=150)

# Analyze button
if st.button("Analyze Sentiment"):
    if review_text.strip() == "":
        st.warning("⚠️ Please enter a review to analyze.")
    else:
        result = model(review_text)[0]  # Get first result
        label = result['label']
        score = result['score']
        
        # Emoji & color based on sentiment
        if label == "POSITIVE":
            emoji = "😊"
            st.success(f"{emoji} Sentiment: **{label}** (Confidence: {score*100:.2f}%)")
        else:
            emoji = "😡"
            st.error(f"{emoji} Sentiment: **{label}** (Confidence: {score*100:.2f}%)")

# Optional: Small footer
st.markdown("---")
st.markdown("""
    <p style='text-align: center; color: gray;'>Built with 💜 by GlobalMart AI Team</p>
""", unsafe_allow_html=True)
