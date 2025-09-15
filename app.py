import streamlit as st
from transformers import pipeline

# Page setup
st.set_page_config(page_title="Sentiment Analysis", layout="centered")

# 🎨 Title
st.markdown(
    """
    <div style='text-align: center;'>
        <h1 style='color:#FF6F61;'>📝 Customer Review Sentiment</h1>
        <h3 style='color:gray;'>Powered by DistilBERT 🤗</h3>
        <p style='font-size:16px; color:#555;'>Analyze reviews in seconds 🚀</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("---")

# Sidebar for options
st.sidebar.header("Options")

# Initialize session state for user input
if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# Buttons in sidebar
if st.sidebar.button("🗑️ Clear Review"):
    st.session_state.user_input = ""

if st.sidebar.button("✨ New Analysis"):
    st.session_state.user_input = ""

# Load Model
st.subheader("⚡ Load Pre-trained Model")
@st.cache_data(show_spinner=False)
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

sentiment_pipeline = load_model()
st.success("✅ Model Loaded Successfully")

# Input Area
st.subheader("📝 Enter Customer Review")
st.session_state.user_input = st.text_area(
    " ", 
    value=st.session_state.user_input, 
    placeholder="Type a review here..."
)

# Analyze Sentiment
if st.button("📊 Analyze Sentiment"):
    if st.session_state.user_input.strip():
        result = sentiment_pipeline(st.session_state.user_input)[0]
        sentiment = result["label"]
        score = round(result["score"] * 100, 2)

        st.markdown(f"**📌 Review Entered:** {st.session_state.user_input}")
        st.markdown(f"**📊 Sentiment Prediction:** {sentiment}")
        st.markdown(f"**🔎 Confidence Score:** {score}%")

        if sentiment == "POSITIVE":
            st.success("🌟 Positive Review! 👍")
        else:
            st.error("⚠ Negative Review! 👎")
    else:
        st.warning("⚠ Please enter a review to analyze.")

st.write("---")
