import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Configuration
MODEL_ID = "fasi7/distilbert-imdb-sentiment"

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# Load model once and cache it
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

# Application interface
st.title("🎬 Movie Review Sentiment Analyzer")
st.write(
    "Analyze movie reviews using a fine-tuned DistilBERT Transformer model."
)

with st.spinner("Loading DistilBERT model..."):
    tokenizer, model = load_model()

st.success("Model loaded successfully!")

review = st.text_area(
    "Enter your movie review:",
    placeholder="Type or paste your movie review here...",
    height=180
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):

    if not review.strip():
        st.warning("Please enter a movie review first.")

    else:
       inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        return_token_type_ids=False
    )

# Pass only inputs supported by DistilBERT
inputs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"]
}

with torch.inference_mode():
    outputs = model(**inputs)
    probabilities = F.softmax(outputs.logits, dim=-1)[0]
        predicted_id = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_id].item())

        sentiment = model.config.id2label[predicted_id]

        st.divider()
        st.subheader("Prediction Results")

        if predicted_id == 1:
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")

        st.write("### Sentiment Probabilities")

        st.write("Positive")
        st.progress(float(probabilities[1].item()))
        st.write(f"{probabilities[1].item() * 100:.2f}%")

        st.write("Negative")
        st.progress(float(probabilities[0].item()))
        st.write(f"{probabilities[0].item() * 100:.2f}%")

st.divider()

st.caption(
    "Model: DistilBERT | Dataset: IMDb Movie Reviews | "
    "Framework: PyTorch & Hugging Face Transformers"
)
