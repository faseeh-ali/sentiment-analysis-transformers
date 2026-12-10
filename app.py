
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_ID = "fasi7/distilbert-imdb-sentiment"

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# --------------------------------------------------
# 2. LOAD MODEL ONCE AND CACHE IT
# --------------------------------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID
    )

    model.eval()

    return tokenizer, model


# --------------------------------------------------
# 3. APPLICATION INTERFACE
# --------------------------------------------------

st.title("🎬 Movie Review Sentiment Analyzer")

st.write(
    "Analyze movie reviews using a fine-tuned DistilBERT Transformer model."
)


# --------------------------------------------------
# 4. LOAD MODEL
# --------------------------------------------------

try:
    with st.spinner("Loading DistilBERT model..."):
        tokenizer, model = load_model()

    st.success("Model loaded successfully!")

except Exception as e:
    st.error("Unable to load the model. Please check the model repository.")
    st.exception(e)
    st.stop()


# --------------------------------------------------
# 5. USER INPUT
# --------------------------------------------------

review = st.text_area(
    "Enter your movie review:",
    placeholder="Type or paste your movie review here...",
    height=180
)


# --------------------------------------------------
# 6. SENTIMENT PREDICTION
# --------------------------------------------------

if st.button(
    "Analyze Sentiment",
    type="primary",
    use_container_width=True
):

    if not review.strip():

        st.warning("Please enter a movie review first.")

    else:

        try:
            # Tokenize the review
            inputs = tokenizer(
                review,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                return_token_type_ids=False
            )

            # Explicitly pass only DistilBERT-supported inputs
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }

            # Run model inference
            with torch.inference_mode():

                outputs = model(**model_inputs)

                probabilities = F.softmax(
                    outputs.logits,
                    dim=-1
                )[0]

            # Extract prediction
            predicted_id = int(
                torch.argmax(probabilities).item()
            )

            confidence = float(
                probabilities[predicted_id].item()
            )

            # Get sentiment label
            sentiment = model.config.id2label[predicted_id]

            # --------------------------------------------------
            # 7. DISPLAY PREDICTION
            # --------------------------------------------------

            st.divider()

            st.subheader("Prediction Results")

            if predicted_id == 1:
                st.success("😊 Positive Sentiment")
            else:
                st.error("😞 Negative Sentiment")

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            # --------------------------------------------------
            # 8. DISPLAY SENTIMENT PROBABILITIES
            # --------------------------------------------------

            st.write("### Sentiment Probabilities")

            positive_probability = float(
                probabilities[1].item()
            )

            negative_probability = float(
                probabilities[0].item()
            )

            st.write("Positive")
            st.progress(positive_probability)
            st.write(f"{positive_probability * 100:.2f}%")

            st.write("Negative")
            st.progress(negative_probability)
            st.write(f"{negative_probability * 100:.2f}%")

        except Exception as e:

            st.error("An error occurred while analyzing the review.")
            st.exception(e)


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Model: DistilBERT | Dataset: IMDb Movie Reviews | "
    "Framework: PyTorch & Hugging Face Transformers"
)
