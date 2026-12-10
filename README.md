# Sentiment Analysis with Transformers (DistilBERT)

An end-to-end NLP project that fine-tunes a DistilBERT Transformer model to classify IMDb movie reviews as positive or negative. The trained model is deployed through an interactive Streamlit web application.

## Live Demo

- **Web Application:** https://sentiment-analysis-transformers-tdht8tjmelhmhkmm7yefwp.streamlit.app/
- **Hugging Face Model:** https://huggingface.co/fasi7/distilbert-imdb-sentiment

## Project Overview

This project demonstrates an end-to-end Natural Language Processing workflow using a pretrained Transformer model.

A pretrained DistilBERT model is fine-tuned on IMDb movie reviews for binary sentiment classification. The final model predicts whether a given movie review expresses positive or negative sentiment.

The project covers:
- Dataset exploration and preparation
- Text tokenization using a pretrained tokenizer
- Transformer fine-tuning with PyTorch and Hugging Face
- Model evaluation and error analysis
- Reusable sentiment prediction pipeline
- Interactive application development and deployment

## Technologies Used

- **Programming:** Python
- **Deep Learning:** PyTorch
- **NLP:** Hugging Face Transformers, DistilBERT
- **Dataset:** Hugging Face Datasets
- **Data Analysis:** Pandas, NumPy
- **Evaluation:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Streamlit Community Cloud
- **Model Hosting:** Hugging Face Hub
- **Training Environment:** Google Colab (Tesla T4 GPU)

## Dataset

The project uses the IMDb Movie Reviews dataset from Hugging Face:

`stanfordnlp/imdb`

Dataset details:

| Split | Samples |
|---|---:|
| Original training dataset | 25,000 |
| Training after validation split | 20,000 |
| Validation | 5,000 |
| Independent test dataset | 25,000 |

The labelled dataset contains two classes:

- `0` – Negative
- `1` – Positive

The original training dataset is balanced, with 12,500 reviews per class. An 80:20 stratified split was used to create the training and validation sets.

The separate 25,000-review test set was reserved for final evaluation.

## Model Development

**Base Model:** `distilbert/distilbert-base-uncased`

**Task:** Binary Sentiment Classification

The pretrained DistilBERT model was fine-tuned using Hugging Face Transformers and PyTorch.

### Workflow

1. Loaded the IMDb dataset using Hugging Face Datasets.
2. Performed exploratory data analysis, including missing-value checks, label distribution and review-length analysis.
3. Split the original training dataset into training and validation sets using stratified sampling.
4. Tokenized reviews using the DistilBERT tokenizer with a maximum sequence length of 512.
5. Applied dynamic padding using `DataCollatorWithPadding`.
6. Fine-tuned the pretrained model for two epochs.
7. Evaluated the model using an independent test dataset.
8. Built an inference function to predict sentiment for new text.
9. Deployed the model through a Streamlit application.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | DistilBERT Base Uncased |
| Learning rate | 2e-5 |
| Epochs | 2 |
| Training batch size | 8 |
| Evaluation batch size | 16 |
| Gradient accumulation steps | 2 |
| Weight decay | 0.01 |
| Maximum sequence length | 512 |
| GPU | NVIDIA Tesla T4 |
| Best model selection | Validation F1-score |

## Model Evaluation

The final model was evaluated on the independent test set containing 25,000 IMDb reviews.

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | **92.81%** |
| Precision | 92.00% |
| Recall | 93.78% |
| F1-score | **92.88%** |
| Test Loss | 0.3617 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.94 | 0.92 | 0.93 |
| Positive | 0.92 | 0.94 | 0.93 |

**Test samples:** 25,000

The model achieved balanced classification performance across both sentiment classes.


## 📸 Project Screenshots

### 1. Streamlit Application

![Application Interface](screenshots/app_interface.png)

### 2. Positive Sentiment Prediction

![Positive Sentiment Prediction](screenshots/positive_prediction.png)

### 3. Negative Sentiment Prediction

![Negative Sentiment Prediction](screenshots/negative_prediction.png)

### 4. Model Evaluation - Confusion Matrix

![DistilBERT Confusion Matrix](screenshots/confusion_matrix.png)

## Streamlit Application

The trained model is integrated into an interactive Streamlit application.

Application features:

- Enter or paste a movie review.
- Predict positive or negative sentiment.
- Display prediction confidence.
- Visualize positive and negative sentiment probabilities.

**Try the application:** https://sentiment-analysis-transformers-tdht8tjmelhmhkmm7yefwp.streamlit.app/

## Hugging Face Model

The fine-tuned model and tokenizer are hosted on Hugging Face Hub.

Model repository:

https://huggingface.co/fasi7/distilbert-imdb-sentiment

The Streamlit application loads the model directly from this repository.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/faseeh-ali/sentiment-analysis-transformers.git

cd sentiment-analysis-transformers
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

The fine-tuned model is downloaded from Hugging Face Hub when the application starts.

## Future Improvements

- Experiment with different Transformer architectures.
- Improve performance through hyperparameter tuning.
- Perform more detailed misclassification analysis.
- Explore confidence calibration.
- Expand the application with batch review analysis.

## Author

**Faseeh Ali**

B.Tech – Artificial Intelligence and Data Science

- GitHub: https://github.com/faseeh-ali
- Hugging Face: https://huggingface.co/fasi7

---

*Developed as an end-to-end NLP and Transformer fine-tuning project.*
