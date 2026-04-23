Sentiment Analysis Project

Overview

This project performs sentiment analysis on Twitter text data using:

1. Baseline ML Model:
TF-IDF + Logistic Regression
2. Advanced Transformer Model:
HuggingFace DistilBERT

The project classifies tweets into positive and negative sentiments and evaluates performance using accuracy, precision, recall, F1-score, and confusion matrices.

---------------------------------------------------------------------------------------

Dataset

Twitter sentiment dataset containing:
text
sentiment labels

Example:

text,sentiment
"I love this movie",positive
"This is terrible",negative


---------------------------------------------------------------------------------------

Technologies Used

Python
Pandas
Scikit-learn
NLTK
Transformers (HuggingFace)
PyTorch
Matplotlib
Seaborn

---------------------------------------------------------------------------------------

Project Workflow

1. Data Loading
2. Text Cleaning
3. TF-IDF Vectorization
4. Logistic Regression Training
5. Transformer-based Inference
6. Model Evaluation
7. Confusion Matrix Generation

---------------------------------------------------------------------------------------

Steps to Run

1. Install Dependencies
pip install -r requirements.txt

2. Run Baseline Model
python baseline_model.py

3. Run Transformer Model
python transformer_final.py

---------------------------------------------------------------------------------------

Outputs
sentiment_model.pkl
tfidf_vectorizer.pkl
confusion_matrix.png
confusion_matrix_transformer.png

---------------------------------------------------------------------------------------

Evaluation Metrics
Accuracy
Precision
Recall
F1-score
Confusion Matrix
