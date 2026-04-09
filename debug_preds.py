import pandas as pd
import joblib
import os
import numpy as np
import re
from sklearn.metrics import accuracy_score, classification_report

def clean_text(text):
    if pd.isna(text): return ""
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_text_features(df):
    df = df.copy()
    df['char_count'] = df['Description'].str.len()
    df['word_count'] = df['Description'].str.split().str.len()
    df['has_digits'] = df['Description'].str.contains(r'\d').astype(int)
    return df[['char_count', 'word_count', 'has_digits']].values

# Load data
df = pd.read_csv('final_expense_dataset.csv')
df['Description_Clean'] = df['Description'].apply(clean_text)

# Load models
models_dir = 'models'
tfidf = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
scaler = joblib.load(os.path.join(models_dir, 'amount_scaler.pkl'))
le = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
model = joblib.load(os.path.join(models_dir, 'xgb_model.pkl'))

# Prepare features
X_tfidf = tfidf.transform(df['Description_Clean'])
X_text_nums = get_text_features(df)
amount_vals = df['Amount'].values.reshape(-1, 1)
extra_features = np.hstack([amount_vals, X_text_nums])
extra_scaled = scaler.transform(extra_features)

from scipy.sparse import hstack
X_xgb = hstack([X_tfidf, extra_scaled])

# Predict
preds = model.predict(X_xgb)
preds_decoded = le.inverse_transform(preds)

# Compare
df['Predicted'] = preds_decoded
print("Accuracy on whole dataset:", accuracy_score(df['Category'], df['Predicted']))

# Show mismatches
print("\nSample mismatches:")
mismatch = df[df['Category'] != df['Predicted']]
print(mismatch[['Description', 'Amount', 'Category', 'Predicted']].head(20))
