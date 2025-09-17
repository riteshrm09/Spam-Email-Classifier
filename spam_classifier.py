
"""
Spam Email Classifier - Python + Scikit-learn
Author: Ritesh Mandavgad
GitHub Repo: https://github.com/your-username/Spam-Email-Classifier
"""

# ---------------------------
# 1. Import Libraries
# ---------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------------------------
# 2. Load Dataset
# ---------------------------
# Dataset: SMS Spam Collection from Kaggle/UCI
# Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# Place it as spam.csv in the same folder
try:
    data = pd.read_csv("spam.csv", encoding="latin-1")[['v1', 'v2']]
except FileNotFoundError:
    print("❌ Dataset not found! Please download spam.csv and place it in the project folder.")
    exit()

data.columns = ['label', 'message']

print("✅ Dataset Loaded Successfully")
print("Dataset Shape:", data.shape)
print(data.head())

# ---------------------------
# 3. Encode Labels
# ---------------------------
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# ---------------------------
# 4. Split Dataset
# ---------------------------
X = data['message']
y = data['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. Text Vectorization (TF-IDF)
# ---------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------
# 6. Train Model
# ---------------------------
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# ---------------------------
# 7. Evaluate Model
# ---------------------------
y_pred = model.predict(X_test_tfidf)

print("\n📊 Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# 8. Test with New Emails
# ---------------------------
print("\n🔍 Testing with Custom Emails")

test_emails = [
    "Congratulations! You have won a $1000 Walmart gift card. Click here to claim.",
    "Hi Ritesh, please find the project report attached.",
    "URGENT! Your account has been compromised. Reset your password immediately."
]

test_emails_tfidf = vectorizer.transform(test_emails)
predictions = model.predict(test_emails_tfidf)

for email, pred in zip(test_emails, predictions):
    print(f"\nEmail: {email}\nPrediction: {'Spam' if pred==1 else 'Ham'}")
