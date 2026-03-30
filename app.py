import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("dataset.csv")

# Features & Labels
X = df['text']
y = df['label']

# Convert text into numbers
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vectorized, y)

# Test input loop
while True:
    user_input = input("\nEnter text (or type 'exit'): ")
    if user_input.lower() == 'exit':
        break

    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)

    print("Sentiment:", prediction[0])