import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ==============================
# 2. Download Stopwords
# ==============================
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ==============================
# 3. Create Dataset
# ==============================
data = {
    "text": [
        "I love this product",
        "This is amazing",
        "It is okay",
        "Not bad",
        "I hate this",
        "Worst experience ever",
        "Very good quality",
        "I am happy",
        "This is terrible",
        "Not satisfied",
        "Average product",
        "Nothing special"
    ],
    "label": [
        "positive", "positive", "neutral", "neutral",
        "negative", "negative", "positive", "positive",
        "negative", "negative", "neutral", "neutral"
    ]
}

df = pd.DataFrame(data)

# ==============================
# 4. Clean Text Function
# ==============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# ==============================
# 5. Convert Text → Numbers
# ==============================
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])

# ==============================
# 6. Encode Labels
# ==============================
encoder = LabelEncoder()
y = encoder.fit_transform(df['label'])

# ==============================
# 7. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 8. Train Model
# ==============================
model = MultinomialNB()
model.fit(X_train, y_train)

# ==============================
# 9. Evaluate Model
# ==============================
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ==============================
# 10. Prediction Function
# ==============================
def predict_sentiment(text):
    clean = [clean_text(text)]
    vec = vectorizer.transform(clean)
    pred = model.predict(vec)
    return encoder.inverse_transform(pred)[0]

# ==============================
# 11. Test with User Input
# ==============================
while True:
    user_input = input("\nEnter text (or 'exit'): ")

    if user_input.lower() == 'exit':
        print("Exiting...")
        break

    result = predict_sentiment(user_input)
    print("Sentiment:", result)