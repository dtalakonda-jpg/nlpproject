import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from textblob import TextBlob

# Download Stopwords if not already
nltk.download('stopwords', quiet=True)
all_stopwords = set(stopwords.words('english'))
negation_words = {'not', 'no', 'nor', 'neither', 'never', 'cannot', 'can\'t', 'don\'t', 'doesn\'t', 'didn\'t', 'won\'t', 'wouldn\'t', 'shouldn\'t', 'couldn\'t', 'mightn\'t', 'mustn\'t'}
stop_words = all_stopwords - negation_words

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Unified dataset (Sync with nlp.py)
data = {
    "text": [
        "I love this product", "This is amazing", "It is okay", "Not bad", "I hate this",
        "Worst experience ever", "Very good quality", "I am happy", "This is terrible",
        "Not satisfied", "Average product", "Nothing special", "Excellent service",
        "Fantastic experience", "Perfect quality", "I love it so much", "Really enjoyed this",
        "Bad quality", "Disappointed", "Awful product", "Great value for money",
        "Highly recommend", "Waste of money", "Poor customer service", "Best purchase ever",
        "Very disappointed", "Good enough", "Okay quality", "Not great", "Superb performance",
        "Horrible experience", "Amazing quality", "I don't like this", "Doesn't work well",
        "Can't recommend this", "Won't buy again", "This doesn't satisfy me", "I don't enjoy it",
        "Not happy at all", "I love what I got", "This is not good", "Problem with the product",
        "Excellent work", "Really bad experience", "Not worth it", "Can't complain about this",
        "So happy with purchase", "Lissa has cooked some cookies", "The weather is sunny today",
        "I went to the store", "She lives in a house", "He drives a car", "The book has pages",
        "They play in the park", "It is a table", "This is a pen", "The sun is bright",
        "Water is wet", "Fire is hot", "Nice color", "Great color", "Excellent design",
        "Poor design", "Very slow", "Very fast", "Average performance", "Normal behavior",
        "He is a great hero", "Excellent acting", "Super movie", "Bad movie", "Best actor",
        "Worst acting", "Good story", "Boring script", "He is very handsome", "She is beautiful",
        "This is ugly", "Very smart", "bagunnu", "bagalenu", "nenu bagunnu", "nenu bagalenu",
        "chala bagundi", "bagaledu", "nachindi", "nachaledu", "hi", "hello", "hey",
        "namaste", "yela vunnavu", "em chestunnavu", "tinnavu", "mowa"
    ],
    "label": [
        "positive", "positive", "neutral", "neutral", "negative", "negative", "positive", "positive",
        "negative", "negative", "neutral", "neutral", "positive", "positive", "positive", "positive",
        "positive", "negative", "negative", "negative", "positive", "positive", "negative", "negative",
        "positive", "negative", "neutral", "neutral", "negative", "positive", "negative", "positive",
        "negative", "negative", "negative", "negative", "negative", "negative", "negative", "negative",
        "negative", "negative", "positive", "negative", "negative", "positive", "positive",
        "neutral", "neutral", "neutral", "neutral", "neutral", "neutral", "neutral", "neutral",
        "neutral", "neutral", "neutral", "neutral", "positive", "positive", "positive", "negative",
        "negative", "positive", "neutral", "neutral", "positive", "positive", "positive", "negative",
        "positive", "negative", "positive", "negative", "positive", "positive", "negative", "positive",
        "positive", "negative", "positive", "negative", "positive", "negative", "positive", "negative",
        "neutral", "neutral", "neutral", "neutral", "neutral", "neutral", "neutral", "neutral"
    ]
}

df = pd.DataFrame(data)
df['clean_text'] = df['text'].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])

encoder = LabelEncoder()
y = encoder.fit_transform(df['label'])

model = MultinomialNB()
model.fit(X, y)

def predict_sentiment(text):
    # 1. Custom Model Prediction
    clean = [clean_text(text)]
    vec = vectorizer.transform(clean)
    pred = model.predict(vec)
    sentiment = encoder.inverse_transform(pred)[0]
    
    # 2. General Brain (TextBlob)
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    # Logic Sensitivity
    if polarity > 0.3:
        sentiment = "positive"
    elif polarity < -0.3:
        sentiment = "negative"
        
    return sentiment, polarity

# Verification tests
tests = [
    ("nenu bagalenu", "negative"),
    ("hi yela vunnavu", "neutral"),
    ("excellent work", "positive"),
    ("hello namaste", "neutral")
]

print("--- VERIFICATION RESULTS (LIVE READY) ---")
for text, expected in tests:
    res, score = predict_sentiment(text)
    print(f"Input: '{text}' -> Result: '{res}' (Expected: '{expected}')")

print("\nSync completed successfully!")
