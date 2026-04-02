import os
import pandas as pd
import re
import nltk
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import google.generativeai as genai
from textblob import TextBlob
from deep_translator import GoogleTranslator
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ==============================
# 2. Download Stopwords
# ==============================
nltk.download('stopwords', quiet=True)
all_stopwords = set(stopwords.words('english'))
negation_words = {'not', 'no', 'nor', 'neither', 'never', 'cannot', 'can\'t', 'don\'t', 'doesn\'t', 'didn\'t', 'won\'t', 'wouldn\'t', 'shouldn\'t', 'couldn\'t', 'mightn\'t', 'mustn\'t'}
stop_words = all_stopwords - negation_words

# =============
# 3. Create Dataset (Final Polish for Live Version)
# =============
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

# ==============================
# 4. Clean Text Function
# ==============================
def clean_text(text):
    text = str(text).lower()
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
# 7. Train Model
# =============
model = MultinomialNB()
model.fit(X, y)

# ==============================
# 10. Prediction Function
# ==============================
# ==============================
# 10. Gemini AI Support
# ==============================
def analyze_with_gemini(text, api_key):
    try:
        genai.configure(api_key=api_key)
        
        # 1. DYNAMICALLY find the best available model for your key/region
        available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        
        if not available_models:
            raise Exception("Your API key does not support any Gemini models. Please check your AI Studio settings.")
            
        # Try to prefer 1.5-flash or 1.5-pro, otherwise take the first one
        selected_model_name = available_models[0]
        for m_name in available_models:
            if '1.5-flash' in m_name:
                selected_model_name = m_name
                break
        
        model_gemini = genai.GenerativeModel(selected_model_name)
        prompt = f"Analyze the sentiment of the following text and return ONLY one word (positive, negative, or neutral): '{text}'"
        response = model_gemini.generate_content(prompt)
        sentiment = response.text.strip().lower()
        
        # Ensure only valid labels are returned
        if sentiment not in ["positive", "negative", "neutral"]:
            sentiment = "neutral"
            
        # Get polarity score using textblob as a proxy for the gauge if gemini score isn't easy to parse
        polarity = TextBlob(text).sentiment.polarity
        return sentiment, polarity
    except Exception as e:
        st.sidebar.error(f"Gemini API Error: {e}")
        return None, None

def predict_sentiment(text, api_key=None):
    # 1. Primary Brain: Gemini (If Key Provided)
    if api_key:
        with st.spinner("Asking Gemini AI..."):
            sentiment_g, score_g = analyze_with_gemini(text, api_key)
            if sentiment_g:
                return sentiment_g, score_g
    
    # 2. Local Fallback: Model Prediction (Manual Training)
    clean = [clean_text(text)]
    vec = vectorizer.transform(clean)
    pred = model.predict(vec)
    sentiment = encoder.inverse_transform(pred)[0]
    
    # 3. TextBlob Enhancement
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    # 4. Hybrid Logic Sensitivity
    if polarity > 0.3:
        sentiment = "positive"
    elif polarity < -0.3:
        sentiment = "negative"
        
    return sentiment, polarity

def get_highlighted_text(text):
    words = str(text).split()
    highlighted = []
    for word in words:
        blob = TextBlob(word)
        pol = blob.sentiment.polarity
        if pol > 0.1:
            highlighted.append(f'<span style="color:#2ecc71; font-weight:bold;">{word}</span>')
        elif pol < -0.1:
            highlighted.append(f'<span style="color:#e74c3c; font-weight:bold;">{word}</span>')
        else:
            highlighted.append(word)
    return " ".join(highlighted)

def plot_gauge(score):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = (score + 1) * 50, # Normalize -1 to 1 into 0 to 100
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Sentiment Score (0-100)"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "#3498db"},
            'steps' : [
                {'range': [0, 40], 'color': "#ff7675"},
                {'range': [40, 60], 'color': "#dfe6e9"},
                {'range': [60, 100], 'color': "#55efc4"}],
            'threshold' : {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': (score + 1) * 50}
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# ==============================
# 11. Streamlit UI
# ==============================
st.set_page_config(page_title="Advanced Sentiment AI", layout="wide")

# Global AI Configuration (Production Safe)
gemini_key = os.environ.get("GEMINI_API_KEY")

# Fallback to st.secrets only if no env var is found
if not gemini_key:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            gemini_key = st.secrets["GEMINI_API_KEY"]
    except:
        pass

st.title("🌟 Advanced Sentiment Analysis AI")

tabs = st.tabs(["🎯 Single Analysis", "📂 Batch Processing", "🇮🇳 Multi-Language"])

# --- TAB 1: Single Analysis ---
with tabs[0]:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area("Enter your text to analyze:", height=150, placeholder="Type something like 'Prabhas is a great hero' or 'This is beautiful'...")
        analyze_btn = st.button("Analyze Sentiment", type="primary", use_container_width=True)

    if analyze_btn:
        if user_input:
            sentiment, score = predict_sentiment(user_input, gemini_key)
            
            with col2:
                st.plotly_chart(plot_gauge(score), use_container_width=True)
            
            # Results
            st.markdown("---")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.subheader("Final Decision:")
                source = "✨ Gemini AI" if gemini_key else "🏠 Local Brain"
                if sentiment == "positive":
                    st.success(f"😊 {sentiment.upper()} (via {source})")
                elif sentiment == "negative":
                    st.error(f"😞 {sentiment.upper()} (via {source})")
                else:
                    st.info(f"😐 {sentiment.upper()} (via {source})")
            
            with res_col2:
                st.subheader("Word Insights:")
                highlighted_html = get_highlighted_text(user_input)
                st.markdown(f'<div style="background-color:#f8f9fa; padding:15px; border-radius:10px; border-left:5px solid #3498db;">{highlighted_html}</div>', unsafe_allow_html=True)
                st.caption("Green = Positive | Red = Negative")
        else:
            st.warning("Please enter some text first!")

# --- TAB 2: Batch Processing ---
with tabs[1]:
    st.subheader("📁 Process Multiple Comments")
    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_batch = pd.read_csv(uploaded_file)
            else:
                df_batch = pd.read_excel(uploaded_file)
            
            text_column = st.selectbox("Select column containing text:", df_batch.columns)
            
            if st.button("Run Bulk Analysis"):
                with st.spinner("Analyzing bulk data..."):
                    bulk_res = [predict_sentiment(str(text), gemini_key) for text in df_batch[text_column]]
                    df_batch['Sentiment'] = [r[0] for r in bulk_res]
                    
                    # Display Stats
                    counts = df_batch['Sentiment'].value_counts()
                    fig_pie = px.pie(names=counts.index, values=counts.values, title="Overall Sentiment Distribution", 
                                   color=counts.index, color_discrete_map={'positive':'#2ecc71', 'negative':'#e74c3c', 'neutral':'#95a5a6'})
                    
                    c1, c2 = st.columns([1, 2])
                    c1.plotly_chart(fig_pie, use_container_width=True)
                    c2.dataframe(df_batch, use_container_width=True)
                    
                    # Download
                    csv_res = df_batch.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Analyzed Results", data=csv_res, file_name="sentiment_results.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error processing file: {e}")

# --- TAB 3: Multi-Language ---
with tabs[2]:
    st.subheader("🇮🇳 Multi-Language Support")
    lang_map = {"Telugu": "te", "Hindi": "hi", "Tamil": "ta", "Spanish": "es", "French": "fr"}
    target_lang = st.selectbox("Select Source Language:", list(lang_map.keys()))
    
    lang_input = st.text_area(f"Enter text in {target_lang}:", placeholder=f"Enter {target_lang} text here...")
    
    if st.button(f"Translate & Analyze {target_lang}"):
        if lang_input:
            with st.spinner("Translating..."):
                translated = GoogleTranslator(source=lang_map[target_lang], target='en').translate(lang_input)
                st.info(f"**Translated to English:** {translated}")
                
                # Analyze translated text
                sentiment, score = predict_sentiment(translated, gemini_key)
                
                col_m1, col_m2 = st.columns([1, 1])
                with col_m1:
                    st.plotly_chart(plot_gauge(score), use_container_width=True)
                with col_m2:
                    source_m = "✨ Gemini AI" if gemini_key else "🏠 Local Brain"
                    if sentiment == "positive":
                        st.success(f"😊 {sentiment.upper()} (via {source_m})")
                    elif sentiment == "negative":
                        st.error(f"😞 {sentiment.upper()} (via {source_m})")
                    else:
                        st.info(f"😐 {sentiment.upper()} (via {source_m})")
        else:
            st.warning("Please enter text to translate!")