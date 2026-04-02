# 🌟 Advanced Sentiment Analysis AI

A professional, state-of-the-art sentiment analysis dashboard built with **Streamlit**, powered by a **Hybrid Intelligence System** (Google Gemini AI + Local Training).

![Project Visual](https://img.shields.io/badge/AI-Gemini%20Pro-blue?style=for-the-badge&logo=google-gemini)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Language](https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python)

---

## 🚀 Features

### 1. 🎯 Single Analysis (The "Super Brain")
- **Dual Engine**: Uses **Google Gemini 1.5 Flash** for deep context and **Multinomial Naive Bayes** as a reliable local backup.
- **Visual Feedback**: Interactive **Plotly Gauge Charts** show the exact sentiment score (0-100).
- **Word Insights**: Automatically highlights **Positive** (Green) and **Negative** (Red) words within your text using color-coded HTML.

### 📂 2. Batch Processing
- Upload **CSV** or **Excel** files to analyze hundreds of rows at once.
- View overall sentiment distribution with interactive **Pie Charts**.
- Download the analyzed results as a new CSV file instantly.

### 🇮🇳 3. Multi-Language Support
- Analyze sentiments in **Telugu, Hindi, Tamil, Spanish, and French**.
- Automatic translation to English before processing to maintain high accuracy across cultures.

---

## 🛠️ Installation & Setup

1. **Clone the project** to your local machine.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

---

## 🔑 AI Configuration (API Key)

To use the **Gemini "Super Brain"**, you need an API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### For Local Development:
The app will ask you for the key in the sidebar if it's not found in your secrets.

### For Live Deployment (Streamlit Cloud):
Add your key to the **Secrets** section in the Streamlit Cloud dashboard:
```toml
GEMINI_API_KEY = "YOUR_ACTUAL_API_KEY_HERE"
```

---

## 📁 Project Structure
- `app.py`: The main Streamlit dashboard logic.
- `requirements.txt`: List of all required Python libraries.
- `test_verify.py`: A utility script to verify model accuracy locally.
- `.streamlit/secrets.toml`: (Local only) Secure storage for your API key.

---

## 👨‍💻 Developed By
Created as a robust, production-ready NLP application. Ready for "Live" deployment!
