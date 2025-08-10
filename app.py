# backend/app.py
from flask import Flask, request, jsonify
import joblib
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# --- ML Model (with fallback) ---
def train_model():
    texts = [
        "This movie was amazing!", "I loved it!", "Great film!",
        "Terrible movie.", "I hated it.", "Worst film ever."
    ]
    labels = [1, 1, 1, 0, 0, 0]

    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression()
    model.fit(X, labels)

    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    return model, vectorizer

try:
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
except:
    model, vectorizer = train_model()

def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text, flags=re.I)
    return text.lower().strip()

# --- Serve HTML directly in Python ---
@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
      <title>🎬 Movie Review</title>
      <style>
        body { font-family: Arial; text-align: center; margin: 60px; }
        textarea { width: 80%; height: 120px; padding: 10px; margin: 10px; }
        button { padding: 10px 20px; font-size: 16px; background: #007bff; color: white; border: none; }
        #result { font-size: 18px; font-weight: bold; margin: 20px; }
      </style>
    </head>
    <body>
      <h1>Movie Review Analyzer</h1>
      <textarea id="review" placeholder="Write your movie review..."></textarea><br>
      <button onclick="analyze()">Analyze Sentiment</button>
      <div id="result"></div>

      <script>
        async function analyze() {
          const review = document.getElementById('review').value.trim();
          const result = document.getElementById('result');
          if (!review) {
            result.innerHTML = '<span style="color:red">⚠️ Enter a review!</span>';
            return;
          }
          result.innerHTML = '🔍 Analyzing...';
          const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ review })
          });
          const data = await res.json();
          const color = data.sentiment === 'Positive' ? 'green' : 'red';
          result.innerHTML = `
            <p><b>Sentiment:</b> <span style="color:${color}">${data.sentiment}</span></p>
            <p><b>Confidence:</b> ${(data.confidence * 100).toFixed(2)}%</p>
          `;
        }
      </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    review = data.get('review', '').strip()
    if not review:
        return jsonify({'error': 'No review'}), 400

    cleaned = preprocess(review)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    conf = model.predict_proba(vec)[0].max()

    sentiment = 'Positive' if pred == 1 else 'Negative'
    return jsonify({'sentiment': sentiment, 'confidence': round(float(conf), 4)})

if __name__ == '__main__':
    app.run(port=5000, debug=False)