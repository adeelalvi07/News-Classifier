import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

model = joblib.load("D:\\NewsClassifier\\models\\model.pkl")
vectorizer = joblib.load("D:\\NewsClassifier\\models\\vectorizer.pkl")

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)

st.title("News Category Classifier")

text = st.text_area("Enter News Text")

if st.button("Predict"):
    clean = preprocess(text)
    vector = vectorizer.transform([clean])
    pred = model.predict(vector)[0]

    categories = {
        1: "World (Politics)",
        2: "Sports",
        3: "Business",
        4: "Technology"
    }

    st.success(categories[pred])