import streamlit as st
import joblib
import matplotlib.pyplot as plt
from wordcloud import WordCloud

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.set_page_config(page_title="Advanced Sentiment Dashboard", layout="wide")

st.title("🚀 Advanced Sentiment Analysis Dashboard")

text = st.text_area("Enter Review")

if st.button("Predict"):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    col1, col2 = st.columns(2)

    with col1:
        if pred == 1:
            st.success("Positive 😊")
        else:
            st.error("Negative 😡")

    with col2:
        wc = WordCloud().generate(text)
        plt.imshow(wc)
        plt.axis("off")
        st.pyplot(plt)
