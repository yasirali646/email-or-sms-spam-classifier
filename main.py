import streamlit as st
import pickle

from helper import transform_text

vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))


st.title("Email / SMS Spam Classifier")

text = st.text_area("Email or SMS")

button = st.button("Predict")

if text and button:
    transformed_text = transform_text(text)
    vectors = vectorizer.transform([transformed_text])
    result = model.predict(vectors)[0]

    if result == 1:
        st.header("Spam")
    else:
        st.header("Not Spam")

