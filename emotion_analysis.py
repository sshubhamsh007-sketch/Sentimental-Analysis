import joblib
import streamlit as st


model = joblib.load("emotion_logistic_model.pkl")
verctorizer = joblib.load("bow_verctorizer.pkl")
le = joblib.load("label_encoder.pkl")

st.title("Sentimental Analysis🪄")

txt = st.text_input("Enter your feelings here")
st.markdown("Let's analyze your emotion")


def predict_emotion(sentence):
    
    text_vector = verctorizer.transform([sentence])
    prediction = model.predict(text_vector)
    pred = le.inverse_transform(prediction)
    return pred[0]

if st.button("Predict") :
    if txt.strip() != "":
        result = predict_emotion(txt)
        st.success(f"You are currently feeling : {result}")

    else: 
        st.warning("Please enter some text")