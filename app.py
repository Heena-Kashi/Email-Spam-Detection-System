
import streamlit as st
import joblib

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧"
)

model = joblib.load("spam_model.pkl")

st.title("📧 Email Spam Detection System")
st.write("Check whether your message is Spam or Not Spam.")

st.divider()

message = st.text_area(
    "Enter your Email or Message:"
)

if st.button("Check Spam"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        prediction = model.predict([message])[0]

        if prediction == "spam":
            st.error("⚠️ This message is SPAM!")

        else:
            st.success("✅ This message is NOT SPAM!")

st.divider()
st.caption("Built using Python, Machine Learning and Streamlit")
