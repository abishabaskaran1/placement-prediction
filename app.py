import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("Student Placement Prediction")

age = st.number_input("Age", min_value=18, max_value=30)

gender = st.selectbox("Gender", ["Female", "Male"])
gender = 0 if gender == "Female" else 1

stream = st.selectbox("Stream",
["Computer Science","Information Technology","Electronics And Communication","Mechanical"])

stream_dict = {
"Computer Science":0,
"Information Technology":1,
"Electronics And Communication":2,
"Mechanical":3
}

stream = stream_dict[stream]

internships = st.number_input("Internships", min_value=0, max_value=10)

cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0)

hostel = st.selectbox("Hostel", ["No","Yes"])
hostel = 0 if hostel == "No" else 1

backlog = st.selectbox("History Of Backlogs", ["No","Yes"])
backlog = 0 if backlog == "No" else 1


if st.button("Predict"):

    features = [[age, gender, stream, internships, cgpa, hostel, backlog]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("Student Will Get Placement")
    else:
        st.error("Student Will Not Get Placement")