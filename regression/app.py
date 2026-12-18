import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="best_regression_model.pkl", page_icon="🎓", layout="wide")


from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_regression_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

st.title("Student Final Mark Prediction")
st.write("Predict a student's final grade")
st.info("The prediction is from 0 to 20 range")

with st.form("student_prediction_form"):
    
    st.header("1. Personal & Family Information")
    col1, col2, col3 = st.columns(3)
    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.number_input("Age", min_value=15, max_value=22, value=17)
        address = st.selectbox("Address Type", ["U", "R"])
    with col2:
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent Status", ["T", "A"])
        Medu = st.selectbox("Mothers Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Fathers Education ", [0, 1, 2, 3, 4])
    with col3:
        Mjob = st.selectbox("Mothers Job", ["at_home", "health", "other", "services", "teacher"])
        Fjob = st.selectbox("Fathers Job", ["at_home", "health", "other", "services", "teacher"])
        reason = st.selectbox("Reason to Choose School", ["course", "home", "reputation", "other"])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])

    st.divider()

    st.header("2. Academic & School Support")
    col4, col5, col6 = st.columns(3)
    with col4:
        traveltime = st.selectbox("Travel Time ", [1, 2, 3, 4])
        studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
        failures = st.number_input("Class Failures", min_value=0, max_value=3, value=0)
        schoolsup = st.selectbox("Educational Support", ["no", "yes"])
    with col5:
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid", ["no", "yes"])
        activities = st.selectbox("Extra Curricular Activities", ["yes", "no"])
        nursery = st.selectbox(" Nursery School", ["yes", "no"])
    with col6:
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access at Home", ["yes", "no"])
        romantic = st.selectbox("In a Romantic Relationship", ["no", "yes"])

    st.divider()
    
    st.header("3. Lifestyle & Previous Grades")
    col7, col8, col9 = st.columns(3)
    with col7:
        famrel = st.slider("Family", 1, 5, 4)
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out with Friends", 1, 5, 3)
    with col8:
        Dalc = st.slider("Workday Alcohol ", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol", 1, 5, 1)
        health = st.slider("Health Status", 1, 5, 3)
    with col9:
        absences = st.number_input("Number of School Absences", min_value=0, max_value=93, value=4)
        G1 = st.number_input("First Period Grade ", min_value=0, max_value=20, value=11)
        G2 = st.number_input("Second Period Grade", min_value=0, max_value=20, value=11)

    st.divider()
    submitted = st.form_submit_button("Predict Final Marks", use_container_width=True)
    if submitted:
        new_student = pd.DataFrame([{
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }])

        prediction = model.predict(new_student)[0]

        st.divider()
        st.header("Prediction")
        st.metric(label="Predicted Final Mark (G3)", value=f"{prediction:.2f}/20")
        if 0 <= prediction <= 20:
            st.success("Prediction is within valid grade range.")
        else:
            st.warning("Prediction is outside the standard 0 to 20 grade range.")

        st.subheader("Student details")
        st.dataframe(new_student, use_container_width=True)
