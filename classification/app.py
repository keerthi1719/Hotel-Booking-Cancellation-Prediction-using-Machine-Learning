import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Hotel Booking Cancellation Prediction", page_icon="🏨", layout="wide")

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_classification_model.pkl"

model = joblib.load(MODEL_PATH)

st.title(":red[Hotel Booking Cancellation Prediction]")
st.write("Predict whether a hotel booking will be canceled or not")
st.info("Enter the booking details below to check cancellation status")

with st.form("booking_prediction_form"):
    
    st.header("1. Hotel & Arrival Information")
    col1, col2, col3 = st.columns(3)
    with col1:
        hotel = st.selectbox("Hotel Type", ["Resort Hotel", "City Hotel"])
        lead_time = st.number_input("Lead Time (Days Before Arrival)", min_value=0, max_value=800, value=45)
        arrival_date_year = st.selectbox("Arrival Year", [2015, 2016, 2017])
        arrival_date_month = st.selectbox(
            "Arrival Month",
            ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
        )
    with col2:
        arrival_date_week_number = st.slider("Arrival Week Number", 1, 53, 27)
        arrival_date_day_of_month = st.slider("Arrival Day of Month", 1, 31, 15)
        stays_in_weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=20, value=1)
        stays_in_week_nights = st.number_input("Week Nights", min_value=0, max_value=50, value=2)
    with col3:
        adults = st.number_input("Number of Adults", min_value=1, max_value=10, value=2)
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
        babies = st.number_input("Number of Babies", min_value=0, max_value=10, value=0)
        meal = st.selectbox("Meal Plan", ["BB", "FB", "HB", "SC", "Undefined"])

    st.divider()

    st.header("2. Guest & Booking Channel Details")
    col4, col5, col6 = st.columns(3)
    with col4:
        country = st.text_input("Country Code (e.g., PRT, GBR, FRA, ESP)", value="PRT")
        market_segment = st.selectbox(
            "Market Segment",
            ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"]
        )
        distribution_channel = st.selectbox(
            "Distribution Channel",
            ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
        )
        customer_type = st.selectbox(
            "Customer Type",
            ["Transient", "Transient-Party", "Contract", "Group"]
        )
    with col5:
        is_repeated_guest = st.selectbox("Repeated Guest (0 = No, 1 = Yes)", [0, 1])
        previous_cancellations = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=0)
        previous_bookings_not_canceled = st.number_input("Previous Bookings Not Canceled", min_value=0, max_value=80, value=0)
        booking_changes = st.number_input("Booking Changes", min_value=0, max_value=25, value=0)
    with col6:
        reserved_room_type = st.selectbox("Reserved Room Type", ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"])
        assigned_room_type = st.selectbox("Assigned Room Type", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "P"])
        deposit_type = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
        days_in_waiting_list = st.number_input("Days in Waiting List", min_value=0, max_value=400, value=0)

    st.divider()

    st.header("3. Pricing, Agent & Special Requests")
    col7, col8, col9 = st.columns(3)
    with col7:
        adr = st.number_input("Average Daily Rate (ADR)", min_value=0.0, max_value=1000.0, value=95.0)
        required_car_parking_spaces = st.number_input("Required Car Parking Spaces", min_value=0, max_value=8, value=0)
    with col8:
        total_of_special_requests = st.number_input("Total Special Requests", min_value=0, max_value=5, value=1)
        agent = st.number_input("Agent ID (0 if none)", min_value=0, max_value=600, value=9)
    with col9:
        company = st.number_input("Company ID (0 if none)", min_value=0, max_value=600, value=0)

    st.divider()
    submitted = st.form_submit_button("Predict Cancellation", use_container_width=True)

    if submitted:
        total_nights = stays_in_week_nights + stays_in_weekend_nights
        total_guest = adults + babies + children

        new_booking = pd.DataFrame([{
            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_year": arrival_date_year,
            "arrival_date_month": arrival_date_month,
            "arrival_date_week_number": arrival_date_week_number,
            "arrival_date_day_of_month": arrival_date_day_of_month,
            "stays_in_weekend_nights": stays_in_weekend_nights,
            "stays_in_week_nights": stays_in_week_nights,
            "adults": adults,
            "children": children,
            "babies": babies,
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": is_repeated_guest,
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": previous_bookings_not_canceled,
            "reserved_room_type": reserved_room_type,
            "assigned_room_type": assigned_room_type,
            "booking_changes": booking_changes,
            "deposit_type": deposit_type,
            "agent": agent,
            "company": company,
            "days_in_waiting_list": days_in_waiting_list,
            "customer_type": customer_type,
            "adr": adr,
            "required_car_parking_spaces": required_car_parking_spaces,
            "total_of_special_requests": total_of_special_requests,
            "total_nights": total_nights,
            "total_guest": total_guest
        }])

        prediction = model.predict(new_booking)[0]

        st.divider()
        st.header("Prediction")
        if prediction == 1:
            st.error("Booking Status: Canceled (1)")
        else:
            st.success("Booking Status: Not Canceled (0)")

        st.subheader("Booking Details")
        st.dataframe(new_booking, use_container_width=True)
