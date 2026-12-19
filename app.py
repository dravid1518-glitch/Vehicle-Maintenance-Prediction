import streamlit as st
import pandas as pd
from model import model

st.title("Vehicle Maintenance Predictor")


vehicle_type = st.selectbox("Vehicle Type", ["Car", "Van", "Truck", "Bus"])
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])
vehicle_age = st.number_input("Vehicle Age (Years)", 0.0, 30.0)
mileage = st.number_input("Mileage (KM)", 0.0, 1500000.0)
daily_distance = st.number_input("Average Daily Distance (KM)", 0.0, 1000.0)
engine_hours = st.number_input("Engine Hours", 0.0, 50000.0)
last_service = st.number_input("Last Service (Days Ago)", 0.0, 1000.0)
prev_repairs = st.number_input("Previous Repairs Count", 0, 30)
engine_temp = st.number_input("Engine Temperature (°C)", 50.0, 150.0)
engine_vib = st.number_input("Engine Vibration Level", 0.0, 3.0)
battery_volt = st.number_input("Battery Voltage (V)", 9.0, 16.0)
oil_pressure = st.number_input("Oil Pressure (PSI)", 5.0, 80.0)
brake_wear = st.number_input("Brake Wear (%)", 0.0, 100.0)
tire_pressure = st.number_input("Tire Pressure (PSI)", 20.0, 120.0)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        'Vehicle_Type': vehicle_type,
        'Vehicle_Age_Years': vehicle_age,
        'Fuel_Type': fuel_type,
        'Mileage_KM': mileage,
        'Average_Daily_Distance_KM': daily_distance,
        'Engine_Hours': engine_hours,
        'Last_Service_Days_Ago': last_service,
        'Previous_Repairs_Count': prev_repairs,
        'Engine_Temperature_C': engine_temp,
        'Engine_Vibration_Level': engine_vib,
        'Battery_Voltage': battery_volt,
        'Oil_Pressure': oil_pressure,
        'Brake_Wear_Percentage': brake_wear,
        'Tire_Pressure_PSI': tire_pressure
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("Maintenance Required")
    else:
        st.success("No Maintenance Required")
