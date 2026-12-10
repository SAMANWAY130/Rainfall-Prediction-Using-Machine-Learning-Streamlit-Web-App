import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
model = joblib.load('rain_model_compressed.pkl')
clm = pickle.load(open("enco_clm.pkl", 'rb'))
scaler = pickle.load(open('scaler (1).pkl', 'rb'))
st.title("Rain detection")
st.subheader("give input details")
location  = st.selectbox("select location", ['Albury',
 'BadgerysCreek',
 'Cobar',
 'CoffsHarbour',
 'Moree',
 'Newcastle',
 'NorahHead',
 'NorfolkIsland',
 'Penrith',
 'Richmond',
 'Sydney',
 'SydneyAirport',
 'WaggaWagga',
 'Williamtown',
 'Wollongong',
 'Canberra',
 'Tuggeranong',
 'MountGinini',
 'Ballarat',
 'Bendigo',
 'Sale',
 'MelbourneAirport',
 'Melbourne',
 'Mildura',
 'Nhil',
 'Portland',
 'Watsonia',
 'Dartmoor',
 'Brisbane',
 'Cairns',
 'GoldCoast',
 'Townsville',
 'Adelaide',
 'MountGambier',
 'Nuriootpa',
 'Woomera',
 'Albany',
 'Witchcliffe',
 'PearceRAAF',
 'PerthAirport',
 'Perth',
 'SalmonGums',
 'Walpole',
 'Hobart',
 'Launceston',
 'AliceSprings',
 'Darwin',
 'Katherine',
 'Uluru']

)
WindGustDir = st.selectbox("select  WindGustDir" ,['W',
 'WNW',
 'WSW',
 'NE',
 'NNW',
 'N',
 'NNE',
 'SW',
 'ENE',
 'SSE',
 'S',
 'NW',
 'SE',
 'ESE',
 'E',
 'SSW']


)
WindDir9am = st.selectbox("select  WindDir9am" ,['W',
 'NNW',
 'SE',
 'ENE',
 'SW',
 'SSE',
 'S',
 'NE',
 'SSW',
 'N',
 'WSW',
 'ESE',
 'E',
 'NW',
 'WNW',
 'NNE'])

WindDir3pm = st.selectbox("select  WindDir3pm" ,['W',
 'NNW',
 'SE',
 'ENE',
 'SW',
 'SSE',
 'S',
 'NE',
 'SSW',
 'N',
 'WSW',
 'ESE',
 'E',
 'NW',
 'WNW',
 'NNE'])
MinTemp = st.number_input("Minimum Temperature", value=15.0)
MaxTemp = st.number_input("Maximum Temperature", value=25.0)
Rainfall = st.number_input("Rainfall", value=0.0)
Evaporation = st.number_input("Evaporation", value=5.0)
Sunshine = st.number_input("Sunshine", value=8.0)

WindGustSpeed = st.number_input("Wind Gust Speed", value=40.0)
WindSpeed9am = st.number_input("Wind Speed 9am", value=15.0)
WindSpeed3pm = st.number_input("Wind Speed 3pm", value=20.0)

Humidity9am = st.number_input("Humidity 9am", value=70.0)
Humidity3pm = st.number_input("Humidity 3pm", value=50.0)

Pressure9am = st.number_input("Pressure 9am", value=1015.0)
Pressure3pm = st.number_input("Pressure 3pm", value=1013.0)

Cloud9am = st.number_input("Cloud 9am", min_value=0.0, max_value=8.0, value=4.0)
Cloud3pm = st.number_input("Cloud 3pm", min_value=0.0, max_value=8.0, value=4.0)

Temp9am = st.number_input("Temperature 9am", value=20.0)
Temp3pm = st.number_input("Temperature 3pm", value=24.0)

RainToday = st.selectbox("Rain Today", ["Yes", "No"])
Year = st.number_input("Year", min_value=2008, max_value=2030, value=2017)
Month = st.selectbox("Month", list(range(1, 13)))

data = pd.DataFrame({
    'Location': [location],
    'MinTemp': [MinTemp],
    'MaxTemp': [MaxTemp],
    'Rainfall': [Rainfall],
    'Evaporation': [Evaporation],
    'Sunshine': [Sunshine],
    'WindGustDir': [WindGustDir],
    'WindGustSpeed': [WindGustSpeed],
    'WindDir9am': [WindDir9am],
    'WindDir3pm': [WindDir3pm],
    'WindSpeed9am': [WindSpeed9am],
    'WindSpeed3pm': [WindSpeed3pm],
    'Humidity9am': [Humidity9am],
    'Humidity3pm': [Humidity3pm],
    'Pressure9am': [Pressure9am],
    'Pressure3pm': [Pressure3pm],
    'Cloud9am': [Cloud9am],
    'Cloud3pm': [Cloud3pm],
    'Temp9am': [Temp9am],
    'Temp3pm': [Temp3pm],
    'RainToday': [RainToday],
    'year': [Year],
    'month': [Month]
})
if st.button("Predict Rain"):

    data = pd.get_dummies(data)

    data = data.reindex(columns=clm, fill_value=0)

    data = scaler.transform(data)

    prediction = model.predict(data)
    if prediction[0] == 1:
        st.error("🌧️ Rain is expected tomorrow!")
    else:
        st.success("☀️ No rain is expected tomorrow!")
