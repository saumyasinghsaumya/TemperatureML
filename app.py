import streamlit as st
import joblib
import pandas as pd


with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )


# Load model
model = joblib.load("models/weather_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

# Load dataset
df = pd.read_csv("data/temperature_data.csv")

st.set_page_config(page_title="Weather Forecast AI", layout="wide")



st.title(" Weather Forecast AI Dashboard")

# ==========================
# Metrics
# ==========================
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Current Temp",
        f"{df['Temperature'].iloc[-1]:.1f}"
    )

with col2:
    st.metric(
        "Average Temp",
        f"{df['Temperature'].mean():.1f}"
    )

with col3:
    st.metric(
        "Maximum Temp",
        f"{df['Temperature'].max():.1f}"
    )

st.divider()

# ==========================
# Prediction Section
# ==========================
st.header("Weather Prediction")

temperature = st.number_input("Temperature")
min_temp = st.number_input("Min Temp")
max_temp = st.number_input("Max Temp")
average = st.number_input("Average Temp")

if st.button("Predict"):

    data = pd.DataFrame(
        [[temperature, min_temp, max_temp, average]],
        columns=["Temperature", "Min", "Max", "Average"]
    )

    prediction = model.predict(data)

    weather = encoder.inverse_transform(prediction)

    st.success(f"Predicted Weather: {weather[0]}")

st.divider()

# ==========================
# Temperature Trend
# ==========================
st.header("Temperature Trend")

st.subheader("Temperature Readings")

st.line_chart(df["Temperature"])
# ==========================
# Min Max Average
# ==========================
st.header("Temperature Analytics")



st.line_chart(
    df[["Temperature", "Min", "Max", "Average"]]
)

# ==========================
# Weather Distribution
# ==========================
st.header("Weather Distribution")

weather_counts = df["Weather"].value_counts()

st.bar_chart(weather_counts)