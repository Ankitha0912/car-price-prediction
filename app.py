import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Load model
model = joblib.load("car_price_model.pkl")

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")
st.title("🚗 Car Price Prediction App")
st.write("Compare the price of the same car as Fuel-powered vs Electric, and view model performance.")

# ==== SECTION 1: Prediction ====
st.header("1️⃣ Price Prediction")

# ==== Input fields ====
brand = st.text_input("Brand", "Tesla")
model_name = st.text_input("Model", "Model 3")
year = st.number_input("Year", min_value=1990, max_value=2025, value=2023)
top_speed = st.number_input("Top Speed (km/h)", min_value=0, value=261)
seats = st.number_input("Seats", min_value=1, max_value=10, value=5)
drivetrain = st.selectbox("Drivetrain", ["Unknown", "FWD", "RWD", "AWD"])
segment = st.selectbox("Segment", ["Unknown", "Sedan", "SUV", "Hatchback", "Truck"])
car_body_type = st.selectbox("Car Body Type", ["Unknown", "Sedan", "SUV", "Hatchback", "Coupe"])

# Battery/Efficiency for EV
battery_capacity = st.number_input("Battery Capacity (kWh) - For EV", min_value=0, value=82)
efficiency = st.number_input("Efficiency (Wh/km) - For EV", min_value=0, value=150)
range_km = st.number_input("Range (km) - For EV", min_value=0, value=500)

# Mileage for Fuel
mileage_kmpl = st.number_input("Mileage (km/l) - For Fuel", min_value=0, value=15)

# ==== Prediction button ====
if st.button("Compare Prices"):
    # Fuel version
    fuel_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "year": year,
        "top_speed": top_speed,
        "seats": seats,
        "drivetrain": drivetrain,
        "segment": segment,
        "car_body_type": car_body_type,
        "battery_capacity_kWh": 0,
        "efficiency_wh_per_km": 0,
        "range_km": 0,
        "mileage_kmpl": mileage_kmpl,
        "fuel_type": "Petrol",
        "vehicle_type": "Fuel"
    }])

    # Electric version
    ev_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "year": year,
        "top_speed": top_speed,
        "seats": seats,
        "drivetrain": drivetrain,
        "segment": segment,
        "car_body_type": car_body_type,
        "battery_capacity_kWh": battery_capacity,
        "efficiency_wh_per_km": efficiency,
        "range_km": range_km,
        "mileage_kmpl": 0,
        "fuel_type": "Electric",
        "vehicle_type": "Electric"
    }])

    # Predictions
    price_fuel = model.predict(fuel_df)[0]
    price_ev = model.predict(ev_df)[0]

    # Display results
    col1, col2 = st.columns(2)
    col1.metric("Fuel Car Price", f"₹{price_fuel:,.2f}")
    col2.metric("Electric Car Price", f"₹{price_ev:,.2f}")

    if price_ev < price_fuel:
        st.success("✅ Electric version is cheaper!")
    else:
        st.warning("💡 Fuel version is cheaper!")

# ==== SECTION 2: Model Performance ====
st.header("2️⃣ Model Performance")

if st.button("Show Performance Plots"):
    # Load data
    df = pd.read_csv("combined.csv")
    X = df.drop("price", axis=1)
    y = df["price"]

    # Predictions
    y_pred = model.predict(X)

    # Feature names & importance
    feature_names = list(model.named_steps['preprocessor'].transformers_[0][1].get_feature_names_out(
        X.select_dtypes(include=["object"]).columns)) \
        + list(X.select_dtypes(exclude=["object"]).columns)
    importances = model.named_steps['regressor'].feature_importances_
    indices = np.argsort(importances)[::-1]

    # Top 15
    top_n = 15
    top_indices = indices[:top_n]
    top_features = [feature_names[i] for i in top_indices]

    # Color mapping
    colors = []
    for feat in top_features:
        if "Electric" in feat or "battery" in feat or "range" in feat or "efficiency" in feat:
            colors.append("green")  # EV related
        elif "Fuel" in feat or "mileage" in feat:
            colors.append("orange")  # Fuel related
        else:
            colors.append("skyblue")  # Other/brand

    # Side-by-side plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))

    # Plot 1: Actual vs Predicted
    ax1.scatter(y, y_pred, alpha=0.5, s=15)
    ax1.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=1)
    ax1.set_xlabel("Actual Price", fontsize=8)
    ax1.set_ylabel("Predicted Price", fontsize=8)
    ax1.set_title("Actual vs Predicted", fontsize=10)

    # Plot 2: Top 15 Feature Importance with Colors
    ax2.bar(range(top_n), importances[top_indices], color=colors)
    ax2.set_xticks(range(top_n))
    ax2.set_xticklabels(top_features, rotation=90, ha="center", fontsize=6)
    ax2.set_title("Top 15 Features", fontsize=10)

    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
