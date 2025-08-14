# 🚗 Car Price Prediction (EV + Fuel)

A machine learning project that predicts the price of cars — both **Fuel-based** and **Electric Vehicles (EVs)** — using brand, model, performance specs, mileage, battery capacity, and more.

## 📌 Features
- Predict car prices for **both EVs and fuel cars**.
- Live comparison between EV and Fuel variants.
- Model performance visualization (Actual vs Predicted, Feature Importance).
- Clean Streamlit interface.

## 📊 Dataset
- Merged dataset from Fuel vehicle listings & EV specifications.
- 4,818 total entries — 4,340 Fuel, 478 EV.

## 🛠️ Tech Stack
- **Python** (Pandas, Scikit-learn, Matplotlib, Streamlit)
- **Machine Learning**: Random Forest Regressor
- **Visualization**: Matplotlib

## 📈 Model Performance
- **R² Score**: 0.95
- **MAE**: 190,113.52
- **RMSE**: 442,071.65

## 🚀 How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
