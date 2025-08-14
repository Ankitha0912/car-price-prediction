import pandas as pd
import random

# ==== 1. Load fuel dataset ====
fuel_df = pd.read_csv("Data/car_data.csv")

# Extract brand/model from name if missing
if 'name' in fuel_df.columns:
    fuel_df['brand'] = fuel_df['name'].apply(lambda x: str(x).split()[0] if pd.notnull(x) else None)
    fuel_df['model'] = fuel_df['name'].apply(lambda x: ' '.join(str(x).split()[1:]) if pd.notnull(x) else None)

fuel_df.rename(columns={
    'year': 'year',
    'selling_price': 'price',
    'fuel': 'fuel_type',
    'seats': 'seats'
}, inplace=True)

fuel_df['vehicle_type'] = 'Fuel'

# ==== 2. Load EV dataset ====
ev_df = pd.read_csv("Data/electric_car.csv")

# Generate realistic EV prices
ev_price_ranges = {
    "Tesla": (3500000, 8000000),
    "Tata": (1000000, 2500000),
    "MG": (2000000, 3500000),
    "BYD": (3000000, 5000000),
    "Hyundai": (2000000, 4000000),
    "Kia": (2500000, 4500000),
    "Mercedes": (8000000, 15000000),
    "BMW": (7000000, 14000000),
    "Audi": (6000000, 12000000),
    "Porsche": (15000000, 25000000)
}

def assign_ev_price(brand):
    if brand in ev_price_ranges:
        low, high = ev_price_ranges[brand]
        return random.randint(low, high)
    else:
        return random.randint(1500000, 5000000)

ev_df['price'] = ev_df['brand'].apply(assign_ev_price)
ev_df['vehicle_type'] = 'Electric'

# Rename EV dataset columns to match fuel dataset
ev_df.rename(columns={
    'top_speed_kmh': 'top_speed',
    'battery_capacity_kWh': 'battery_capacity_kWh',
    'efficiency_wh_per_km': 'efficiency_wh_per_km',
    'range_km': 'range_km',
    'seats': 'seats',
    'drivetrain': 'drivetrain',
    'segment': 'segment',
    'car_body_type': 'car_body_type'
}, inplace=True)

# ==== 3. Align both datasets ====
final_columns = [
    'brand', 'model', 'year', 'price', 'top_speed', 'seats', 'drivetrain', 'segment', 'car_body_type',
    'battery_capacity_kWh', 'efficiency_wh_per_km', 'range_km', 'mileage_kmpl', 'fuel_type', 'vehicle_type'
]

for col in final_columns:
    if col not in fuel_df.columns:
        fuel_df[col] = None
    if col not in ev_df.columns:
        ev_df[col] = None

fuel_df = fuel_df[final_columns]
ev_df = ev_df[final_columns]

# ==== 4. Merge datasets ====
combined_df = pd.concat([fuel_df, ev_df], ignore_index=True)

# ==== 5. Save & verify ====
combined_df.to_csv("Data/combined_cars_dataset.csv", index=False)

print("Combined dataset shape:", combined_df.shape)
print(combined_df['vehicle_type'].value_counts())
