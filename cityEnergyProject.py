# ==========================================
# CITY ENERGY CONSUMPTION ANALYSIS PROJECT
# ==========================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ==========================================
# STEP 1: GENERATE SYNTHETIC DATASET
# ==========================================

np.random.seed(42)

# Create dates for 1 year

dates = pd.date_range(start='2024-01-01', periods=365)

# Number of zones
zones = [1, 2, 3, 4, 5]

# Empty list to store data
rows = []

for date in dates:
    for zone in zones:

        # Generate realistic temperature
        temperature = np.random.normal(30, 5)

        # Generate realistic humidity
        humidity = np.random.randint(40, 90)

        # Special event (0 or 1)
        event = np.random.choice([0, 1], p=[0.9, 0.1])

        # Base energy depends on zone
        base_energy = 500 + (zone * 50)

        # Energy consumption formula
        energy = (
            base_energy +
            (temperature * 8) +
            (humidity * 2) +
            (event * 150) +
            np.random.normal(0, 20)
        )

        rows.append([
            date,
            zone,
            round(temperature, 2),
            humidity,
            event,
            round(energy, 2)
        ])

# Create DataFrame

df = pd.DataFrame(rows, columns=[
    'Date',
    'ZoneID',
    'AvgTemperature',
    'Humidity',
    'SpecialEvent',
    'EnergyConsumption'
])

# Save dataset

df.to_csv('energy_data.csv', index=False)

print("Dataset generated successfully!")
print(df.head())

# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# Add Month column

df['Month'] = df['Date'].dt.month

# ==========================================
# STEP 3: DATA ANALYSIS
# ==========================================

# Monthly average consumption
monthly_avg = df.groupby('Month')['EnergyConsumption'].mean()

print("\nMonthly Average Consumption")
print(monthly_avg)

# Zone-wise average consumption
zone_avg = df.groupby('ZoneID')['EnergyConsumption'].mean()

print("\nZone-wise Average Consumption")
print(zone_avg)

# Correlation matrix
correlation = df[['AvgTemperature', 'Humidity',
                  'SpecialEvent', 'EnergyConsumption']].corr()

print("\nCorrelation Matrix")
print(correlation)

# ==========================================
# STEP 4: VISUALIZATION
# ==========================================

# ---------- Plot 1 ----------
# Monthly Energy Consumption Trend

plt.figure(figsize=(10, 5))
monthly_avg.plot(marker='o')
plt.title('Monthly Energy Consumption Trend')
plt.xlabel('Month')
plt.ylabel('Average Energy Consumption')
plt.grid(True)
plt.show()

# ---------- Plot 2 ----------
# Correlation Heatmap

plt.figure(figsize=(8, 5))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# ---------- Plot 3 ----------
# Event vs Non-Event Energy Consumption

event_avg = df.groupby('SpecialEvent')['EnergyConsumption'].mean()

plt.figure(figsize=(6, 5))
plt.bar(['No Event', 'Event'], event_avg)
plt.title('Event vs Non-Event Energy Usage')
plt.ylabel('Average Energy Consumption')
plt.show()

# ==========================================
# STEP 5: MACHINE LEARNING MODEL
# ==========================================

# Features
X = df[[
    'ZoneID',
    'AvgTemperature',
    'Humidity',
    'SpecialEvent'
]]

# Target
y = df['EnergyConsumption']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# LINEAR REGRESSION MODEL
# ==========================================

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predictions
lr_predictions = lr_model.predict(X_test)

# MAE
lr_mae = mean_absolute_error(y_test, lr_predictions)

print("\nLinear Regression MAE:", round(lr_mae, 2))

# ==========================================
# RANDOM FOREST MODEL
# ==========================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)

print("Random Forest MAE:", round(rf_mae, 2))

# ==========================================
# BEST MODEL SELECTION
# ==========================================

if rf_mae < lr_mae:
    best_model = rf_model
    print("\nRandom Forest selected as best model")
else:
    best_model = lr_model
    print("\nLinear Regression selected as best model")

# ==========================================
# STEP 6: INTERACTIVE CONSOLE INTERFACE
# ==========================================

print("\n=========== ENERGY PREDICTION SYSTEM ===========")

try:
    zone = int(input("Enter Zone ID (1-5): "))

    if zone not in [1, 2, 3, 4, 5]:
        raise ValueError("Zone ID must be between 1 and 5")

    temperature = float(input("Enter Tomorrow's Temperature: "))

    if temperature < -10 or temperature > 60:
        raise ValueError("Temperature out of realistic range")

    humidity = int(input("Enter Tomorrow's Humidity: "))

    if humidity < 0 or humidity > 100:
        raise ValueError("Humidity must be between 0 and 100")

    event = int(input("Special Event? (0 = No, 1 = Yes): "))

    if event not in [0, 1]:
        raise ValueError("Event must be 0 or 1")

    # Prediction
    prediction = best_model.predict([[zone, temperature, humidity, event]])

    print("\nPredicted Energy Consumption:")
    print(round(prediction[0], 2), "kWh")

except ValueError as e:
    print("Input Error:", e)

except Exception as e:
    print("Unexpected Error:", e)

# ==========================================
# END OF PROJECT
# ==========================================