import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
import os

warnings.filterwarnings('ignore')

artifact_dir = r"C:\Users\user\.gemini\antigravity\brain\b013d259-cc5d-4d0e-8e28-f0a13cb0a655"

print("Loading data...")
df = pd.read_csv('retail_sales_dataset.csv')
print(f"Dataset Shape: {df.shape}")

print("Cleaning data...")
duplicates_count = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {duplicates_count} duplicate rows.")

df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')
invalid_dates = df['Date'].isna().sum()
print(f"Found and coerced {invalid_dates} invalid date records.")

missing_before = df.isnull().sum().sum()
print(f"Missing values before cleaning: {missing_before}")

df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
missing_sales = df['Total_Sales'].isnull()
df.loc[missing_sales, 'Total_Sales'] = df.loc[missing_sales, 'Price'] * df.loc[missing_sales, 'Quantity']

missing_after = df.isnull().sum().sum()
print(f"Missing values after cleaning: {missing_after}")

df = df.sort_values('Date').reset_index(drop=True)

print("Feature Engineering...")
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

print("Generating EDA plot...")
plt.figure(figsize=(15, 6))
monthly_sales = df.groupby(df['Date'].dt.to_period('M'))['Total_Sales'].sum()
monthly_sales.index = monthly_sales.index.astype(str)
sns.lineplot(x=monthly_sales.index, y=monthly_sales.values, marker='o', color='b')
plt.title('Total Sales Over Time (Monthly)')
plt.xticks(rotation=45)
plt.ylabel('Total Sales ($)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(artifact_dir, 'eda_plot.png'))
plt.close()

print("Training model...")
daily_df = df.groupby(['Date', 'Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend'])['Total_Sales'].sum().reset_index()
features = ['Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend']
X = daily_df[features]
y = daily_df['Total_Sales']

split_index = int(len(daily_df) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
dates_test = daily_df['Date'].iloc[split_index:]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")

print("Generating Forecast plot...")
plt.figure(figsize=(16, 7))
plt.plot(dates_test, y_test, label='Actual Sales', color='blue', alpha=0.7)
plt.plot(dates_test, predictions, label='Predicted Sales (Forecast)', color='orange', alpha=0.9, linestyle='--')
plt.title('Actual vs Predicted Future Sales', fontsize=16)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(artifact_dir, 'forecast_plot.png'))
plt.close()

print("Generating Feature Importance plot...")
importances = model.feature_importances_
plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features, palette='viridis')
plt.title('Feature Importance for Predicting Sales')
plt.xlabel('Relative Importance')
plt.tight_layout()
plt.savefig(os.path.join(artifact_dir, 'feature_importance.png'))
plt.close()

print("Analysis complete!")
