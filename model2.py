# Import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Sample dataset
data = {
    "Area": [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2700],
    "Bedrooms": [2, 2, 3, 3, 4, 4, 4, 5],
    "Age": [10, 8, 6, 5, 3, 2, 1, 1],
    "Price": [200000, 240000, 300000, 360000, 400000, 440000, 500000, 540000]
}

# Create dataframe
df = pd.DataFrame(data)

# Features and target
X = df[["Area", "Bedrooms", "Age"]]
y = df["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

print("Predicted Prices:", predictions)

# Predict new house price
new_house = [[2100, 3, 2]]   # Area, Bedrooms, Age
price = model.predict(new_house)

print("Predicted price for new house:", price[0])