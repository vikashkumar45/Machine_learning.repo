# Import libraries
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
# Hours studied (Input)
X = np.array([[1], [2], [3], [4], [5]])

# Marks (Output)
y = np.array([10, 20, 30, 40, 50])

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict marks for 6 hours study
prediction = model.predict([[6]])

print("Predicted Marks:", prediction)