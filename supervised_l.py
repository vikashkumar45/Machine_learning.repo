from sklearn.linear_model import LinearRegression
import numpy as np

# Input (hours studied)
X = np.array([[1],[2],[3],[4],[5]])

# Output (marks)
y = np.array([10,20,30,40,50])

# Create model
model = LinearRegression()

# Train model
model.fit(X,y)

# Predict
prediction = model.predict([[6]])

print("Predicted Marks:", prediction)