# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset (Hours studied vs Marks)
data = {
    "Hours": [1,2,3,4,5,6,7,8,9,10],
    "Marks": [10,20,30,40,50,60,70,80,90,100]
}

df = pd.DataFrame(data)

# Split data into input (X) and output (y)
X = df[["Hours"]]
y = df["Marks"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict marks
predicted_marks = model.predict(X_test)

print("Predicted Marks:", predicted_marks)

# Predict for custom input
hours = [[5.5]]
prediction = model.predict(hours)

print("Marks for 5.5 hours study:", prediction[0])

# Plot graph
plt.scatter(X, y, color="blue")
plt.plot(X, model.predict(X), color="red")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Marks Prediction Model")
plt.show()