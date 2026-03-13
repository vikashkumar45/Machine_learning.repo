# Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Sample dataset (Income, Spending Score)
X = np.array([
    [25, 60],
    [30, 65],
    [35, 70],
    [40, 75],
    [45, 80],
    [50, 20],
    [55, 25],
    [60, 30],
    [65, 35],
    [70, 40]
])

# Create KMeans model
kmeans = KMeans(n_clusters=2)

# Train the model
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Plot clusters
plt.scatter(X[:,0], X[:,1], c=labels, cmap='rainbow')
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Clustering")
plt.show()