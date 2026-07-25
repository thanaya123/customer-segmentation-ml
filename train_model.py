import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

print("=" * 50)
print(" CUSTOMER SEGMENTATION USING K-MEANS ")
print("=" * 50)

# ----------------------------
# Load Dataset
# ----------------------------
dataset_path = "data/Mall_Customers.csv"

df = pd.read_csv(dataset_path)

print("\nDataset Loaded Successfully!\n")

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())

# ----------------------------
# Select Features
# ----------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# ----------------------------
# Scale Data
# ----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nData Standardized Successfully!")

# ----------------------------
# Elbow Method
# ----------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.grid(True)

plt.show()

print("\nFrom the Elbow graph we choose K = 5")

# ----------------------------
# Train Final Model
# ----------------------------
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# ----------------------------
# Silhouette Score
# ----------------------------
score = silhouette_score(X_scaled, clusters)

print(f"\nSilhouette Score : {score:.3f}")

# ----------------------------
# Save Model
# ----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(kmeans, "models/kmeans_model.pkl")

joblib.dump(scaler, "models/scaler.pkl")

print("\nModel Saved Successfully!")

# ----------------------------
# Cluster Visualization
# ----------------------------
plt.figure(figsize=(10,7))

sns.scatterplot(
    x=df["Annual Income (k$)"],
    y=df["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="Set2",
    s=100
)

plt.title("Customer Segmentation")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score")

plt.legend(title="Cluster")

plt.show()

# ----------------------------
# Cluster Summary
# ----------------------------
print("\nCluster Summary\n")

print(df.groupby("Cluster").mean(numeric_only=True))

print("\nProject Completed Successfully!")