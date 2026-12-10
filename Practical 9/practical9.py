
# Practical 9: Principal Component Analysis (PCA)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Load dataset
df = pd.read_csv("wine_pca_dataset.csv")

print("First 5 rows of dataset:")
print(df.head())

# Step 2: Separate features and target
X = df.drop(columns=["target", "target_name"])
y = df["target_name"]

# Step 3: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData standardized successfully!")

# Step 4: Apply PCA on all components
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Step 5: Calculate explained variance
explained_variance = pca.explained_variance_ratio_

print("\nExplained Variance Ratio:")
for i, variance in enumerate(explained_variance):
    print(f"PC{i+1}: {variance:.4f} ({variance*100:.2f}%)")

# Step 6: Calculate cumulative explained variance
cumulative_variance = np.cumsum(explained_variance)

print("\nCumulative Explained Variance:")
for i, variance in enumerate(cumulative_variance):
    print(f"PC{i+1}: {variance*100:.2f}%")

# Step 7: Select components covering 95% variance
n_components = np.argmax(cumulative_variance >= 0.95) + 1

print("\nNumber of components selected:", n_components)
print("Total variance retained:",
      round(cumulative_variance[n_components-1]*100, 2), "%")

# Step 8: Reduce dataset dimensions
pca_reduced = PCA(n_components=n_components)
X_reduced = pca_reduced.fit_transform(X_scaled)

print("\nOriginal dataset shape:", X_scaled.shape)
print("Reduced dataset shape:", X_reduced.shape)

# Step 9: Plot explained variance
plt.figure(figsize=(8, 5))
plt.bar(range(1, len(explained_variance)+1),
        explained_variance * 100)

plt.xlabel("Principal Components")
plt.ylabel("Explained Variance (%)")
plt.title("Explained Variance by Principal Components")
plt.xticks(range(1, 14))
plt.grid(axis="y")
plt.show()

# Step 10: Plot cumulative explained variance
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_variance)+1),
         cumulative_variance * 100,
         marker="o")

plt.axhline(y=95, color="red", linestyle="--",
            label="95% Variance")

plt.axvline(x=n_components, color="green",
            linestyle="--", label="Selected Components")

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("Cumulative Explained Variance")
plt.legend()
plt.grid()
plt.show()

# Step 11: Visualize data in 2D using PCA
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    "PC1": X_2d[:, 0],
    "PC2": X_2d[:, 1],
    "Wine Class": y
})

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Wine Class",
    palette="Set1",
    s=80
)

plt.title("PCA - Wine Dataset (2D Visualization)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Wine Class")
plt.grid()
plt.show()

print("\nPCA Practical Completed Successfully!")
