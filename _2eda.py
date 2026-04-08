import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("neo_data.csv")

print(len(df))
print(df["is_potentially_hazardous"].value_counts())

print(df.info())
print(df.describe())
print(df.isnull().sum())

features = ["absolute_magnitude", "relative_velocity_km_s", "miss_distance_km", "estimated_diameter_km"]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, feature in enumerate(features):
    axes[i].hist(df[feature], bins=30, color="blue", alpha=0.7)
    axes[i].set_title(feature)
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Frequency")

plt.tight_layout()
plt.show()

#count balance
counts = df["is_potentially_hazardous"].value_counts()
plt.bar(["Non-Hazardous", "Hazardous"], counts.values, edgecolor="black")
plt.title("Distribution of Potentially Hazardous Asteroids")
plt.ylabel("Count")
plt.show()

# Correlation heatmap
numeric_df = df[features]
correlation_matrix = numeric_df.corr()

plt.figure(figsize=(8, 6))
plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(features)), features, rotation=45)
plt.yticks(range(len(features)), features)

for i in range(len(features)):
    for j in range(len(features)):
        plt.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}", ha="center", va="center", color="black")
plt.title("Correlation Heatmap of Features")
plt.tight_layout()
plt.show()

