import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("neo_data.csv")
print(df.shape)
print(df.columns.to_list())
count = df["is_potentially_hazardous"].value_counts()

print(count)

plt.hist(df["absolute_magnitude"], bins = 30)
plt.xlabel("Magnitude")
plt.ylabel("Frequency")
plt.show()

plt.bar(["Hazardous", "Non-Hazardous"], height = [count[True], count[False]])
plt.show()

feature = ["absolute_magnitude", "relative_velocity_km_s", "miss_distance_km", "estimated_diameter_km"]
correlation_matrix = df[feature].corr()

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax = 1)
plt.colorbar()
plt.xticks(range(len(feature)), feature, rotation = 45, ha = "right")
plt.yticks(range(len(feature)), feature, ha = "right")

for i in range(len(feature)):
    for j in range(len(feature)):
        plt.text(j,i,f"{correlation_matrix.iloc[i,j]:.2f}", ha = "center", va= "center")
plt.tight_layout()
plt.show()