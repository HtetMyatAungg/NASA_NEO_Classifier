from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

df = pd.read_csv("neo_data.csv")

df["miss_distance_km"] = np.log1p(df["miss_distance_km"])
df["estimated_diameter_km"] = np.log1p(df["estimated_diameter_km"])

x = df[["absolute_magnitude", "relative_velocity_km_s", "miss_distance_km", "estimated_diameter_km"]]
y = df["is_potentially_hazardous"].astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(x)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size= 0.3 , stratify=y)

clf = RandomForestClassifier(class_weight='balanced', random_state=42)
clf.fit(X_train, y_train)

target_names = ['non_hazardous', 'hazardous']
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names= target_names))

y_proba = clf.predict_proba(X_test)[:,1]
print(roc_auc_score(y_test, y_proba))


