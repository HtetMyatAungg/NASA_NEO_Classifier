import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

df = pd.read_csv("neo_data.csv")

df["miss_distance_km"] = np.log1p(df["miss_distance_km"])
df["estimated_diameter_km"] = np.log1p(df["estimated_diameter_km"])

scalar = StandardScaler()
x_scaled = scalar.fit_transform(df[["miss_distance_km", 'estimated_diameter_km', "absolute_magnitude", "relative_velocity_km_s"]])
y = df["is_potentially_hazardous"].astype('int')

x_train, x_temp, y_train, y_temp = train_test_split(x_scaled, y, test_size= 0.3, stratify= y, random_state= 42)
x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = {0: weights[0], 1: weights[1]}

model = keras.Sequential(
    [
        layers.Dense(64, activation='relu', input_shape=(4,)),
        layers.Dropout(0.3),
        layers.Dense(32, activation = 'relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ]
)
model.compile(
    optimizer = keras.optimizers.Adam(learning_rate=1e-3),
    loss = keras.losses.BinaryCrossentropy(),
    metrics = [
        keras.metrics.BinaryAccuracy(), 
        tf.keras.metrics.AUC()
        ]
)

history = model.fit(
    x_train, y_train,
    validation_data = (x_val, y_val),
    epochs = 50,
    batch_size=32,
    class_weight = class_weights_dict
)

y_proba = model.predict(x_test)
y_pred = (y_proba > 0.5).astype(int)

target_names = ['non_hazardous', 'hazardous']
print(classification_report(y_test, y_pred, target_names = target_names))
print(roc_auc_score(y_test, y_proba))

print(f"Train hazardous: {y_train.sum()}")
print(f"Val hazardous: {y_val.sum()}")
print(f"Test hazardous: {y_test.sum()}")
print(len(y_temp))
print(y_temp.sum())