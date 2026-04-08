# NASA NEO Hazard Classifier

A machine learning pipeline that classifies Near-Earth Objects (NEOs) as potentially hazardous or safe using data from NASA's NeoWs API.

## Overview

Built as part of a structured ML fundamentals study path. The project covers the full data science workflow — data ingestion, exploratory analysis, baseline modelling, and a neural network classifier.

## Results

| Model | Hazardous Recall | AUC-ROC |
|---|---|---|
| Random Forest (baseline) | 0.36 | 0.947 |
| Neural Network (Keras) | 1.00 | 0.958 |

## Dataset

- **Source:** [NASA NeoWs API](https://api.nasa.gov/)
- **Size:** 6,136 asteroid records (Jan 2024 – Jan 2025)
- **Class balance:** 5,830 non-hazardous, 306 potentially hazardous (~5%)

## Features Used

- `absolute_magnitude` — brightness of the asteroid (inverted scale)
- `relative_velocity_km_s` — speed relative to Earth in km/s
- `miss_distance_km` — closest approach distance in km
- `estimated_diameter_km` — average of min/max estimated diameter

## Project Structure

- _1fetch.py          # NASA API data collection
- _2eda.py            # Exploratory data analysis and preprocessing
- _3baseline.py       # Random Forest baseline model
- _4neuralnetwork.py  # Keras neural network classifier
- neo_data.csv        # Collected asteroid dataset

## Setup

**Requires Python 3.11.9** — TensorFlow is not yet compatible with Python 3.12+.

```bash
py -3.11 -m venv neo_env
neo_env\Scripts\activate
pip install -r requirements.txt
```

## Pipeline

1. **Fetch** — pulls 7-day chunks from NeoWs API across a date range, flattens nested JSON into a structured CSV
2. **EDA** — distribution plots, class balance check, correlation heatmap, log transform on skewed features
3. **Baseline** — Random Forest with `class_weight='balanced'`, evaluated on precision, recall, F1, AUC
4. **Neural Network** — feedforward network with Dropout regularisation and class weights to handle 5% minority class

## Key Design Decisions

- `np.log1p()` applied to `miss_distance_km` and `estimated_diameter_km` due to heavy right skew
- `stratify=y` on all splits to preserve the 5% hazardous ratio across train/val/test
- Class weight of ~10x on hazardous class — missing a real PHA is far more costly than a false positive
- Hazardous recall prioritised over precision for obvious real-world reasons

## Tech Stack

Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib
