import requests
import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import time

API_KEY = os.environ("NASA_KEY")

start = datetime(2024, 1, 1)
end = datetime(2025, 1, 1)
all_asteriods = {}

current = start
while current < end:
    chuck_end = min(current + timedelta(days=7), end)
    print(f"Fetching data from {current}")
    response = requests.get(f"https://api.nasa.gov/neo/rest/v1/feed?start_date={current.strftime('%Y-%m-%d')}&end_date={chuck_end.strftime('%Y-%m-%d')}&api_key={API_KEY}")
    data = response.json()

    if "near_earth_objects" not in data:
        print(f"Error fetching data for {current}: {data.get('error_message', 'Unknown error')}")
        break


    for date, asteroids in data["near_earth_objects"].items():
        for asteroid in asteroids:
            all_asteriods[asteroid["id"]] = {
                "name": asteroid["name"],
                "absolute_magnitude": asteroid["absolute_magnitude_h"],
                "relative_velocity_km/s": float(asteroid["close_approach_data"][0]["relative_velocity"]["kilometers_per_second"]),
                "close_approach_date": asteroid["close_approach_data"][0]["close_approach_date"],
                "miss_distance_km": float(asteroid["close_approach_data"][0]["miss_distance"]["kilometers"]),
                "estimated_diameter_km": (asteroid["estimated_diameter"]["kilometers"]["estimated_diameter_min"] + asteroid["estimated_diameter"]["kilometers"]["estimated_diameter_max"]) / 2,
                "is_potentially_hazardous": asteroid["is_potentially_hazardous_asteroid"]
            }
    current = chuck_end
    time.sleep(0.5)

df = pd.DataFrame.from_dict(all_asteriods, orient="index")
df.to_csv("neo_data.csv", index=False)
print(df.head())

