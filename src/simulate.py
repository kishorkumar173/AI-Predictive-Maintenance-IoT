import joblib
import numpy as np
import time
import random

model = joblib.load('E:/AI-Predictive-Maintenance-IoT/models/predictive_model.pkl')
scaler = joblib.load('E:/AI-Predictive-Maintenance-IoT/models/scaler.pkl')

while True:
    # Simulated sensor data
    air_temp = random.randint(290, 320)
    process_temp = random.randint(300, 330)
    speed = random.randint(1400, 1600)
    torque = random.randint(30, 60)
    wear = random.randint(0, 250)

    # One-hot encoding
    type_L = random.choice([0, 1])
    type_M = 1 if type_L == 0 else 0
    type_H = 0

    sample = np.array([[air_temp, process_temp, speed, torque, wear, type_L, type_M, type_H]])

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    print(f"\nSensor Data → Temp:{air_temp}, Speed:{speed}, Torque:{torque}")

    if prediction[0] == 1:
        print("⚠️ FAILURE PREDICTED 🚨")
    else:
        print("✅ MACHINE NORMAL")

    time.sleep(2)