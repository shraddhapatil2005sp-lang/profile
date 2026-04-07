import joblib
import pandas as pd

model = joblib.load("industry_model.pkl")
data = pd.read_csv("sensor_data.csv")

features = data[['pH','TDS','Turbidity','NH3','H2S','CO']]
predictions = model.predict(features)

print("Predicted Industries:")
print(predictions)
