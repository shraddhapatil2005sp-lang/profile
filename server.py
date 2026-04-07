from flask import Flask, render_template
import pandas as pd
import pickle

app = Flask(__name__)

print("Starting server...")   # 👈 check print

# Load data
data = pd.read_csv("sensor_data.csv")

# Load model
with open("industry_model.pkl", "rb") as f:
    model = pickle.load(f)

# Pollution Score
def calculate_pollution_score(row):
    score = 0
    score += abs(7 - row['pH']) * 10
    score += (row['TDS'] / 2000) * 20
    score += (row['Turbidity'] / 500) * 20
    score += (row['NH3'] / 100) * 15
    score += (row['H2S'] / 100) * 15
    score += (row['CO'] / 50) * 20
    return round(min(score, 100), 2)

data['Pollution_Score'] = data.apply(calculate_pollution_score, axis=1)

# Prediction
features = ['pH', 'TDS', 'Turbidity', 'Temp', 'NH3', 'H2S', 'CO']
data['Prediction'] = model.predict(data[features])

# Routes
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/get_data')
def get_data():
    return data.to_json(orient='records')

# Run server
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)