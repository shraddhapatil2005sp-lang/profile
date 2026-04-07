import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("industry_data.csv")

# Features and target
X = data[['pH', 'TDS', 'Turbidity', 'Temp', 'NH3', 'H2S', 'CO']]
y = data['Industry']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model properly
with open("industry_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model created successfully")
