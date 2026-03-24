
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("Lab 22 winequality-red.csv")
print(df.head())  # optional: check first 5 rows

# Split features and target

x = df.drop(['quality'], axis=1)
y = df['quality']
# Train model
model = LinearRegression()
model.fit(x, y)

# Save model
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained and saved successfully")