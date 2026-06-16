import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# Load data
df = pd.read_csv("insurance - insurance.csv")

# Encode categorical columns
lb = LabelEncoder()
df['sex']    = lb.fit_transform(df['sex'])      # female=0, male=1
df['smoker'] = lb.fit_transform(df['smoker'])   # no=0, yes=1
df['region'] = lb.fit_transform(df['region'])   # northeast=0, northwest=1, southeast=2, southwest=3

# Features & target
x = df.drop(columns=['charges'])
y = df['charges']

# Train/test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Train model
lr = LinearRegression()
lr.fit(x_train, y_train)

# Evaluate
y_pred = lr.predict(x_test)
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")

# Save model
joblib.dump(lr, "lr_model.pkl")
print("Model saved as lr_model.pkl")