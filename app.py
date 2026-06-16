from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model
model = joblib.load("lr_model.pkl")

app = FastAPI(
    title="Insurance Charges Prediction API",
    description="Linear Regression model to predict medical insurance charges",
    version="1.0.0"
)

# Input schema — same features as your training data (after LabelEncoding)
class InsuranceInput(BaseModel):
    age: int
    sex: int          # 0 = female, 1 = male
    bmi: float
    children: int
    smoker: int       # 0 = no, 1 = yes
    region: int       # 0=northeast, 1=northwest, 2=southeast, 3=southwest

class PredictionOutput(BaseModel):
    predicted_charges: float

@app.get("/")
def root():
    return {"message": "Insurance Charges Prediction API is running!"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: InsuranceInput):
    import pandas as pd
    
    features = pd.DataFrame([[
        data.age,
        data.sex,
        data.bmi,
        data.children,
        data.smoker,
        data.region
    ]], columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    prediction = model.predict(features)[0]
    return {"predicted_charges": round(float(prediction), 2)}
