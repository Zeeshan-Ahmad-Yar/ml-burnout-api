from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, JSONResponse
from typing import List, Annotated, Dict
import pickle
import numpy as np
import pandas as pd
import sklearn



# Initilize FastAPI app

app = FastAPI(
    title='House Price Prediction',
    description='API for prediction hpuse price using a trained model Linear Regression Model.',
    version='1.0.0'
)



# Load the trained model and scaler

try:
    with open('model/linear_regression_model.pkl', 'rb') as file:
        model = pickle.load(file)

    with open('model/scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    print('Model and Scaler are loaded Successfully!')

except FileNotFoundError as e:
    print(f'Error while loaded model and scaler: {e}')
    print('Please ensure you have enter correct file path')


# make pydantic model for data validation

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float
    
    
# make pydantic model for output

class PredictionResponse(BaseModel):
    predicted_price: float
    input_features: dict


# home endpoint
@app.get('/', response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
<html lang="en">
<head>
    <title>House Price Prediction API</title>
    <head>
        <style>
            body{
                font-family: Arial, Helvetica, sans-serif;
                background: #f9f9f9;
                margin: 0;
                padding: 0;
            }
            .container{
                max-width: 500px;
                margin: 60px auto;
                background: #fff;
                border-radius: 10px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
                padding: 32px 40px 32px 40px;
                text-align: center;
            }
            h1{
                color: #2d6cdf;
                margin-bottom: 10px;
            }
            p{
                color: #444;
                margin-bottom: 24px;
            }
            a.button{
                display: inline-block;
                padding: 12px 28px;
                background: #2d6cdf;
                color: #fff;
                border-radius: 6px;
                text-decoration: none;
                font-size: 1.1em;
                font-weight: bold;
                transition: background 0.2s;
            }
            a.button:hover{
                background: #174ea6;
            }
        </style>
    </head>
</head>
<body>
    <div class="container">
        <h1>House Price Prediction API</h1>
        <p>Welcome! This API prediction california house price using a ML <b>Studens</b> check below to explore and test the API endpoint</p>
        <a href="/docs", class="button", target="_blank">Open API Documentation</a>
    </div>
</body>
</html>
"""


@app.post('/predict', response_model=PredictionResponse)
async def predict_house_price(features: HouseFeatures):
    try:
        # convert input into numpy array
        input_data = np.array([[
            features.MedInc,
            features.HouseAge,
            features.AveRooms,
            features.AveBedrms,
            features.Population,
            features.AveOccup,
            features.Latitude,
            features.Longitude
        ]])

        # scal input data using the saved scaler
        input_scaled = scaler.transform(input_data)

        # make prediction
        prediction = model.predict(input_scaled)[0]

        # convert prediction to a more reliable formate (multiply by 10,000 for actual price)
        # convert to actual price scaler
        predict_price = float(prediction * 100000)

        return PredictionResponse(
            predicted_price = predict_price,
            input_features= features.dict()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Prediction Error: {str(e)}')
    
# example usage and testing

if __name__ == '__main__':
    import uvicorn
    # run the server
    uvicorn.run(app, host='127.0.0.1', port=8000)