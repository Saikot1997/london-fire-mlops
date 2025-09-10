from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os
import pandas as pd
import pickle
import lightgbm as lgb
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.sarimax import SARIMAXResults as SAR
from xgboost import XGBRegressor


# Add path to your existing code
sys.path.append('src/models')
from train_model import main as train_model_main
from train_model_ensemble import main as train_ensemble_main
from predict import main as predict_main
from predict_ensemble import main as predict_ensemble_main

app = FastAPI(title="Fire Brigade Response Time Predictor")

TARGET = "AttendanceTimeSeconds"  # Default target variable

# Input models
class TrainingRequest(BaseModel):
    start_year: int = 2021
    target: str = "AttendanceTimeSeconds" # or "TravelTimeSeconds"

class PredictionRequest(BaseModel):
    hour: int
    distance: float
    day_of_week: int
    
    # Add more fields as needed later

class PredictionRequestRow(BaseModel):
    target: str = "AttendanceTimeSeconds" # or "TravelTimeSeconds"
    row_index: int


@app.get("/")
def hello():
    return {"message": "Fire Brigade Response Time Predictor API"}



### TRAINING ENDPOINTS

@app.post("/train")
def train_model(request: TrainingRequest):
    try:
        # Use your existing training function
        out = train_model_main(request.start_year, request.target)
        return {"message": f"Model trained successfully for {request.target} : {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/train_ensemble")
def train_ensemble_model(request: TrainingRequest):
    try:
        # Use your existing training function
        out = train_ensemble_main(request.start_year, request.target)
        return {"message": f"Ensemble model trained successfully for {request.target} : {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


### PREDICTION ENDPOINTS
@app.post("/predict")
def predict(request: PredictionRequestRow):
    try:
        out = predict_main(2021, request.target, request.row_index)
        return {"message": f"Prediction successful for {request.target} : {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_ensemble")
def predict_ensemble(request: PredictionRequestRow):
    try:
        out = predict_ensemble_main(2021, request.target, request.row_index)
        return {"message": f"Ensemble prediction successful for {request.target} : {out}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

### PREDICTION ENDPOINTS

# @app.post("/predict")
# def predict(request: PredictionRequest):
# @app.post("/predict")
# def predict(request: PredictionRequestRow):


#     try:
#         # Load test data
#         X_test = pd.read_csv(f"data/processed/X_test_2021_{''.join([char for char in request.target if char.isupper()])}.csv")

#         # Validate row index
#         if request.row_index >= len(X_test) or request.row_index < 0:
#             raise HTTPException(
#                 status_code=400, 
#                 detail=f"Row index must be between 0 and {len(X_test)-1}"
#             )
        
#         # Get the specific row
#         test_row = X_test.iloc[request.row_index:request.row_index+1]  # Keep as DataFrame
        
#         # Remove DateOfCall_dt column for prediction (like in your predict.py)
#         test_row = test_row.drop(columns=['DateOfCall_dt'], errors='ignore')
        
#         # Load the trained model
#         model_path = f"models/lgbm_model_{''.join([char for char in request.target  if char.isupper()])}.txt"

#         if not os.path.exists(model_path):
#             raise HTTPException(
#                 status_code=404, 
#                 detail="No trained model found. Train a model first using /train endpoint."
#             )
        
#         # Load LightGBM model and make prediction
#         model = lgb.Booster(model_file=model_path)
#         prediction = model.predict(test_row)[0]  # Get single prediction value
        
#         return {
#             "row_index": request.row_index,
#             "predicted_time_seconds": float(prediction),
#             "predicted_time_minutes": round(float(prediction) / 60, 2),
#             "input_data": X_test.iloc[request.row_index].to_dict()  # Show original row with DateOfCall_dt
#         }
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
# @app.post("/predict_ensemble")
# def predict_ensemble(request: PredictionRequest):
#     try:
#         # Load test data
#         X_test = pd.read_csv(f"data/processed/X_test_2021_{''.join([char for char in request.target if char.isupper()])}.csv")

#         # Validate row index
#         if request.row_index >= len(X_test) or request.row_index < 0:
#             raise HTTPException(
#                 status_code=400, 
#                 detail=f"Row index must be between 0 and {len(X_test)-1}"
#             )
        
#         # Get the specific row
#         test_row = X_test.iloc[request.row_index:request.row_index+1]  # Keep as DataFrame
        
#         # Remove DateOfCall_dt column for prediction (like in your predict.py)
#         test_row = test_row.drop(columns=['DateOfCall_dt'], errors='ignore')


#         # Try to load the model
#         model1_path = f"models/sarimax_model_e1_{''.join([char for char in request.target  if char.isupper()])}.pkl"
        
#         model2_path = f"models/xgb_model_e2_{''.join([char for char in request.target  if char.isupper()])}.pkl"

#         if not os.path.exists(model1_path) or not os.path.exists(model2_path):
#             raise HTTPException(status_code=404, detail="No trained model found. Train a model first.")

#         # Load SARIMAX model and make prediction
#         model1 = SARIMAX.load(model1_path)
#         prediction = model1.forecast(steps=1, exog=test_row)[0]  # Get single prediction value

#         model2 = XGBRegressor()
#         model2.load_model(model2_path)
#         prediction2 = model2.predict(test_row)[0]



#         return {
#             "predicted_time_seconds": prediction,
#             "predicted_time_minutes": round(prediction / 60, 1),
#             "inputs": request.dict()
#         }
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")