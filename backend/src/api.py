from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Student Dropout Prediction API")

# Add CORS middleware to allow requests from the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Load models on startup
# Using absolute path logic relative to this file or assuming CWD is backend/
MODEL_PATH = "models/"
# Ensure we can find the models if running from backend root
if not os.path.exists(MODEL_PATH):
    # Try looking one level up if we are in src (though usually run from root)
    if os.path.exists(f"../{MODEL_PATH}"):
         MODEL_PATH = f"../{MODEL_PATH}"

try:
    with open(f"{MODEL_PATH}logistic_regression.pkl", "rb") as f:
        log_reg = pickle.load(f)
    with open(f"{MODEL_PATH}random_forest.pkl", "rb") as f:
        rf = pickle.load(f)
    with open(f"{MODEL_PATH}scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODEL_PATH}label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
except FileNotFoundError as e:
    print(f"Error loading models: {e}. Make sure you run train.py first!")
    # We don't raise error here to allow app to start even if models missing (for debugging)
    log_reg, rf, scaler, encoders = None, None, None, None

class StudentData(BaseModel):
    age_band: str  # "0-35", "35-55", "55<="
    highest_education: str  # "No Formal", "Lower Than A Level", "A Level", etc.
    score: float  # Average assignment score
    total_clicks: int  # Total VLE clicks
    active_days: int  # Unique active days

@app.post("/predict")
def predict_dropout(student: StudentData):
    if not log_reg or not rf:
        raise HTTPException(status_code=500, detail="Models not loaded. Please run training script first.")

    try:
        # Convert to DataFrame
        data = student.dict()
        df = pd.DataFrame([data])
        
        # Encode categorical
        # Handle unseen labels carefully or assume input is valid as per dropdowns
        # Note: transform expects array-like.
        
        # Safe transform helper
        def safe_transform(encoder, value):
            try:
                return encoder.transform([value])
            except ValueError:
                # Fallback or error. For now, try to find closest or default.
                # In a real app we might want to handle this better.
                # Attempt to use the first class if unknown
                return [0] 

        df['age_band'] = encoders['age_band'].transform([df['age_band']])
        df['highest_education'] = encoders['highest_education'].transform([df['highest_education']])
        
        # Create engineered features
        median_clicks = 300  # From training data analysis
        median_score = 70
        df['low_engagement'] = (df['total_clicks'] < median_clicks).astype(int)
        df['poor_performance'] = (df['score'] < median_score).astype(int)
        
        # We need to inverse transform or know the encoded value for '55<=' to compare?
        # Actually in the training script: df['is_mature'] = (df['age_band'] == '55<=').astype(int) BEFORE encoding.
        # But here we encoded 'age_band' already. 
        # Wait, the training script does feature engineering BEFORE encoding.
        # So we should calculate these checks BEFORE encoding the main columns if we rely on string values.
        # However, the user provided code creates features in a specific order. 
        # API code provided by user:
        # df['is_mature'] = (df['age_band'] == encoders['age_band'].transform(['55<='])[0]).astype(int)
        # This checks the ENCODED value. This is correct logic if consistent.
        
        df['is_mature'] = (df['age_band'] == encoders['age_band'].transform(['55<='])[0]).astype(int)
        
        # Same for education
        df['low_education'] = (df['highest_education'].isin([
            encoders['highest_education'].transform(['No Formal quals'])[0],
            encoders['highest_education'].transform(['Lower Than A Level'])[0]
        ])).astype(int)
        
        # Scale numerical
        numerical_cols = ['score', 'total_clicks', 'active_days']
        df[numerical_cols] = scaler.transform(df[numerical_cols])
        
        # Reorder columns to match training
        feature_cols = [
            'age_band', 'highest_education', 'score', 'total_clicks', 
            'active_days', 'low_engagement', 'poor_performance', 
            'is_mature', 'low_education'
        ]
        df = df[feature_cols]

        # Predict
        log_reg_proba = log_reg.predict_proba(df)[0][1]
        rf_proba = rf.predict_proba(df)[0][1]
        
        # Ensemble prediction (average)
        ensemble_proba = (log_reg_proba + rf_proba) / 2
        
        return {
            "student_data": data,
            "predictions": {
                "logistic_regression": round(log_reg_proba, 3),
                "random_forest": round(rf_proba, 3),
                "ensemble": round(ensemble_proba, 3)
            },
            "risk_level": "High" if ensemble_proba > 0.6 else "Medium" if ensemble_proba > 0.3 else "Low"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "Student Dropout Prediction API is running"}
