import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

class StudentDataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_and_merge_data(self):
        """Load and merge OULAD tables"""
        # OULAD has multiple CSVs - merge them
        students = pd.read_csv(f"{self.data_path}studentInfo.csv")
        assessments = pd.read_csv(f"{self.data_path}studentAssessment.csv")
        vle = pd.read_csv(f"{self.data_path}studentVle.csv")
        
        # Merge on student ID
        merged = students.merge(
            assessments.groupby('id_student')['score'].mean().reset_index(),
            on='id_student', how='left'
        )
        
        # Add VLE engagement features
        vle_engagement = vle.groupby('id_student').agg({
            'sum_click': 'sum',
            'date': 'nunique'
        }).reset_index()
        vle_engagement.columns = ['id_student', 'total_clicks', 'active_days']
        
        merged = merged.merge(vle_engagement, on='id_student', how='left')
        return merged
    
    def create_features(self, df):
        """Feature engineering"""
        df = df.copy()
        
        # Fill missing values
        df['score'].fillna(0, inplace=True)
        # Fix: 'score' was populated from aggregating studentAssessment, but some students might have no assessments.
        # The column name from groupby().mean().reset_index() is 'score'.
        
        df['total_clicks'].fillna(0, inplace=True)
        df['active_days'].fillna(0, inplace=True)
        
        # Create risk indicators
        df['low_engagement'] = (df['total_clicks'] < df['total_clicks'].median()).astype(int)
        df['poor_performance'] = (df['score'] < df['score'].median()).astype(int)
        
        # Age risk (non-traditional students > 35)
        df['is_mature'] = (df['age_band'] == '55<=').astype(int)
        
        # Prior education risk
        df['low_education'] = (df['highest_education'].isin(['No Formal', 'Lower Than A Level'])).astype(int)
        
        return df
    
    def preprocess(self):
        """Full preprocessing pipeline"""
        df = self.load_and_merge_data()
        df = self.create_features(df)
        
        # Define target: Withdrawn or Fail = 1 (at risk)
        df['target'] = df['final_result'].isin(['Withdrawn', 'Fail']).astype(int)
        
        # Select features
        feature_cols = [
            'age_band', 'highest_education', 'score', 'total_clicks', 
            'active_days', 'low_engagement', 'poor_performance', 
            'is_mature', 'low_education'
        ]
        
        X = df[feature_cols]
        y = df['target']
        
        # Encode categorical variables
        categorical_cols = ['age_band', 'highest_education']
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale numerical features
        numerical_cols = ['score', 'total_clicks', 'active_days']
        X_train[numerical_cols] = self.scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = self.scaler.transform(X_test[numerical_cols])
        
        return X_train, X_test, y_train, y_test, self.scaler, self.label_encoders
