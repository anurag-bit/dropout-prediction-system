import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pandas as pd

class DropoutPredictor:
    def __init__(self):
        self.log_reg = LogisticRegression(random_state=42, max_iter=500)
        self.rf = RandomForestClassifier(n_estimators=100, random_state=42)
        self.models = {
            'Logistic Regression': self.log_reg,
            'Random Forest': self.rf
        }
        self.results = {}
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Train both models and return comparison metrics"""
        for name, model in self.models.items():
            print(f"\n{'='*20} Training {name} {'='*20}")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            # Evaluate
            self.results[name] = {
                'accuracy': model.score(X_test, y_test),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
            print(f"Accuracy: {self.results[name]['accuracy']:.3f}")
            print(f"ROC-AUC: {self.results[name]['roc_auc']:.3f}")
            print(f"Confusion Matrix:\n{self.results[name]['confusion_matrix']}")
        
        return self.results
    
    def save_models(self, path='models/'):
        """Save trained models"""
        with open(f'{path}logistic_regression.pkl', 'wb') as f:
            pickle.dump(self.log_reg, f)
        with open(f'{path}random_forest.pkl', 'wb') as f:
            pickle.dump(self.rf, f)
        print("\nModels saved successfully!")
    
    def get_feature_importance(self, feature_names):
        """Get feature importance from Random Forest"""
        importances = self.rf.feature_importances_
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        return importance_df
