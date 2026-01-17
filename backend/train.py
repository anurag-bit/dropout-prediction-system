from src.data_processor import StudentDataProcessor
from src.model_trainer import DropoutPredictor
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# Ensure data directory exists
if not os.path.exists('data/'):
    print("Error: data/ directory not found. Please ensure OULAD csv files are in backend/data/")
    exit(1)

# Initialize
print("Starting preprocessing...")
processor = StudentDataProcessor('data/')
X_train, X_test, y_train, y_test, scaler, encoders = processor.preprocess()
print("Preprocessing complete.")

# Train models
print("Starting training...")
trainer = DropoutPredictor()
results = trainer.train_and_evaluate(X_train, X_test, y_train, y_test)

# Feature importance
feature_names = X_train.columns.tolist()
importance_df = trainer.get_feature_importance(feature_names)
print("\nTop 5 Important Features:")
print(importance_df.head())

# Save models
print("Saving models...")
os.makedirs('models', exist_ok=True)
trainer.save_models('models/')
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('models/label_encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)

# Evaluation plots
def create_evaluation_plots(results, importance_df):
    os.makedirs('../reports', exist_ok=True)
    
    # 1. ROC Curve comparison
    from sklearn.metrics import roc_curve
    plt.figure(figsize=(10, 6))
    for name, model in trainer.models.items():
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr, label=f'{name} (AUC = {results[name]["roc_auc"]:.3f})')
    plt.plot([0,1], [0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.savefig('../reports/roc_curve.png')
    
    # 2. Feature Importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df.head(5), x='importance', y='feature')
    plt.title('Top 5 Feature Importance (Random Forest)')
    plt.savefig('../reports/feature_importance.png')
    print("Plots saved to ../reports/")

create_evaluation_plots(results, importance_df)
print("Training workflow completed successfully.")
