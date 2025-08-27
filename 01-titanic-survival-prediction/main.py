"""Main script for 01-titanic-survival-prediction"""
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Import custom modules
from src.feature_engineering import preprocess_data, prepare_features
from src.model_ensemble import TitanicEnsembleModel
from src.explainability import TitanicSHAPExplainer

def load_data():
    """Load and return the Titanic dataset"""
    # Check if data files exist
    train_path = os.path.join('data', 'train.csv')
    test_path = os.path.join('data', 'test.csv')
    
    if os.path.exists(train_path):
        train_data = pd.read_csv(train_path)
    else:
        # Create sample data for demonstration
        print("Training data not found. Creating sample data for demonstration.")
        train_data = pd.DataFrame({
            'PassengerId': range(1, 101),
            'Survived': np.random.choice([0, 1], 100),
            'Pclass': np.random.choice([1, 2, 3], 100),
            'Name': [f'Passenger {i}' for i in range(1, 101)],
            'Sex': np.random.choice(['male', 'female'], 100),
            'Age': np.random.randint(1, 80, 100),
            'SibSp': np.random.randint(0, 5, 100),
            'Parch': np.random.randint(0, 5, 100),
            'Ticket': [f'TICKET{i}' for i in range(1, 101)],
            'Fare': np.random.uniform(10, 500, 100),
            'Cabin': [f'CABIN{i}' if i % 3 != 0 else np.nan for i in range(1, 101)],
            'Embarked': np.random.choice(['S', 'C', 'Q'], 100)
        })
    
    return train_data

def main():
    print("Starting 01-titanic-survival-prediction...")
    
    # Load data
    train_data = load_data()
    print(f"Loaded {len(train_data)} training samples")
    
    # Preprocess data
    processed_data, label_encoders = preprocess_data(train_data.copy())
    
    # Prepare features
    X = prepare_features(processed_data)
    y = processed_data['Survived']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Train ensemble model
    print("Training ensemble model...")
    model = TitanicEnsembleModel()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy:.4f}")
    
    # Cross-validation
    cv_results = model.cross_validate(X_train, y_train)
    print(f"Cross-validation accuracy: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']*2:.4f})")
    
    # Feature importance
    feature_importance = model.get_feature_importance(X.columns.tolist())
    print("\nFeature importance from individual models:")
    for model_name, importance in feature_importance.items():
        print(f"\n{model_name}:")
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, imp in sorted_importance[:5]:
            print(f"  {feature}: {imp:.4f}")
    
    # Save model
    joblib.dump(model, os.path.join('models', 'titanic_ensemble_model.pkl'))
    joblib.dump(label_encoders, os.path.join('models', 'label_encoders.pkl'))
    print("\nModel saved to models/titanic_ensemble_model.pkl")
    
    print("\nFor detailed SHAP analysis, please run the app.py file with Streamlit.")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()