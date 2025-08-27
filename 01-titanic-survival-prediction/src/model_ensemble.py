"""
Model Ensemble Module for Titanic Survival Prediction
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import xgboost as xgb

class TitanicEnsembleModel:
    def __init__(self):
        # Initialize individual models
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
        
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42
        )
        
        self.lr_model = LogisticRegression(
            random_state=42,
            max_iter=1000
        )
        
        # Create ensemble
        self.ensemble = VotingClassifier(
            estimators=[
                ('rf', self.rf_model),
                ('xgb', self.xgb_model),
                ('lr', self.lr_model)
            ],
            voting='soft'
        )
    
    def fit(self, X, y):
        """Fit the ensemble model"""
        self.ensemble.fit(X, y)
        return self
    
    def predict(self, X):
        """Make predictions"""
        return self.ensemble.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.ensemble.predict_proba(X)
    
    def get_feature_importance(self, feature_names):
        """Get feature importance from individual models"""
        importance_dict = {}
        
        # Random Forest importance
        if hasattr(self.rf_model, 'feature_importances_'):
            importance_dict['RandomForest'] = dict(zip(feature_names, self.rf_model.feature_importances_))
        
        # XGBoost importance
        if hasattr(self.xgb_model, 'feature_importances_'):
            importance_dict['XGBoost'] = dict(zip(feature_names, self.xgb_model.feature_importances_))
        
        return importance_dict
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation"""
        scores = cross_val_score(self.ensemble, X, y, cv=cv, scoring='accuracy')
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }