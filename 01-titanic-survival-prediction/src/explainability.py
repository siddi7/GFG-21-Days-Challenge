"""
Explainability Module for Titanic Survival Prediction using SHAP
"""
import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class TitanicSHAPExplainer:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
    
    def fit(self, X):
        """Fit the SHAP explainer"""
        # Using TreeExplainer for tree-based models
        self.explainer = shap.TreeExplainer(self.model)
        self.shap_values = self.explainer.shap_values(X)
        return self
    
    def plot_feature_importance(self, X, max_display=10):
        """Plot SHAP feature importance"""
        shap.summary_plot(
            self.shap_values, 
            X, 
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_waterfall(self, X, instance_index=0):
        """Plot SHAP waterfall plot for a specific instance"""
        shap.waterfall_plot(
            shap.Explanation(
                values=self.shap_values[instance_index],
                base_values=self.explainer.expected_value,
                data=X.iloc[instance_index],
                feature_names=self.feature_names
            ),
            show=False
        )
        plt.tight_layout()
        plt.savefig(f'shap_waterfall_{instance_index}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def get_top_features(self, X, num_features=5):
        """Get top features based on SHAP values"""
        # Calculate mean absolute SHAP values
        mean_abs_shap = np.mean(np.abs(self.shap_values), axis=0)
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=False)
        
        return feature_importance.head(num_features)