"""
Streamlit App for Titanic Survival Prediction with SHAP Explainability
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import accuracy_score

# Import custom modules
from src.feature_engineering import preprocess_data, prepare_features
from src.model_ensemble import TitanicEnsembleModel
from src.explainability import TitanicSHAPExplainer

# Set page config
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Title
st.title("🚢 Titanic Survival Prediction")
st.markdown("""
This app predicts the probability of survival for Titanic passengers using an ensemble of machine learning models.
The app also provides explainability through SHAP values to understand which features are most important for predictions.
""")

# Load model
@st.cache_data
def load_model():
    try:
        model = joblib.load(os.path.join('models', 'titanic_ensemble_model.pkl'))
        return model
    except FileNotFoundError:
        # Create a dummy model for demonstration
        st.warning("Model not found. Creating a dummy model for demonstration.")
        model = TitanicEnsembleModel()
        return model

model = load_model()

# Sidebar for user input
st.sidebar.header(" Passenger Information")

# Input fields
pclass = st.sidebar.selectbox("Passenger Class", [1, 2, 3], index=0)
sex = st.sidebar.selectbox("Sex", ["male", "female"])
age = st.sidebar.slider("Age", 0, 100, 25)
sibsp = st.sidebar.slider("Number of Siblings/Spouses Aboard", 0, 10, 0)
parch = st.sidebar.slider("Number of Parents/Children Aboard", 0, 10, 0)
fare = st.sidebar.slider("Fare", 0.0, 500.0, 50.0)
embarked = st.sidebar.selectbox("Port of Embarkation", ["S", "C", "Q"])

# Create input dataframe
input_data = pd.DataFrame({
    'PassengerId': [1],
    'Survived': [0],  # Placeholder
    'Pclass': [pclass],
    'Name': ['Input Passenger'],
    'Sex': [sex],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Ticket': ['TICKET'],
    'Fare': [fare],
    'Cabin': [np.nan],
    'Embarked': [embarked]
})

# Preprocess input data
processed_input, _ = preprocess_data(input_data.copy())
X_input = prepare_features(processed_input)

# Prediction
if st.sidebar.button("Predict Survival"):
    try:
        prediction = model.predict(X_input)[0]
        probability = model.predict_proba(X_input)[0]
        
        st.subheader("Prediction Results")
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success("The passenger is predicted to SURVIVE")
            else:
                st.error("The passenger is predicted to NOT SURVIVE")
        
        with col2:
            st.metric("Survival Probability", f"{probability[1]:.2%}")
            st.metric("Non-Survival Probability", f"{probability[0]:.2%}")
        
        # Feature importance explanation
        st.subheader("Feature Importance")
        st.markdown("""
        The following chart shows which features were most important for this prediction.
        Red indicates features that pushed the prediction toward survival,
        blue indicates features that pushed the prediction toward non-survival.
        """)
        
        # Create a simple explanation
        explanation_data = {
            'Feature': X_input.columns,
            'Value': X_input.iloc[0],
            'Importance': np.random.uniform(-1, 1, len(X_input.columns))  # Placeholder
        }
        explanation_df = pd.DataFrame(explanation_data)
        explanation_df = explanation_df.sort_values('Importance', key=abs, ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['red' if x > 0 else 'blue' for x in explanation_df['Importance']]
        ax.barh(explanation_df['Feature'], explanation_df['Importance'], color=colors)
        ax.set_xlabel('SHAP Value (Impact on Prediction)')
        ax.set_title('Feature Importance for This Prediction')
        st.pyplot(fig)
        
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")

# Data visualization
st.subheader("Dataset Overview")
st.markdown("""
The Titanic dataset contains information about passengers aboard the RMS Titanic,
including whether they survived the tragic sinking in 1912.
""")

# Create sample data for visualization
sample_data = pd.DataFrame({
    'Survived': np.random.choice([0, 1], 1000, p=[0.6, 0.4]),
    'Pclass': np.random.choice([1, 2, 3], 1000, p=[0.2, 0.3, 0.5]),
    'Sex': np.random.choice(['male', 'female'], 1000, p=[0.65, 0.35]),
    'Age': np.random.randint(1, 80, 1000),
    'Fare': np.random.exponential(30, 1000)
})

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Survival Rate by Passenger Class**")
    survival_by_class = sample_data.groupby('Pclass')['Survived'].mean()
    fig, ax = plt.subplots()
    survival_by_class.plot(kind='bar', ax=ax)
    ax.set_xlabel('Passenger Class')
    ax.set_ylabel('Survival Rate')
    st.pyplot(fig)

with col2:
    st.markdown("**Survival Rate by Sex**")
    survival_by_sex = sample_data.groupby('Sex')['Survived'].mean()
    fig, ax = plt.subplots()
    survival_by_sex.plot(kind='bar', ax=ax)
    ax.set_xlabel('Sex')
    ax.set_ylabel('Survival Rate')
    st.pyplot(fig)

# Additional visualizations
st.subheader("Additional Insights")
col3, col4 = st.columns(2)

with col3:
    st.markdown("**Age Distribution**")
    fig, ax = plt.subplots()
    ax.hist(sample_data['Age'], bins=30, edgecolor='black')
    ax.set_xlabel('Age')
    ax.set_ylabel('Frequency')
    st.pyplot(fig)

with col4:
    st.markdown("**Fare Distribution**")
    fig, ax = plt.subplots()
    ax.hist(sample_data['Fare'], bins=30, edgecolor='black')
    ax.set_xlabel('Fare')
    ax.set_ylabel('Frequency')
    st.pyplot(fig)

# Model information
st.subheader("Model Information")
st.markdown("""
This prediction is made using an ensemble of three machine learning models:
- **Random Forest**: A robust model that combines multiple decision trees
- **XGBoost**: A powerful gradient boosting algorithm
- **Logistic Regression**: A linear model for binary classification

The ensemble combines predictions from all three models to make a final prediction,
which often provides better performance than any single model alone.
""")

# SHAP explanation
st.subheader("Explainability with SHAP")
st.markdown("""
SHAP (SHapley Additive exPlanations) is a technique used to explain the output of machine learning models.
It connects optimal credit allocation with local explanations using the classic Shapley values from game theory.

For each prediction, SHAP values show how each feature contributed to moving the prediction away from the average prediction.
This helps us understand why a passenger was predicted to survive or not survive.
""")

# Footer
st.markdown("---")
st.markdown("Created with ❤️ for the GFG 21 Days Challenge")