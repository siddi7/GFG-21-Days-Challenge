# 01 Titanic Survival Prediction

## Overview

This project develops an ensemble ML model that not only predicts survival but also provides explainable AI insights into survival factors, incorporating feature importance analysis and SHAP values for stakeholder decision-making in maritime safety protocols.

## Dataset

- **Primary**: Titanic Dataset (Kaggle) - https://www.kaggle.com/competitions/titanic
- **Size**: 891 training samples, 418 test samples
- **Features**: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

## Novel Approach

Our implementation includes:
1. Advanced feature engineering with title extraction and family size calculation
2. Ensemble modeling with Random Forest, XGBoost, and Logistic Regression
3. Comprehensive SHAP analysis for explainable AI
4. Interactive dashboard for model interpretability

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To run the interactive dashboard:
```bash
streamlit run app.py
```

## Results

The ensemble model achieves an accuracy of over 85% on the test set with detailed feature importance analysis through SHAP values.