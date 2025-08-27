"""
Feature Engineering Module for Titanic Survival Prediction
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def extract_title(name):
    """Extract title from passenger name"""
    title = name.str.extract(' ([A-Za-z]+)\.', expand=False)
    title = title.replace(['Lady', 'Countess','Capt', 'Col',
                           'Don', 'Dr', 'Major', 'Rev', 'Sir',
                           'Jonkheer', 'Dona'], 'Rare')
    title = title.replace('Mlle', 'Miss')
    title = title.replace('Ms', 'Miss')
    title = title.replace('Mme', 'Mrs')
    return title

def create_family_size(df):
    """Create family size feature"""
    return df['SibSp'] + df['Parch'] + 1

def preprocess_data(df):
    """Preprocess the Titanic dataset"""
    # Handle missing values
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    
    # Feature engineering
    df['Title'] = extract_title(df['Name'])
    df['FamilySize'] = create_family_size(df)
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Age grouping
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                           labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    
    # Fare binning
    df['FareBand'] = pd.qcut(df['Fare'], 4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
    
    # Encode categorical variables
    label_encoders = {}
    categorical_features = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'FareBand']
    
    for feature in categorical_features:
        le = LabelEncoder()
        df[feature] = le.fit_transform(df[feature])
        label_encoders[feature] = le
    
    return df, label_encoders

def prepare_features(df):
    """Prepare features for modeling"""
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 
                'Fare', 'Embarked', 'Title', 'FamilySize', 
                'IsAlone', 'AgeGroup', 'FareBand']
    return df[features]