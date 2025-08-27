# Titanic Dataset Information

## Dataset Description
The Titanic dataset contains information about passengers aboard the RMS Titanic, which sank on April 15, 1912. The dataset is commonly used for binary classification to predict passenger survival.

## Files
- `train.csv`: Training dataset with survival labels (891 passengers)
- `test.csv`: Test dataset without survival labels (418 passengers)

## Features
1. **PassengerId**: Unique identifier for each passenger
2. **Survived**: Survival label (0 = No, 1 = Yes) - Target variable
3. **Pclass**: Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd)
4. **Name**: Passenger name
5. **Sex**: Gender (male/female)
6. **Age**: Age in years
7. **SibSp**: Number of siblings/spouses aboard
8. **Parch**: Number of parents/children aboard
9. **Ticket**: Ticket number
10. **Fare**: Passenger fare
11. **Cabin**: Cabin number
12. **Embarked**: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

## Data Quality Issues
- Missing values in Age (~20%), Cabin (~77%), and Embarked (<1%)
- Fare has some missing values in test set
- Name and Ticket contain structured information that can be extracted

## Target Distribution
- Training set survival rate: ~38.4%
- Class distribution: 1st (24%), 2nd (21%), 3rd (55%)
- Gender distribution: Male (65%), Female (35%)

## Source
Original dataset from Kaggle Titanic competition: https://www.kaggle.com/competitions/titanic
