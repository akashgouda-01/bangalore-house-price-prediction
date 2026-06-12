# Bangalore House Price Prediction

An end-to-end Machine Learning project that predicts residential house prices in Bangalore using property features such as location, area type, square footage, BHK count, bathrooms, and balconies.

## Overview

The objective of this project is to build a complete house price prediction pipeline, starting from raw data cleaning and feature engineering to model training, evaluation, and deployment-ready prediction.

The project follows a structured machine learning workflow:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Outlier Detection & Removal
- Model Training
- Model Evaluation
- Hyperparameter Tuning
- Model Persistence
- Prediction Pipeline

---

## Dataset

**Dataset:** Bengaluru House Data

Features include:

- Area Type
- Location
- Total Square Feet
- Number of Bathrooms
- Number of Balconies
- BHK Count
- Availability Status
- Price (Target Variable)

Target:

```text
Price (in Lakhs INR)
```

---

## Data Preprocessing

### Missing Value Handling

- Removed rows with critical missing values
- Filled missing balcony values using median imputation
- Dropped high-missing-value and low-utility columns where appropriate

### Feature Engineering

- Converted `total_sqft` ranges (e.g., `1200-1500`) into average values
- Extracted numerical BHK values from the `size` column
- Created `sqft_per_bhk` for outlier analysis
- Converted availability information into a binary feature:
  - Ready to Move = 1
  - Not Ready = 0

### Location Processing

- Standardized location names
- Grouped rare locations into an `other` category to reduce dimensionality

### Outlier Removal

Removed:

- Houses with extremely low square footage per BHK
- Houses with unrealistic bathroom counts
- Location-wise price-per-square-foot outliers

---

## Models Trained

### 1. Linear Regression

Baseline model used for price prediction.

### 2. Decision Tree Regressor

Captured non-linear relationships but showed significant overfitting.

### 3. Random Forest Regressor

Reduced overfitting compared to Decision Trees and improved generalization.

### 4. Hyperparameter Tuned Random Forest

Optimized using GridSearchCV.

---

## Model Performance

| Model | Test R² | RMSE (Lakhs) | MAE (Lakhs) |
|---------|---------|---------|---------|
| Linear Regression | 0.8004 | 32.83 | 19.14 |
| Decision Tree | 0.6878 | 41.05 | 19.91 |
| Random Forest | 0.7963 | 33.16 | 16.58 |

### Final Model Selected

**Linear Regression**

Reason:

- Best Cross-Validation RMSE
- Best Test RMSE
- Simpler and more interpretable than Random Forest

---

## Project Structure

```text
housing_project/
│
├── data/
│   └── Bengaluru_House_Data.csv
│
├── models/
│   └── bangalore_house_price_model.pkl
│
├── notebooks/
│   └── housing.ipynb
│
├── src/
│   └── predict.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Running Predictions

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Prediction Script

```bash
python src/predict.py
```

Example Output:

```text
Predicted Price: ₹59.79 lakhs
```

---

## Sample Prediction

Input:

```text
Area Type      : Super Built-up Area
Location       : Whitefield
Total Sqft     : 1200
Bathrooms      : 2
Balconies      : 1
BHK            : 2
Ready to Move  : Yes
```

Output:

```text
Predicted Price: ₹59.79 lakhs
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Joblib

---

## Key Learnings

Through this project, I learned:

- Data cleaning and preprocessing
- Feature engineering
- Outlier detection and removal
- Handling categorical variables
- Building ML pipelines
- Cross-validation
- Hyperparameter tuning
- Model comparison and selection
- Saving and loading trained models

---