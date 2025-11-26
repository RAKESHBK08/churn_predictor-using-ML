import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- SECTION A: Data Acquisition and Initial Setup ---
print("="*50)
print("SECTION A: Data Acquisition and Setup")
print("="*50)

# Load the dataset
# IMPORTANT: Ensure 'Churn_Modelling.csv' is in the same folder, 
# or change the path below.
try:
    df = pd.read_csv('Churn_Modelling.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("ERROR: File 'Churn_Modelling.csv' not found.")
    print("Please download a Bank Churn dataset (e.g., from Kaggle) and save it with this name.")
    exit()

# Initial Data Inspection
print(f"\nInitial Data Shape: {df.shape}")
print("\nData Types:")
print(df.dtypes)

# Drop irrelevant columns
# 'RowNumber', 'CustomerId', and 'Surname' are identifiers
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

# Separate features (X) and target (y)
X = df.drop('Exited', axis=1)
y = df['Exited']

# --- SECTION B: Data Preprocessing and Splitting ---
print("\n" + "="*50)
print("SECTION B: Data Preprocessing and Splitting")
print("="*50)

# Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# Identify feature types for the pipeline
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

# Define the ColumnTransformer for preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        # One-Hot Encode categorical features
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'
)
print("\nPreprocessing pipeline (Scaling + Encoding) defined.")


# --- SECTION C: Model Training and Evaluation (Logistic Regression) ---
print("\n" + "="*50)
print("SECTION C: Model 1 - Logistic Regression")
print("="*50)

# 1. Define the Logistic Regression Pipeline
logreg_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, solver='liblinear'))
])

# 2. Train the Model
print("Training Logistic Regression model...")
logreg_pipeline.fit(X_train, y_train)
print("Training complete.")

# 3. Predict and Evaluate
y_pred_logreg = logreg_pipeline.predict(X_test)
accuracy_logreg = accuracy_score(y_test, y_pred_logreg)

print(f"\nAccuracy (Logistic Regression): {accuracy_logreg:.4f}")
print("\nConfusion Matrix (Logistic Regression):")
print(confusion_matrix(y_test, y_pred_logreg))
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, y_pred_logreg))


# --- SECTION D: Model Training and Evaluation (Random Forest) ---
print("\n" + "="*50)
print("SECTION D: Model 2 - Random Forest Classifier")
print("="*50)

# 1. Define the Random Forest Pipeline
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])

# 2. Train the Model
print("Training Random Forest Classifier model...")
rf_pipeline.fit(X_train, y_train)
print("Training complete.")

# 3. Predict and Evaluate
y_pred_rf = rf_pipeline.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"\nAccuracy (Random Forest): {accuracy_rf:.4f}")
print("\nConfusion Matrix (Random Forest):")
print(confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf))

# --- FINAL COMPARISON ---
print("\n" + "="*50)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("="*50)
print(f"Logistic Regression Test Accuracy: {accuracy_logreg:.4f}")
print(f"Random Forest Test Accuracy:     {accuracy_rf:.4f}")

if accuracy_rf > accuracy_logreg:
    print("\nCONCLUSION: Random Forest performed better on the test set.")
else:
    print("\nCONCLUSION: Logistic Regression performed better on the test set.")