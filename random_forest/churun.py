"""
Customer Churn - Random Forest training script
Fixes vs original notebook:
  1. SMOTE applied AFTER train/test split (train data only) -> no leakage
  2. LabelEncoders saved per column (needed to encode raw input at inference time)
  3. Model + encoders + column order saved with joblib for deployment
"""

import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# ---- 1. Load data ----
# Put customer_churn.csv in the same folder as this script, or pass a full path.
DATA_PATH = "customer_churn.csv"
df = pd.read_csv(r"D:\handson\machine_leraning\random_forest\customer_churn (1) (1) (1).csv")

# ---- 2. Clean ----
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(['customerID'], axis=1, inplace=True)

# ---- 3. Encode categoricals, save each encoder ----
encoders = {}
categorical_cols = df.select_dtypes(include=["object", "string"]).columns
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

feature_columns = [c for c in df.columns if c != 'Churn']
x = df[feature_columns]
y = df['Churn']

# ---- 4. Split FIRST, then SMOTE only on training data ----
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
x_train_res, y_train_res = smote.fit_resample(x_train, y_train)

# ---- 5. Train ----
model = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42
)
model.fit(x_train_res, y_train_res)

# ---- 6. Evaluate on the untouched, real (non-synthetic) test set ----
y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# ---- 7. Save everything the app needs ----
joblib.dump(model, "churn_model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

print("\nSaved: churn_model.pkl, encoders.pkl, feature_columns.pkl")