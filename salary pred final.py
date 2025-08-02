import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_and_prepare_data(filepath):
    df = pd.read_csv(filepath)
    return df.dropna()

def encode_categorical_columns(df, columns):
    encoders = {}
    for col in columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders

def split_and_scale(df, target):
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_and_visualize(model, X_test, y_test, predictions, features):
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"R² Score: {r2:.4f}")
    print(f"Root Mean Squared Error: {rmse:.2f}")

    # 1. Actual vs Predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, color="cornflowerblue", edgecolor="black")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Salary")
    plt.ylabel("Predicted Salary")
    plt.title("Actual vs Predicted Salaries")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 2. Prediction Errors
    errors = y_test - predictions
    plt.figure(figsize=(7, 4))
    plt.hist(errors, bins=20, color='salmon', edgecolor='black')
    plt.title("Prediction Errors")
    plt.xlabel("Error")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    # 3. Feature Importance
    importances = model.feature_importances_
    plt.figure(figsize=(7, 5))
    plt.barh(features, importances, color="mediumseagreen", edgecolor="black")
    plt.xlabel("Importance")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.show()

def save_outputs(model, predictions, y_test):
    joblib.dump(model, "trained_salary_model.pkl")
    pd.DataFrame({
        "Actual Salary": y_test,
        "Predicted Salary": predictions
    }).to_csv("salary_predictions_output.csv", index=False)
    print("✔ Model saved as 'trained_salary_model.pkl'")
    print("✔ Predictions saved to 'salary_predictions_output.csv'")

if __name__ == "__main__":
    filepath = Path("C:/Users/Dell/Desktop/salary prediction/Salary_Data.csv")
    df = load_and_prepare_data(filepath)
    df, _ = encode_categorical_columns(df, ["Gender", "Education Level", "Job Title"])
    X_train, X_test, y_train, y_test, feature_labels = split_and_scale(df, "Salary")
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    evaluate_and_visualize(model, X_test, y_test, predictions, feature_labels)
    save_outputs(model, predictions, y_test)
