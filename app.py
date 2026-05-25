import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Linear Regression App", layout="wide")
st.title("Linear Regression using Uploaded Dataset")
st.write("Upload a CSV dataset and train a Linear Regression model automatically.")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

# ---------------- MAIN PROCESS ----------------
if uploaded_file is not None:
    # Load Dataset
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Dataset Info
    st.subheader("Dataset Shape")
    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    # Missing Values
    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    # Remove Missing Values
    df = df.dropna()

    # Select Numeric Columns
    numeric_df = df.select_dtypes(include=np.number)

    st.subheader("Numeric Columns")
    st.write(numeric_df.columns.tolist())

    # ---------------- TARGET COLUMN ----------------
    st.subheader("Select Target Column")
    target_column = st.selectbox("Choose the target column", numeric_df.columns)

    # ---------------- FEATURES & TARGET ----------------
    X = numeric_df.drop(target_column, axis=1)
    y = numeric_df[target_column]
    st.subheader("Feature Columns")
    st.write(X.columns.tolist())

    # ---------------- TRAIN TEST SPLIT ----------------
    test_size = st.slider(
        "Select Test Size", min_value=0.1, max_value=0.5, value=0.3, step=0.05
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # ---------------- MODEL TRAINING ----------------
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # ---------------- EVALUATION ----------------
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    st.subheader("Model Performance")
    st.write(f"Mean Squared Error (MSE): {mse:.4f}")
    st.write(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    st.write(f"R² Score: {r2:.4f}")

    # ---------------- COEFFICIENTS ----------------
    st.subheader("Model Coefficients")
    coefficients = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
    st.dataframe(coefficients)

    # ---------------- CORRELATION HEATMAP ----------------
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # ---------------- ACTUAL VS PREDICTED ----------------
    st.subheader("Actual vs Predicted")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.scatter(y_test, y_pred)
    ax2.set_xlabel("Actual Values")
    ax2.set_ylabel("Predicted Values")
    ax2.set_title("Actual vs Predicted")
    st.pyplot(fig2)

    # ---------------- USER INPUT PREDICTION ----------------
    st.subheader("Make Custom Prediction")
    user_input = {}
    for column in X.columns:
        user_input[column] = st.number_input(
            f"Enter value for {column}", value=float(X[column].mean())
        )
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)
    st.success(f"Predicted Value: {prediction[0]:.4f}")

else:
    st.info("Please upload a CSV dataset to continue.")
