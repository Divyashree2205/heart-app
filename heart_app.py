import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("heart.csv")

st.title("❤️ Heart Disease Prediction App")
st.write("This app predicts whether a person is at risk of heart disease.")

# Show dataset
if st.checkbox("Show Dataset"):
    st.dataframe(df)

# Features and Target
X = df.drop('Result', axis=1)
y = df['Result']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.write(f"✅ Model Accuracy: {acc*100:.2f}%")

# User inputs
st.subheader("Enter Patient Details")

user_input = []
for col in X.columns:
    val = st.number_input(f"{col}", value=float(df[col].mean()))
    user_input.append(val)

# Prediction
if st.button("Predict"):
    prediction = model.predict([user_input])[0]
    if prediction == 1:
        st.error("⚠️ The model predicts: High Risk of Heart Disease!")
    else:
        st.success("💚 The model predicts: No Heart Disease Risk.")

st.write("Made with ❤️ using Streamlit and Scikit-learn")
