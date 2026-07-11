import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

st.title("🚢 Titanic Survival Predictor")
st.write("Fill in passenger details to predict survival.")

# Load and prepare data
df = pd.read_csv("titanic.csv")

# Keep only useful columns
df = df[["Survived", "Pclass", "Sex", "Age", "Fare", "SibSp", "Parch"]]

# Clean missing values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Convert Sex to number — ML models only understand numbers
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# Split into X and y
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Show accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))
st.success(f"Model Accuracy: {accuracy * 100:.2f}%")
st.subheader("🔍 Predict Your Survival")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 1, 80, 25)

with col2:
    fare = st.slider("Fare Paid (£)", 0, 500, 50)
    sibsp = st.number_input("Siblings/Spouses on board", 0, 8, 0)
    parch = st.number_input("Parents/Children on board", 0, 6, 0)

if st.button("Predict Survival"):
    sex_num = 0 if sex == "male" else 1
    
    input_data = pd.DataFrame([[pclass, sex_num, age, fare, sibsp, parch]],
                               columns=["Pclass", "Sex", "Age", "Fare", "SibSp", "Parch"])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success(f"✅ This passenger would have SURVIVED with {probability[1]*100:.1f}% confidence.")
    else:
        st.error(f"❌ This passenger would NOT have survived. {probability[0]*100:.1f}% confidence.")
    # Feature importance
    st.subheader("📊 What factors mattered most?")
    
    feature_names = ["Pclass", "Sex", "Age", "Fare", "SibSp", "Parch"]
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False)
    
    st.bar_chart(importances)    