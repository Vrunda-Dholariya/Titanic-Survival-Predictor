"""
Titanic Survival Predictor - a live ML web app built with Streamlit.

What this app does:
1. Loads the Titanic dataset (the same data from your Kaggle competition).
2. Trains a simple Machine Learning model to learn who survived.
3. Shows a web form where anyone can enter passenger details.
4. Predicts whether that passenger would have survived - live, in the browser.

Run it locally with:   streamlit run app.py
"""

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 1. LOAD THE DATA
# ----------------------------------------------------------------------
# We use Streamlit's cache so the data loads only once (makes the app fast).
@st.cache_data
def load_data():
    # First try to read train.csv from this folder (your Kaggle file).
    # If it's not there, download the same dataset from the internet.
    try:
        df = pd.read_csv("train.csv")
    except FileNotFoundError:
        url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
        df = pd.read_csv(url)
    return df


# ----------------------------------------------------------------------
# 2. TRAIN THE MODEL
# ----------------------------------------------------------------------
# Cache the trained model so it trains only once, not on every click.
@st.cache_resource
def train_model():
    df = load_data()

    # These are the columns (features) we use to make a prediction.
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]

    # Keep only the columns we need, plus the answer (Survived).
    df = df[features + ["Survived"]].copy()

    # Fill in missing ages and fares with the average value.
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # The model only understands numbers, so turn "male"/"female" into 0/1.
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

    # X = the inputs, y = the answer we want to predict.
    X = df[features]
    y = df["Survived"]

    # Split the data: train on 80%, test the model on the unseen 20%.
    # This gives us an HONEST accuracy score, not an inflated one.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create and train the model on the training portion only.
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Measure accuracy on the 20% the model has NEVER seen.
    accuracy = model.score(X_test, y_test)
    return model, accuracy


model, accuracy = train_model()

# ----------------------------------------------------------------------
# 3. BUILD THE WEB PAGE
# ----------------------------------------------------------------------
st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter a passenger's details below and the Machine Learning model "
    "will predict whether they would have survived the Titanic disaster."
)
st.caption(f"Model type: Random Forest  |  Test accuracy: {accuracy:.0%}")

st.divider()

# Input widgets - these create the form the user fills in.
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        options=[1, 2, 3],
        help="1 = Upper class, 2 = Middle, 3 = Lower class",
    )
    sex = st.radio("Sex", options=["female", "male"])
    age = st.slider("Age", min_value=1, max_value=80, value=25)

with col2:
    sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents / Children aboard", min_value=0, max_value=10, value=0)
    fare = st.slider("Ticket Fare (£)", min_value=0, max_value=520, value=32)

# ----------------------------------------------------------------------
# 4. MAKE THE PREDICTION
# ----------------------------------------------------------------------
if st.button("Predict Survival", type="primary"):
    # Build one row of input in the same format the model was trained on.
    sex_number = 1 if sex == "female" else 0
    input_row = pd.DataFrame(
        [[pclass, sex_number, age, sibsp, parch, fare]],
        columns=["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"],
    )

    prediction = model.predict(input_row)[0]
    probability = model.predict_proba(input_row)[0][1]  # chance of surviving

    st.divider()
    if prediction == 1:
        st.success(f"✅ Survived  —  {probability:.0%} chance of survival")
    else:
        st.error(f"❌ Did not survive  —  {probability:.0%} chance of survival")
