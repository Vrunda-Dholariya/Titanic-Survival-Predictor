# 🚢 Titanic Survival Predictor

A live Machine Learning web app that predicts whether a Titanic passenger
would have survived, based on their details.

**🔗 Live Demo:** _(add your Streamlit link here after deploying)_

## What it does
- Trains a Random Forest model on the classic Titanic dataset.
- Provides a simple web form to enter passenger details.
- Predicts survival in real time and shows the probability.

## Tech used
- **Python**
- **Pandas** — data loading and cleaning
- **Scikit-learn** — Random Forest model
- **Streamlit** — web interface and deployment

## How it works
1. Loads the Titanic dataset and cleans it (fills missing values, encodes text).
2. Trains a `RandomForestClassifier` on 6 features:
   Passenger Class, Sex, Age, Siblings/Spouses, Parents/Children, Fare.
3. Takes user input from the form and returns a live prediction.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

---
Built by Vrunda Dholariya as part of my AI/ML learning journey.
