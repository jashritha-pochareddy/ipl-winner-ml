# 🏏 IPL Win Probability Predictor

A machine learning model that predicts the **live win probability** of an IPL team 
during a match based on current match conditions.

## 🔍 About the Project
This project calculates the probability of a team winning an ongoing IPL match 
in real time. Unlike a simple winner predictor, it gives a dynamic probability 
score that updates based on match situation — overs played, runs scored, 
wickets lost, and more.

## 🛠️ Tech Stack
- **Python**
- **Pandas** — data manipulation and preprocessing
- **Scikit-learn** — Random Forest model (95% accuracy)
- **Streamlit** — interactive web app interface
- **Jupyter Notebook** — model development and analysis

## 📊 Dataset
- `matches.csv` — historical IPL match data
- `deliveries.csv` — ball-by-ball delivery data

## ⚙️ How It Works
1. Preprocesses historical IPL match and delivery data
2. Engineers features like current score, wickets, overs remaining, 
   required run rate, etc.
3. Trains a Random Forest classifier on past match outcomes
4. Predicts win probability dynamically based on live match input

## 🚀 How to Run
1. Clone the repo
2. Install dependencies:
   pip install pandas scikit-learn streamlit
3. Run the Streamlit app:
   streamlit run streamlit_app.py

## 📈 Model Performance
- Algorithm: Random Forest Classifier
- Accuracy: **95%**

## 📌 Note
Large model files (pipe2.joblib, pipe2.pkl, rf_model.pkl) are not included 
due to GitHub size limits. Run the notebook to retrain the model locally.
