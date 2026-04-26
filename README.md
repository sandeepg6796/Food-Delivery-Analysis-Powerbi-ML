# 🧑‍💼 Customer Type Prediction (ML + Streamlit)

## 📊 Overview
This project predicts whether a customer is **New** or **Repeat** using a machine learning model trained on food delivery data.  
An interactive web application is built using Streamlit to allow real-time predictions based on user inputs.

---

## 🎯 Objective
To classify customers as **New** or **Repeat** by analyzing their order behavior, spending patterns, and engagement metrics, enabling better customer retention strategies and targeted marketing.

---

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Pickle

---

## ⚙️ Workflow

### 1️⃣ Data Processing
- Merged datasets: Orders, Customers, Restaurants  
- Cleaned rating and cost columns  
- Converted date fields into features (month, weekday)

### 2️⃣ Feature Engineering
- Created target variable: `CustomerType` (New vs Repeat)
- Engineered features:
  - `is_weekend`
  - `cost_per_person`
  - `high_rating`

### 3️⃣ Model Building
- Algorithm: **Random Forest Classifier**
- Train-test split with stratification
- Handled missing values using mean imputation
- Used class balancing for better performance

### 4️⃣ Model Performance
- Accuracy: **~99%**
- Strong performance in predicting repeat customers

---

## 🚀 Streamlit Application

The app allows users to input:
- Votes
- Cost for two
- Rating
- Quantity
- Month
- Weekday

👉 Based on inputs, the model predicts:
- **New Customer 🆕**
- **Repeat Customer 🔁**
- Confidence score

---

## 📷 App Preview

<img width="1919" height="1014" alt="Screenshot 2026-04-26 102403" src="https://github.com/user-attachments/assets/63595cf7-98ee-4642-ad3a-ea32dc718fe8" />


---

