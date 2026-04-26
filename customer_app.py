#%%
import streamlit as st
import pandas as pd
import pickle
#%%
# LOAD FILES
model = pickle.load(open("customer_model.pkl", "rb"))
cols = pickle.load(open("customer_columns.pkl", "rb"))
le = pickle.load(open("customer_encoder.pkl", "rb"))

st.set_page_config(page_title="Customer Type Prediction", layout="centered")

st.title("🧑‍💼 Customer Type Prediction")
st.write("Predict whether a customer is **New** or **Repeat**")
#%%
# ---------------- INPUT ----------------
st.subheader("📥 Enter Customer Details")

votes = st.number_input("Votes", 100)
cost = st.number_input("Cost for two", 500)
rating = st.slider("Rating", 1.0, 5.0, 4.0)
quantity = st.number_input("Quantity", 2)
month = st.slider("Month", 1, 12, 6)
weekday = st.slider("Weekday (0=Mon)", 0, 6, 2)
#%%
# ---------------- FEATURE ENGINEERING ----------------
input_dict = {
    'votes': votes,
    'approx_cost(for two people)': cost,
    'rate': rating,
    'Quantity': quantity,
    'order_month': month,
    'order_weekday': weekday,
    'is_weekend': 1 if weekday in [5,6] else 0,
    'cost_per_person': cost / 2,
    'high_rating': 1 if rating > 4 else 0
}
#%%
input_df = pd.DataFrame([input_dict])

# MATCH COLUMNS
for col in cols:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[cols]
#%%
# ---------------- PREDICT ----------------
if st.button("Predict Customer Type"):

    pred = model.predict(input_df)[0]
    label = le.inverse_transform([pred])[0]

    st.subheader("🎯 Prediction Result")

    if label == "New":
        st.warning("🆕 New Customer")
    else:
        st.success("🔁 Repeat Customer")

    # OPTIONAL CONFIDENCE
    prob = model.predict_proba(input_df).max()
    st.write(f"Confidence: {prob:.2f}")