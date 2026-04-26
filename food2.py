#%%
import pandas as pd
import numpy as np

#%%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from sklearn.ensemble import RandomForestClassifier

#%%
file = r'C:\Users\sande\OneDrive\Documents\dataset (1).xlsx'

restaurants = pd.read_excel(file, sheet_name="Restaurants")
customers = pd.read_excel(file, sheet_name="Customers")
orders = pd.read_excel(file, sheet_name="Orders")

#%%
# MERGE
df = orders.merge(restaurants, on="RestaurantID", how="left")
df = df.merge(customers, on="CustomerID", how="left")

#%%
# 🎯 CREATE TARGET (NEW vs REPEAT)

order_counts = df.groupby('CustomerID')['OrderID'].transform('count')

df['CustomerType'] = np.where(order_counts == 1, "New", "Repeat")

#%%
# CLEANING
df['rate'] = df['rate'].astype(str).str.split('/').str[0]
df['rate'] = pd.to_numeric(df['rate'], errors='coerce')

df['approx_cost(for two people)'] = (
    df['approx_cost(for two people)']
    .astype(str)
    .str.replace(',', '')
)
df['approx_cost(for two people)'] = pd.to_numeric(
    df['approx_cost(for two people)'], errors='coerce'
)

#%%
# DATE FEATURES
df['OrderDate'] = pd.to_datetime(df['OrderDate'], errors='coerce')
df['order_month'] = df['OrderDate'].dt.month
df['order_weekday'] = df['OrderDate'].dt.weekday

#%%
# DROP USELESS
df = df.drop([
    'OrderID','RestaurantID',
    'OrderDate','SignupDate',
    'address','name','dish_liked',
    'cuisines','rest_type'
], axis=1, errors='ignore')

#%%
# FEATURE ENGINEERING
df['is_weekend'] = df['order_weekday'].isin([5,6]).astype(int)
df['cost_per_person'] = df['approx_cost(for two people)'] / 2
df['high_rating'] = (df['rate'] > 4).astype(int)

#%%
# TARGET + FEATURES
y = df['CustomerType']
X = df.drop('CustomerType', axis=1)

#%%
# KEEP NUMERIC ONLY
X = X.select_dtypes(include=['int64','float64'])

#%%
# HANDLE MISSING
X = X.fillna(X.mean())

#%%
# ENCODE TARGET
le = LabelEncoder()
y = le.fit_transform(y)

#%%
# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

#%%
# MODEL
model = RandomForestClassifier(
    n_estimators=120,
    max_depth=10,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

#%%
# PREDICT
y_pred = model.predict(X_test)

#%%
# RESULT
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

#%%
# SAVE
import pickle

pickle.dump(model, open("customer_model.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("customer_columns.pkl", "wb"))
pickle.dump(le, open("customer_encoder.pkl", "wb"))

print("✅ Customer Model Saved")