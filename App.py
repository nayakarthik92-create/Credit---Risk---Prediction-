import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Sample data
data = {
    'Income': [50000, 60000, 25000, 40000],
    'Loan': [20000, 25000, 10000, 15000],
    'Default': [0, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Income', 'Loan']]
y = df['Default']

model = LogisticRegression()
model.fit(X, y)

st.title("Credit Risk Prediction App")

income = st.number_input("Enter Income")
loan = st.number_input("Enter Loan Amount")

if st.button("Predict"):
    result = model.predict([[income, loan]])
    if result[0] == 1:
        st.error("High Risk (May Default)")
    else:
        st.success("Low Risk (Safe)")
