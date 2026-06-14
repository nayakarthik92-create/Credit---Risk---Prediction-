import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Sample dataset
data = {
    'Income': [50000, 60000, 25000, 40000],
    'Loan': [20000, 25000, 10000, 15000],
    'Default': [0, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Income', 'Loan']]
y = df['Default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

print("Model trained successfully")
