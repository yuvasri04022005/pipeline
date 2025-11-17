from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pandas as pd
# Sample dataset
df = pd.DataFrame({
    'Age': [21, 25, 30, 35, 40],
    'Salary': [20000, 30000, 40000, 50000, 60000],
    'Purchased': [0, 1, 0, 1, 1]
})
X = df[['Age', 'Salary']]
y = df['Purchased']

# Pipeline creation
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])
# Train model
pipe.fit(X, y)
# Predict
prediction = pipe.predict([[27, 45000]])
print("Prediction:", prediction)
