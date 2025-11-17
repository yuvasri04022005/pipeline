from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import pandas as pd

df = pd.DataFrame({
    'Age': [21, 30, 40, 50],
    'Salary': [20000, 30000, 50000, 80000],
    'Country': ['India', 'USA', 'UK', 'India'],
    'Purchased': [0, 1, 1, 1]
})

X = df[['Age', 'Salary', 'Country']]
y = df['Purchased']

column_transform = ColumnTransformer([
    ('scale_num', StandardScaler(), ['Age', 'Salary']),
    ('encode_cat', OneHotEncoder(), ['Country'])
])

pipe = Pipeline([
    ('preprocess', column_transform),
    ('model', LogisticRegression())
])

pipe.fit(X, y)

# prediction
new_data = pd.DataFrame([[35, 45000, 'USA']], 
                        columns=['Age', 'Salary', 'Country'])

print(pipe.predict(new_data))