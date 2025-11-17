from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
# Example data
df = pd.DataFrame({
    'Age': [20,25,28,32,40,50],
    'Salary': [20000,35000,40000,45000,60000,80000],
    'Purchased': [0,1,0,1,1,1]
})
X = df[['Age', 'Salary']]
y = df['Purchased']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
pipeline = Pipeline([
    ('scale', MinMaxScaler()),
    ('model', RandomForestClassifier())
])
pipeline.fit(X_train, y_train)
print("Accuracy:", pipeline.score(X_test, y_test))
