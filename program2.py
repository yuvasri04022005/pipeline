from sklearn.preprocessing import StandardScaler
import pandas as pd

df = pd.DataFrame({'Salary': [20000, 25000, 30000, 40000, 50000]})

scaler = StandardScaler()
df['Standardized'] = scaler.fit_transform(df[['Salary']])

print(df)