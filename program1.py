from sklearn.preprocessing import MinMaxScaler
import pandas as pd
df = pd.DataFrame({'Age': [10, 20, 30, 40, 50]})
scaler = MinMaxScaler()
df['Normalized'] = scaler.fit_transform(df[['Age']])
print(df)