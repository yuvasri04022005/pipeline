import pandas as pd
import numpy as np
df = pd.DataFrame({'Income': [2000, 5000, 15000, 60000, 120000]})
df['Log_Income'] = np.log(df['Income'])
print(df)