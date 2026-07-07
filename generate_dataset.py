import os
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)
rows = 120

customer_ids = [f'C{idx:03d}' for idx in range(1, rows + 1)]
gender = rng.choice(['Male', 'Female'], size=rows, p=[0.48, 0.52])
age = rng.integers(18, 70, size=rows)
income = rng.integers(15, 150, size=rows)
spending = rng.integers(1, 100, size=rows)

# Introduce a few clusters to make segmentation meaningful
income = np.where(age < 30, income + 10, income)
income = np.where((age >= 30) & (age < 45), income + 20, income)
spending = np.where((income > 80) & (spending > 60), spending + 10, spending)
spending = np.where((income < 40) & (spending < 40), spending + 12, spending)

frame = pd.DataFrame({
    'CustomerID': customer_ids,
    'Gender': gender,
    'Age': age,
    'Annual Income (k$)': income,
    'Spending Score (1-100)': spending,
})

out_path = os.path.join(os.path.dirname(__file__), 'Mall_Customers.csv')
frame.to_csv(out_path, index=False)
print(f'Saved dataset to {out_path}')
