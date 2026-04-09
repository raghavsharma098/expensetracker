import pandas as pd
import numpy as np

df = pd.read_csv('final_expense_dataset.csv')
print("Class Distribution:")
print(df['Category'].value_counts())
print("\nPercentage:")
print(df['Category'].value_counts(normalize=True) * 100)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nType Distribution:")
print(df['Type'].value_counts())
