import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('final_expense_dataset.csv')

# 1. Check for mismatched categories for the same description
mismatch_counts = df.groupby('Description')['Category'].nunique()
mismatch_descs = mismatch_counts[mismatch_counts > 1].index.tolist()

print(f"Total mismatching descriptions: {len(mismatch_descs)}")
for desc in mismatch_descs[:10]:
    print(f"\nDescription: {desc}")
    print(df[df['Description'] == desc]['Category'].value_counts())

# 2. Check for gibberish/short descriptions
short_descs = df[df['Description'].str.len() < 3]['Description'].unique()
print(f"\nShort descriptions (<3 chars): {len(short_descs)}")
print(short_descs[:20])

# 3. Frequency of most common descriptions
print("\nTop 10 most frequent descriptions:")
print(df['Description'].value_counts().head(10))
