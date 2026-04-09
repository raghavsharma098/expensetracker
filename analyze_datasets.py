import pandas as pd
import os
import json

def default_serializer(obj):
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)

path = r'c:\Users\Palak\Desktop\projectml\dataset'
files = [
    'Personal_Finance_Dataset.csv',
    'personal finance data.xlsx',
    'personal_transactions.csv',
    'personal_transactions_dashboard_ready (2).xlsx'
]

results = {}

for f in files:
    full_path = os.path.join(path, f)
    try:
        if f.endswith('.csv'):
            df = pd.read_csv(full_path)
        else:
            df = pd.read_excel(full_path)
        results[f] = {
            "columns": df.columns.tolist(),
            "shape": df.shape,
            "sample": df.head(1).to_dict(orient='records')
        }
    except Exception as e:
        results[f] = {"error": str(e)}

with open('analysis_results.json', 'w') as f:
    json.dump(results, f, indent=4, default=default_serializer)
