import pandas as pd
import json

def analyze():
    df_a = pd.read_csv('combined_dataset.csv')
    df_b = pd.read_csv('new.csv')
    
    results = {
        "dataset_a": {
            "columns": df_a.columns.tolist(),
            "count": len(df_a),
            "categories": df_a['Category'].unique().tolist()
        },
        "dataset_b": {
            "columns": df_b.columns.tolist(),
            "count": len(df_b),
            "categories": df_b['category'].unique().tolist() if 'category' in df_b.columns else (df_b['Category'].unique().tolist() if 'Category' in df_b.columns else [])
        }
    }
    
    with open('merge_analysis.json', 'w') as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    analyze()
