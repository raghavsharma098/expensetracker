import pandas as pd
import os

def clean_and_combine():
    path = r'c:\Users\Palak\Desktop\projectml\dataset'
    
    # Standard schema
    # Columns: ['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']
    
    all_dfs = []

    # 1. Personal_Finance_Dataset.csv
    f1 = os.path.join(path, 'Personal_Finance_Dataset.csv')
    if os.path.exists(f1):
        df1 = pd.read_csv(f1)
        df1 = df1.rename(columns={
            'Transaction Description': 'Description'
        })
        df1['Account'] = 'Unknown'
        df1 = df1[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']]
        all_dfs.append(df1)
        print(f"Loaded {f1}")

    # 2. personal finance data.xlsx
    f2 = os.path.join(path, 'personal finance data.xlsx')
    if os.path.exists(f2):
        df2 = pd.read_excel(f2)
        df2 = df2.rename(columns={
            'Date / Time': 'Date',
            'Mode': 'Account',
            'Income/Expense': 'Type',
            'Debit/Credit': 'Amount'
        })
        # Note: 'Sub category' is present but we'll stick to the core schema.
        df2 = df2[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']] if 'Description' in df2.columns else df2.assign(Description='N/A')[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']]
        # Wait, looking at my analysis, f2 did NOT have Description in columns? 
        # COLUMNS: ['Date / Time', 'Mode', 'Category', 'Sub category', 'Income/Expense', 'Debit/Credit']
        # I'll create an empty Description or use "Transferred/Payment" as placeholder or just leave as empty string.
        if 'Description' not in df2.columns:
            df2['Description'] = 'Transaction via ' + df2['Account'].astype(str)
        
        df2 = df2[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']]
        all_dfs.append(df2)
        print(f"Loaded {f2}")

    # 3. personal_transactions.csv
    f3 = os.path.join(path, 'personal_transactions.csv')
    if os.path.exists(f3):
        df3 = pd.read_csv(f3)
        df3 = df3.rename(columns={
            'Transaction Type': 'Type',
            'Account Name': 'Account'
        })
        # Map debit -> Expense, credit -> Income
        df3['Type'] = df3['Type'].replace({'debit': 'Expense', 'credit': 'Income'})
        df3 = df3[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']]
        all_dfs.append(df3)
        print(f"Loaded {f3}")

    # 4. personal_transactions_dashboard_ready (2).xlsx
    f4 = os.path.join(path, 'personal_transactions_dashboard_ready (2).xlsx')
    if os.path.exists(f4):
        df4 = pd.read_excel(f4)
        df4 = df4.rename(columns={
            'Transaction Type': 'Type',
            'Account Name': 'Account'
        })
        df4['Type'] = df4['Type'].replace({'debit': 'Expense', 'credit': 'Income'})
        df4 = df4[['Date', 'Description', 'Amount', 'Category', 'Type', 'Account']]
        all_dfs.append(df4)
        print(f"Loaded {f4}")

    if not all_dfs:
        print("No dataframes to combine.")
        return

    # Combine
    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"Initial combination size: {combined_df.shape}")

    # Standardize Date
    combined_df['Date'] = pd.to_datetime(combined_df['Date'], errors='coerce')
    
    # Standardize Amount
    combined_df['Amount'] = pd.to_numeric(combined_df['Amount'], errors='coerce')

    # Drop rows without critical info
    combined_df = combined_df.dropna(subset=['Date', 'Amount'])
    print(f"Size after dropping NaNs in Date/Amount: {combined_df.shape}")

    # Remove duplicates
    combined_df = combined_df.drop_duplicates()
    print(f"Size after removing duplicates: {combined_df.shape}")

    # Reset Index
    combined_df = combined_df.reset_index(drop=True)

    # Save
    output_file = 'combined_dataset.csv'
    combined_df.to_csv(output_file, index=False)
    print(f"Final dataset saved to {output_file}")
    print("\nFinal Dataset Info:")
    print(combined_df.info())
    print("\nFirst 5 rows:")
    print(combined_df.head())

if __name__ == "__main__":
    clean_and_combine()
