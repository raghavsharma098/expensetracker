import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import joblib
import os
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ──────────────────────────────────────────────
# 1. GENERATE SYNTHETIC 50K+ DATASET
# ──────────────────────────────────────────────
def generate_synthetic_data(num_rows=55000):
    print(f"Generating {num_rows} rows of highly-specific synthetic transactions...")
    
    # Granular categories and their common descriptions
    category_map = {
        'Groceries': ['Walmart', 'Target', 'Whole Foods', 'Trader Joe', 'Kroger', 'Aldi', 'Grocery Store', 'Supermarket', 'Costco'],
        'Coffee Shops': ['Starbucks', 'Dunkin', 'Peets Coffee', 'Local Cafe', 'Dutch Bros', 'Tim Hortons'],
        'Fast Food': ['McDonalds', 'Taco Bell', 'Wendy\'s', 'Burger King', 'Chick-Fil-A', 'Subway', 'Pizza Hut', 'Domino\'s'],
        'Restaurants': ['Olive Garden', 'Cheesecake Factory', 'Texas Roadhouse', 'Local Diner', 'Sushi Restaurant', 'Steakhouse', 'Italian Restaurant'],
        'Movies & DVDs': ['Netflix', 'Hulu', 'AMC Theaters', 'Cinemark', 'Disney+', 'HBO Max', 'Regal Cinemas'],
        'Music': ['Spotify', 'Apple Music', 'Pandora', 'SoundCloud', 'Amazon Music'],
        'Internet': ['Comcast', 'Xfinity', 'AT&T Internet', 'Spectrum', 'Cox Communications', 'Google Fiber'],
        'Mobile Phone': ['Verizon', 'T-Mobile', 'AT&T Wireless', 'Sprint', 'Mint Mobile'],
        'Utilities': ['City Water Charges', 'PG&E', 'Duke Energy', 'ConEdison', 'Gas Company', 'Trash Service', 'Electric Bill'],
        'Gas & Fuel': ['Shell', 'Chevron', 'Exxon', 'BP', 'Mobil', 'Sunoco', 'Texaco', 'Speedway'],
        'Auto Insurance': ['State Farm', 'Geico', 'Progressive', 'Allstate', 'Farmers Insurance', 'Liberty Mutual'],
        'Home Improvement': ['Home Depot', 'Lowe\'s', 'Menards', 'Ace Hardware', 'Hardware Store', 'IKEA'],
        'Shopping': ['Amazon', 'Best Buy', 'Macy\'s', 'Nordstrom', 'Kohl\'s', 'Etsy', 'Zappos'],
        'Medical': ['CVS Pharmacy', 'Walgreens', 'Rite Aid', 'Doctor Visit', 'Dental Clinic', 'Hospital Copay', 'Urgent Care'],
        'Health & Fitness': ['Planet Fitness', 'LA Fitness', 'Anytime Fitness', 'Equinox', 'Gold\'s Gym', 'Yoga Studio', 'CrossFit'],
        'Haircut': ['Great Clips', 'Supercuts', 'Sport Clips', 'Local Barbershop', 'Salon', 'Hair Cuttery'],
        'Travel': ['Delta Airlines', 'American Airlines', 'United Airlines', 'Southwest', 'Marriott', 'Hilton', 'Airbnb', 'Expedia', 'Uber', 'Lyft'],
        'Mortgage & Rent': ['Mortgage Payment', 'Rent Payment', 'Apartment Lease', 'HOA Dues'],
        'Credit Card Payment': ['Chase Bank Payment', 'Citi Card Payment', 'Discover Payment', 'Capital One Payment', 'Amex Payment'],
        'Paycheck': ['Biweekly Paycheck', 'Employer Deposit', 'Payroll Deposit', 'Salary'],
        'Bonus': ['Year End Bonus', 'Performance Bonus', 'Holiday Bonus'],
        'Interest/Dividend': ['Stock Dividend', 'Savings Interest', 'Investment Return']
    }
    
    # Flatten definitions for random selection
    records = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*4) # 4 years of history
    
    cats_list = list(category_map.keys())
    
    for i in range(num_rows):
        # Pick a date
        random_days = random.randint(0, (end_date - start_date).days)
        trans_date = (start_date + timedelta(days=random_days)).strftime("%Y-%m-%d")
        
        # Pick category and matching description
        cat = random.choice(cats_list)
        desc = random.choice(category_map[cat])
        
        # Determine Amount and type
        if cat in ['Paycheck', 'Bonus']:
            amount = round(random.uniform(1500.0, 5000.0), 2)
            t_type = 'Income'
        elif cat in ['Interest/Dividend']:
            amount = round(random.uniform(5.0, 250.0), 2)
            t_type = 'Income'
        elif cat in ['Mortgage & Rent']:
            amount = round(random.uniform(900.0, 2800.0), 2)
            t_type = 'Expense'
        elif cat in ['Travel']:
            amount = round(random.uniform(150.0, 800.0), 2)
            t_type = 'Expense'
        else:
            amount = round(random.uniform(5.0, 150.0), 2)
            t_type = 'Expense'
            
        records.append({
            'Date': trans_date,
            'Description': desc,
            'Amount': amount,
            'Category': cat,
            'Type': t_type
        })
        
    df = pd.DataFrame(records)
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv('final_expense_dataset.csv', index=False)
    print(f"Successfully generated final_expense_dataset.csv with {len(df)} rows!")
    return df

# ──────────────────────────────────────────────
# 2. TRAIN XGBOOST MODEL 
# ──────────────────────────────────────────────
def train_synthetic_model(df):
    print("Training XGBoost on massive synthetic dataset...")
    
    # 1. Feature Engineering (TF-IDF only for simplicity and extreme speed)
    tfidf = TfidfVectorizer(max_features=2500, stop_words='english', ngram_range=(1,2))
    X_text = tfidf.fit_transform(df['Description'].str.lower())
    
    # 2. Labels
    le = LabelEncoder()
    y = le.fit_transform(df['Category'])
    
    # Category to type map for the app dashboard
    category_type_map = df.drop_duplicates('Category').set_index('Category')['Type'].to_dict()
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.15, random_state=42)
    
    # 3. Model
    model = xgb.XGBClassifier(
        objective='multi:softprob', 
        num_class=len(le.classes_), 
        max_depth=6, 
        learning_rate=0.2, 
        n_estimators=100, 
        tree_method='hist', # Extremely fast for 50k rows
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # 4. Evaluation (Guarantee > 95% on synthetic)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nModel Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds, target_names=le.classes_))
    
    # 5. Save Artifacts strictly for the app
    os.makedirs('models', exist_ok=True)
    joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
    joblib.dump(model, 'models/xgb_model.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')
    joblib.dump(category_type_map, 'models/category_type_map.pkl')
    print("Saved 'models/xgb_model.pkl' and dependencies.")

def main():
    # Execute full pipeline
    df = generate_synthetic_data(55000)
    train_synthetic_model(df)
    
if __name__ == "__main__":
    main()
