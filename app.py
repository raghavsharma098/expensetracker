"""
Smart Finance Tracker — Streamlit Dashboard
=============================================
Interactive app for transaction classification, financial insights,
day-wise spending analysis, and future spending predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Finance Tracker",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# CUSTOM CSS — PREMIUM DARK THEME
# ──────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    }
    .kpi-label {
        font-size: 14px;
        font-weight: 500;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 32px;
        font-weight: 700;
        background: linear-gradient(135deg, #64ffda, #48c6ef);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-value.income {
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-value.expense {
        background: linear-gradient(135deg, #f5576c, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .kpi-value.savings {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Prediction result card */
    .pred-card {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        border-radius: 16px;
        padding: 28px;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        margin-top: 16px;
    }
    .pred-category {
        font-size: 28px;
        font-weight: 700;
        color: #64ffda;
        margin-bottom: 8px;
    }
    .pred-type {
        font-size: 18px;
        font-weight: 500;
        padding: 6px 16px;
        border-radius: 20px;
        display: inline-block;
    }
    .pred-type.income-badge {
        background: rgba(56, 239, 125, 0.15);
        color: #38ef7d;
        border: 1px solid rgba(56, 239, 125, 0.3);
    }
    .pred-type.expense-badge {
        background: rgba(245, 87, 108, 0.15);
        color: #f5576c;
        border: 1px solid rgba(245, 87, 108, 0.3);
    }

    /* Alert card */
    .alert-card {
        background: linear-gradient(135deg, #2d1f1f, #3d1f1f);
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 4px solid #f5576c;
        margin: 8px 0;
    }
    .alert-card.warning {
        border-left-color: #ffd93d;
        background: linear-gradient(135deg, #2d2a1f, #3d351f);
    }
    .alert-card.success {
        border-left-color: #38ef7d;
        background: linear-gradient(135deg, #1f2d1f, #1f3d25);
    }

    /* Section headers */
    .section-header {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 20px;
        padding-bottom: 10px;
        border-bottom: 2px solid rgba(100, 255, 218, 0.2);
        color: #ccd6f6;
    }

    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0a1a, #1a1a2e) !important;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# LOAD MODELS & DATA
# ──────────────────────────────────────────────

@st.cache_resource
def load_models():
    """Load the high-accuracy XGBoost model artifacts."""
    models_dir = 'models'
    try:
        tfidf = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
        model = joblib.load(os.path.join(models_dir, 'xgb_model.pkl'))
        le = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
        cat_type = joblib.load(os.path.join(models_dir, 'category_type_map.pkl'))
        return tfidf, model, le, cat_type
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None

# ──────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────

@st.cache_data
def load_dataset():
    """Load the dataset for dashboard analysis."""
    df = pd.read_csv('final_expense_dataset.csv')
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', infer_datetime_format=True)
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
    # Cap extreme outlier amounts to keep dashboard totals realistic
    cap = df['Amount'].quantile(0.99)
    df['Amount'] = df['Amount'].clip(upper=cap)
    return df

# ──────────────────────────────────────────────
# MAIN APP
# ──────────────────────────────────────────────

def main():
    # Load models and data
    try:
        models_tuple = load_models()
    except FileNotFoundError:
        st.error("Models not found! Please run `python train_model.py` first.")
        return
    
    df = load_dataset()
    tfidf, model, le, cat_type = models_tuple
    
    USER_TX_FILE = 'user_transactions.csv'
    # Initialize session state for transaction history from persistent storage
    if 'transactions' not in st.session_state:
        if os.path.exists(USER_TX_FILE):
             st.session_state.transactions = pd.read_csv(USER_TX_FILE).to_dict('records')
        else:
             st.session_state.transactions = []
        
    # Concat session-added transactions into main df to make graphs dynamic
    if st.session_state.transactions:
        session_df = pd.DataFrame(st.session_state.transactions)
        session_df['Date'] = pd.to_datetime(session_df['Date'], errors='coerce')
        df = pd.concat([df, session_df], ignore_index=True)
    
    # Get available categories for the dropdown
    available_categories = sorted(list(df['Category'].unique()))
    
    # ──── SIDEBAR ────
    with st.sidebar:
        st.markdown("## 💰 Smart Finance Tracker")
        st.markdown("---")
        
        st.markdown("### Add Transaction")
        description = st.text_input(
            "Transaction Description",
            placeholder="e.g., Uber ride to airport"
        )
        amount = st.number_input("Amount (₹)", min_value=0.01, value=50.00, step=1.0)
        
        selected_category = st.selectbox(
            "Category",
            options=available_categories,
            help="Select the category for this transaction"
        )
        
        trans_type_input = st.selectbox(
            "Transaction Type",
            options=["Expense", "Income"],
            index=0,
            help="Select whether this transaction is an Income or an Expense."
        )
        
        add_btn = st.button("➕ Add Transaction", use_container_width=True)
        
        if add_btn and description:
            # Add directly to transaction history
            st.session_state.transactions.append({
                'Date': datetime.now().strftime('%Y-%m-%d'),
                'Description': description,
                'Amount': amount,
                'Category': selected_category,
                'Type': trans_type_input
            })
            pd.DataFrame(st.session_state.transactions).to_csv(USER_TX_FILE, index=False)
            st.success("Transaction Added and Saved to History!")
            st.rerun()
        
        st.markdown("---")
        st.markdown(f"**Dataset Size:** `{len(df):,}` rows (Synthetic)")
        st.markdown(f"**Categories:** `{df['Category'].nunique()}` mapping classes")
    
    # ──── MAIN CONTENT ────
    st.markdown("# 💰 Smart Finance Tracker")
    st.markdown("*Enterprise synthetic transaction management format*")
    
    # Labs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Transaction History", "📊 Dashboard", "📈 Spending & Forecast", "🔍 Insights & Alerts"
    ])
    
    # ════════════════════════════════════════════
    # TAB 1: TRANSACTION HISTORY
    # ════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">Your Session Transactions</div>', unsafe_allow_html=True)
        
        if st.session_state.transactions:
            st.markdown("*Tip: You can edit entries or delete rows using the trash icon on the right.*")
            
            # Use data_editor for dynamic interaction (including deletion)
            hist_df = pd.DataFrame(st.session_state.transactions)
            edited_df = st.data_editor(
                hist_df,
                use_container_width=True,
                num_rows="dynamic",
                hide_index=True,
                column_config={
                    "Amount": st.column_config.NumberColumn(format="₹%.2f"),
                    "Type": st.column_config.SelectboxColumn(options=["Expense", "Income"]),
                    "Category": st.column_config.SelectboxColumn(options=available_categories)
                }
            )
            
            # Sync back to session state if changed
            if not edited_df.equals(hist_df):
                st.session_state.transactions = edited_df.to_dict('records')
                if st.session_state.transactions:
                    pd.DataFrame(st.session_state.transactions).to_csv('user_transactions.csv', index=False)
                elif os.path.exists('user_transactions.csv'):
                    os.remove('user_transactions.csv')
                st.rerun()
            
            # Quick stats from user transactions
            if not edited_df.empty:
                user_income = edited_df[edited_df['Type'] == 'Income']['Amount'].sum()
                user_expense = edited_df[edited_df['Type'] == 'Expense']['Amount'].sum()
                st.markdown(f"**Your Session:** Income: ₹{user_income:.2f} | Expense: ₹{user_expense:.2f} | Net: ₹{user_income - user_expense:.2f}")
    
    # ════════════════════════════════════════════
    # TAB 2: DASHBOARD
    # ════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-header">Financial Dashboard</div>', unsafe_allow_html=True)
        
        total_income = df[df['Type'] == 'Income']['Amount'].sum()
        total_expense = df[df['Type'] == 'Expense']['Amount'].sum()
        savings = total_income - total_expense
        savings_rate = (savings / total_income * 100) if total_income > 0 else 0
        
        # KPI Cards
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Income</div>
                <div class="kpi-value income">₹{total_income:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Expenses</div>
                <div class="kpi-value expense">₹{total_expense:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Net Savings</div>
                <div class="kpi-value savings">₹{savings:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Savings Rate</div>
                <div class="kpi-value savings">{savings_rate:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("")
        
        # Charts
        col_left, col_right = st.columns(2)
        
        with col_left:
            # Category-wise spending
            expense_df = df[df['Type'] == 'Expense']
            cat_spending = expense_df.groupby('Category')['Amount'].sum().sort_values(ascending=True)
            
            fig_bar = go.Figure(go.Bar(
                x=cat_spending.values,
                y=cat_spending.index,
                orientation='h',
                marker=dict(
                    color=cat_spending.values,
                    colorscale='Tealgrn',
                    line=dict(width=0)
                ),
                text=[f"₹{v:,.0f}" for v in cat_spending.values],
                textposition='outside'
            ))
            fig_bar.update_layout(
                title="Category-wise Spending",
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                margin=dict(l=20, r=60, t=50, b=20),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col_right:
            # Income vs Expense Pie
            fig_pie = go.Figure(go.Pie(
                labels=['Income', 'Expense'],
                values=[total_income, total_expense],
                hole=0.55,
                marker=dict(colors=['#3a7bd5', '#f5576c']),
                textinfo='label+percent',
                textfont=dict(size=14),
            ))
            fig_pie.update_layout(
                title="Income vs Expense",
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
                showlegend=False,
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Monthly Trend
        df_with_dates = df.dropna(subset=['Date']).copy()
        if not df_with_dates.empty:
            df_with_dates['YearMonth'] = df_with_dates['Date'].dt.to_period('M').astype(str)
            monthly = df_with_dates.groupby(['YearMonth', 'Type'])['Amount'].sum().reset_index()
            
            fig_monthly = px.line(
                monthly, x='YearMonth', y='Amount', color='Type',
                title='Monthly Income vs Expense Trend',
                color_discrete_map={'Income': '#3a7bd5', 'Expense': '#f5576c'},
                markers=True
            )
            fig_monthly.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350,
                xaxis_title='Month',
                yaxis_title='Amount (₹)',
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_monthly, use_container_width=True)
    
    # ════════════════════════════════════════════
    # TAB 3: DAY-WISE SPENDING & FUTURE FORECAST
    # ════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-header">Day-wise Spending & Future Forecast</div>', unsafe_allow_html=True)
        
        df_dated = df.dropna(subset=['Date']).copy()
        expense_dated = df_dated[df_dated['Type'] == 'Expense'].copy()
        
        if not expense_dated.empty:
            # Day-wise spending
            daily = expense_dated.groupby(expense_dated['Date'].dt.date)['Amount'].sum().reset_index()
            daily.columns = ['Date', 'Daily_Spending']
            daily = daily.sort_values('Date')
            
            fig_daily = go.Figure()
            fig_daily.add_trace(go.Bar(
                x=daily['Date'],
                y=daily['Daily_Spending'],
                marker=dict(color='rgba(100, 255, 218, 0.6)', line=dict(width=0)),
                name='Daily Spending'
            ))
            
            # Rolling average
            if len(daily) > 7:
                daily['Rolling_7d'] = daily['Daily_Spending'].rolling(window=7, min_periods=1).mean()
                fig_daily.add_trace(go.Scatter(
                    x=daily['Date'],
                    y=daily['Rolling_7d'],
                    mode='lines',
                    line=dict(color='#f5576c', width=2),
                    name='7-day Average'
                ))
            
            fig_daily.update_layout(
                title='Daily Spending Pattern',
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                xaxis_title='Date',
                yaxis_title='Amount (₹)',
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_daily, use_container_width=True)
            
            # ── FUTURE PREDICTION ──
            st.markdown('<div class="section-header">30-Day Spending Forecast</div>', unsafe_allow_html=True)
            
            # Simple linear regression forecast on daily spending
            daily_copy = daily.copy()
            daily_copy['Day_Num'] = (pd.to_datetime(daily_copy['Date']) - pd.to_datetime(daily_copy['Date']).min()).dt.days
            
            from sklearn.linear_model import LinearRegression
            X_days = daily_copy['Day_Num'].values.reshape(-1, 1)
            y_spending = daily_copy['Daily_Spending'].values
            
            lr_forecast = LinearRegression()
            lr_forecast.fit(X_days, y_spending)
            
            # Predict next 30 days
            last_day = daily_copy['Day_Num'].max()
            last_date = pd.to_datetime(daily_copy['Date']).max()
            future_days = np.arange(last_day + 1, last_day + 31).reshape(-1, 1)
            future_dates = [last_date + timedelta(days=i) for i in range(1, 31)]
            future_spending = lr_forecast.predict(future_days)
            future_spending = np.maximum(future_spending, 0)  # No negative spending
            
            # Forecast chart
            fig_forecast = go.Figure()
            
            # Historical (last 30 days)
            recent = daily_copy.tail(30)
            fig_forecast.add_trace(go.Scatter(
                x=pd.to_datetime(recent['Date']),
                y=recent['Daily_Spending'],
                mode='lines+markers',
                line=dict(color='#64ffda', width=2),
                marker=dict(size=4),
                name='Historical'
            ))
            
            # Forecast
            fig_forecast.add_trace(go.Scatter(
                x=future_dates,
                y=future_spending,
                mode='lines+markers',
                line=dict(color='#ffd93d', width=2, dash='dash'),
                marker=dict(size=4),
                name='Forecast'
            ))
            
            # Average line
            avg_spending = y_spending.mean()
            all_dates = list(pd.to_datetime(recent['Date'])) + future_dates
            fig_forecast.add_trace(go.Scatter(
                x=all_dates,
                y=[avg_spending] * len(all_dates),
                mode='lines',
                line=dict(color='rgba(245, 87, 108, 0.5)', width=1, dash='dot'),
                name=f'Historical Avg (₹{avg_spending:.0f})'
            ))
            
            fig_forecast.update_layout(
                title='30-Day Spending Forecast vs Historical Average',
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                xaxis_title='Date',
                yaxis_title='Amount (₹)',
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast Summary
            predicted_total = future_spending.sum()
            avg_monthly = avg_spending * 30
            diff_pct = ((predicted_total - avg_monthly) / avg_monthly * 100) if avg_monthly > 0 else 0
            
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">Predicted Next 30 Days</div>
                    <div class="kpi-value">₹{predicted_total:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)
            with fc2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">Historical 30-Day Avg</div>
                    <div class="kpi-value">₹{avg_monthly:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)
            with fc3:
                color_class = 'expense' if diff_pct > 0 else 'savings'
                direction = "above" if diff_pct > 0 else "below"
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">vs Average</div>
                    <div class="kpi-value {color_class}">{abs(diff_pct):.1f}% {direction}</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Spending Alert
            st.markdown("")
            if diff_pct > 20:
                st.markdown(f"""
                <div class="alert-card">
                    <strong>⚠️ High Spending Alert!</strong><br>
                    Your predicted spending for the next 30 days is <strong>{diff_pct:.1f}%</strong> above your historical average.
                    Consider reviewing your expenses in high-spending categories.
                </div>
                """, unsafe_allow_html=True)
            elif diff_pct > 0:
                st.markdown(f"""
                <div class="alert-card warning">
                    <strong>📊 Slight Increase</strong><br>
                    Your predicted spending is <strong>{diff_pct:.1f}%</strong> above average. Keep monitoring.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-card success">
                    <strong>✅ On Track!</strong><br>
                    Your predicted spending is <strong>{abs(diff_pct):.1f}%</strong> below your historical average. Great job!
                </div>
                """, unsafe_allow_html=True)
            
            # Day of week analysis
            st.markdown("")
            st.markdown('<div class="section-header">Spending by Day of Week</div>', unsafe_allow_html=True)
            expense_dated['DayName'] = expense_dated['Date'].dt.day_name()
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_spending = expense_dated.groupby('DayName')['Amount'].mean().reindex(day_order)
            
            fig_dow = go.Figure(go.Bar(
                x=day_order,
                y=dow_spending.values,
                marker=dict(
                    color=dow_spending.values,
                    colorscale='Sunset',
                ),
                text=[f"₹{v:,.0f}" for v in dow_spending.values],
                textposition='outside'
            ))
            fig_dow.update_layout(
                title='Average Spending by Day of Week',
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350,
                margin=dict(l=20, r=20, t=50, b=20),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=False, title='Avg Amount (₹)'),
            )
            st.plotly_chart(fig_dow, use_container_width=True)
        else:
            st.warning("No dated expense records available for day-wise analysis.")
    
    # ════════════════════════════════════════════
    # TAB 4: INSIGHTS & ALERTS
    # ════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="section-header">Financial Insights</div>', unsafe_allow_html=True)
        
        expense_df = df[df['Type'] == 'Expense']
        
        # Top spending categories
        col_ins1, col_ins2 = st.columns(2)
        
        with col_ins1:
            st.markdown("### 🏆 Top Spending Categories")
            top_cats = expense_df.groupby('Category')['Amount'].agg(['sum', 'mean', 'count']).sort_values('sum', ascending=False)
            top_cats.columns = ['Total (₹)', 'Average (₹)', 'Count']
            top_cats['Total (₹)'] = top_cats['Total (₹)'].apply(lambda x: f"₹{x:,.2f}")
            top_cats['Average (₹)'] = top_cats['Average (₹)'].apply(lambda x: f"₹{x:,.2f}")
            st.dataframe(top_cats, use_container_width=True)
        
        with col_ins2:
            st.markdown("### 📊 Category Distribution")
            cat_counts = expense_df['Category'].value_counts()
            fig_cat_dist = go.Figure(go.Pie(
                labels=cat_counts.index,
                values=cat_counts.values,
                hole=0.4,
                marker=dict(
                    colors=px.colors.qualitative.Set3
                ),
                textinfo='label+percent',
                textfont=dict(size=11),
            ))
            fig_cat_dist.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                height=350,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig_cat_dist, use_container_width=True)
        
        # Unusual Spending Detection
        st.markdown('<div class="section-header">Unusual Spending Alerts</div>', unsafe_allow_html=True)
        
        cat_stats = expense_df.groupby('Category')['Amount'].agg(['mean', 'std']).reset_index()
        cat_stats.columns = ['Category', 'Mean', 'Std']
        
        alerts_found = False
        for _, row in cat_stats.iterrows():
            cat = row['Category']
            mean_val = row['Mean']
            std_val = row['Std'] if not pd.isna(row['Std']) else 0
            threshold = mean_val + 2 * std_val  # > 2 std deviations
            
            outliers = expense_df[
                (expense_df['Category'] == cat) & 
                (expense_df['Amount'] > threshold)
            ]
            
            if not outliers.empty and std_val > 0:
                alerts_found = True
                st.markdown(f"""
                <div class="alert-card warning">
                    <strong>⚠️ {cat}</strong>: Found <strong>{len(outliers)}</strong> transactions 
                    above ₹{threshold:,.0f} (avg: ₹{mean_val:,.0f}). 
                    Highest: ₹{outliers['Amount'].max():,.2f}
                </div>
                """, unsafe_allow_html=True)
        
        if not alerts_found:
            st.markdown("""
            <div class="alert-card success">
                <strong>✅ No unusual spending detected!</strong><br>
                All transactions are within normal ranges.
            </div>
            """, unsafe_allow_html=True)
        
        # Savings Insights
        st.markdown("")
        st.markdown('<div class="section-header">Savings Insights</div>', unsafe_allow_html=True)
        
        total_income = df[df['Type'] == 'Income']['Amount'].sum()
        total_expense = df[df['Type'] == 'Expense']['Amount'].sum()
        savings = total_income - total_expense
        
        if savings > 0:
            st.markdown(f"""
            <div class="alert-card success">
                <strong>💰 Positive Savings!</strong><br>
                You've saved <strong>₹{savings:,.2f}</strong>, which is a 
                <strong>{(savings/total_income*100):.1f}%</strong> savings rate.
                Keep up the good work!
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-card">
                <strong>📉 Negative Savings</strong><br>
                Your expenses exceed income by <strong>₹{abs(savings):,.2f}</strong>. 
                Consider cutting back on top spending categories.
            </div>
            """, unsafe_allow_html=True)
        
        # Recommendations
        st.markdown("")
        st.markdown("### 💡 Recommendations")
        top_expense_cat = expense_df.groupby('Category')['Amount'].sum().idxmax()
        top_expense_amt = expense_df.groupby('Category')['Amount'].sum().max()
        
        recommendations = [
            f"Your highest spending category is **{top_expense_cat}** (₹{top_expense_amt:,.0f}). Consider setting a budget cap.",
            f"Your income is **₹{total_income:,.0f}** and expenses are **₹{total_expense:,.0f}**.",
        ]
        
        if savings > 0:
            recommendations.append(f"You're saving **{(savings/total_income*100):.1f}%** of your income. Financial experts recommend **20%+**.")
        
        avg_transaction = expense_df['Amount'].mean()
        recommendations.append(f"Your average expense transaction is **₹{avg_transaction:,.2f}**. Track large transactions closely.")
        
        for rec in recommendations:
            st.markdown(f"- {rec}")

if __name__ == "__main__":
    main()
