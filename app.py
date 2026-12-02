"""Interactive dashboard for the Retail Big Data Analytics project."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'

st.set_page_config(page_title='Retail Big Data Analytics', page_icon='📊', layout='wide', initial_sidebar_state='expanded')

@st.cache_data(show_spinner=False)
def read_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def read_json(path):
    p = Path(path)
    if not p.exists(): return {}
    try: return json.loads(p.read_text(encoding='utf-8'))
    except Exception: return {}

@st.cache_data(show_spinner=False)
def load_base():
    tx = read_csv(DATA / 'transactions.csv')
    cust = read_csv(DATA / 'customers.csv')
    prod = read_csv(DATA / 'products.csv')
    return tx, cust, prod

# UI styling
st.markdown('''<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: #f5f7fb; border: 1px solid #e6eaf2; padding: 14px 16px; border-radius: 12px;}
[data-testid="stSidebar"] {background: #f7f8fc;}
.small-note {color:#667085;font-size:0.88rem;}
</style>''', unsafe_allow_html=True)

transactions, customers, products = load_base()
monthly = read_csv(OUT / 'monthly_summary.csv')
categories = read_csv(OUT / 'category_summary.csv')
segments = read_csv(OUT / 'rfm_segments.csv')
segment_profile = read_csv(OUT / 'rfm_segment_profile.csv')
rules = read_csv(OUT / 'association_rules.csv')
churn_models = read_csv(OUT / 'churn_model_comparison.csv')
forecast = read_csv(OUT / 'forecast_next_8_weeks.csv')
city = read_csv(OUT / 'city_summary.csv')
weekly = read_csv(OUT / 'weekly_revenue.csv')
kpis = read_json(OUT / 'eda_kpis.json')

st.sidebar.title('📊 Retail BDA')
st.sidebar.caption('MCA Semester III • Big Data Analytics')
page = st.sidebar.radio('Navigation', ['Executive Overview', 'Sales Analytics', 'Customer Behaviour', 'Churn Prediction', 'Sales Forecasting', 'Market Basket Analysis', 'Big Data Pipeline', 'Explore / Upload Data'])
st.sidebar.divider()
st.sidebar.caption('Dataset: generated retail transactions')
st.sidebar.caption(f"Transactions loaded: {len(transactions):,}" if not transactions.empty else 'Base dataset not found')


def money(v):
    try: return f'₹{float(v):,.0f}'
    except Exception: return '—'

def show_empty(message): st.info(message)

def chart_or_empty(df, x, y, title, kind='line'):
    if df.empty or x not in df or y not in df:
        show_empty(f'{title}: no output available. Run analytics/run_all.py first.'); return
    if kind == 'bar': fig = px.bar(df, x=x, y=y, title=title, template='plotly_white')
    elif kind == 'area': fig = px.area(df, x=x, y=y, title=title, template='plotly_white')
    else: fig = px.line(df, x=x, y=y, title=title, markers=True, template='plotly_white')
    fig.update_layout(margin=dict(l=10,r=10,t=55,b=10), height=370)
    st.plotly_chart(fig, use_container_width=True)

st.title('Retail Sales & Customer Behaviour Analytics')
st.markdown('<div class="small-note">An interactive analytical layer over the project’s generated datasets and model outputs.</div>', unsafe_allow_html=True)

if page == 'Executive Overview':
    revenue = pd.to_numeric(transactions.get('net_amount', pd.Series(dtype=float)), errors='coerce').sum()
    invoices = transactions['invoice_id'].nunique() if 'invoice_id' in transactions else 0
    cust_count = transactions['customer_id'].nunique() if 'customer_id' in transactions else len(customers)
    aov = revenue / invoices if invoices else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Net Revenue', money(revenue)); c2.metric('Invoices', f'{invoices:,}'); c3.metric('Customers', f'{cust_count:,}'); c4.metric('Average Order Value', money(aov))
    left,right = st.columns(2)
    with left: chart_or_empty(monthly, 'month', 'revenue', 'Monthly revenue trend', 'area')
    with right: chart_or_empty(categories, 'category', 'revenue', 'Revenue by product category', 'bar')
    st.subheader('Business snapshot')
    if not transactions.empty:
        a,b = st.columns(2)
        with a:
            if 'store_city' in transactions:
                city_live = transactions.groupby('store_city', as_index=False)['net_amount'].sum().sort_values('net_amount', ascending=False).head(8)
                st.plotly_chart(px.bar(city_live, x='store_city', y='net_amount', title='Top cities by revenue', template='plotly_white'), use_container_width=True)
        with b:
            if 'channel' in transactions:
                ch = transactions.groupby('channel', as_index=False)['net_amount'].sum()
                st.plotly_chart(px.pie(ch, names='channel', values='net_amount', title='Revenue by sales channel'), use_container_width=True)
    st.caption('Figures are calculated from the project CSVs. Historical model outputs are shown on their respective pages.')

elif page == 'Sales Analytics':
    st.subheader('Sales performance')
    if transactions.empty: show_empty('Place data/transactions.csv in the project data folder.')
    else:
        tx = transactions.copy(); tx['invoice_date'] = pd.to_datetime(tx['invoice_date'], errors='coerce'); tx['net_amount'] = pd.to_numeric(tx['net_amount'], errors='coerce').fillna(0)
        min_d,max_d = tx.invoice_date.min(), tx.invoice_date.max()
        if pd.notna(min_d) and pd.notna(max_d):
            d1,d2 = st.columns(2)
            start = d1.date_input('Start date', min_d.date()); end = d2.date_input('End date', max_d.date())
            tx = tx[(tx.invoice_date.dt.date >= start) & (tx.invoice_date.dt.date <= end)]
        if tx.empty: show_empty('No transactions found for this date range.')
        else:
            a,b,c = st.columns(3); a.metric('Revenue', money(tx.net_amount.sum())); b.metric('Invoices', f"{tx.invoice_id.nunique():,}"); c.metric('Units sold', f"{pd.to_numeric(tx.quantity, errors='coerce').sum():,.0f}")
            tx['month'] = tx.invoice_date.dt.to_period('M').astype(str)
            monthly_live = tx.groupby('month', as_index=False).agg(revenue=('net_amount','sum'), invoices=('invoice_id','nunique'))
            chart_or_empty(monthly_live, 'month', 'revenue', 'Revenue over selected period', 'line')
            col1,col2 = st.columns(2)
            with col1:
                if 'store_city' in tx:
                    top = tx.groupby('store_city', as_index=False).net_amount.sum().nlargest(10,'net_amount')
                    st.plotly_chart(px.bar(top, x='store_city', y='net_amount', title='Top 10 cities', template='plotly_white'), use_container_width=True)
            with col2:
                if 'payment_mode' in tx:
                    pay = tx.groupby('payment_mode', as_index=False).net_amount.sum()
                    st.plotly_chart(px.pie(pay, names='payment_mode', values='net_amount', title='Payment mode mix'), use_container_width=True)
            st.download_button('Download filtered transactions', tx.to_csv(index=False).encode('utf-8'), 'filtered_transactions.csv', 'text/csv')
    if not categories.empty: st.dataframe(categories, use_container_width=True, hide_index=True)

elif page == 'Customer Behaviour':
    st.subheader('Customer segmentation and RFM analysis')
    if not segments.empty:
        if 'segment' in segments:
            counts = segments.groupby('segment', as_index=False).customer_id.count().rename(columns={'customer_id':'customers'})
            left,right = st.columns(2)
            with left: st.plotly_chart(px.pie(counts, names='segment', values='customers', title='Customer segment distribution'), use_container_width=True)
            with right:
                if {'segment','monetary'}.issubset(segments.columns):
                    val = segments.groupby('segment', as_index=False).monetary.mean()
                    st.plotly_chart(px.bar(val, x='segment', y='monetary', title='Average customer monetary value', template='plotly_white'), use_container_width=True)
        st.dataframe(segments.head(500), use_container_width=True, hide_index=True)
        st.download_button('Download customer segments', segments.to_csv(index=False).encode(), 'customer_segments.csv', 'text/csv')
    else: show_empty('RFM segment output is missing. Run python analytics/run_all.py.')
    if not segment_profile.empty:
        st.subheader('Segment profile'); st.dataframe(segment_profile, use_container_width=True, hide_index=True)

elif page == 'Churn Prediction':
    st.subheader('Customer churn model comparison')
    if not churn_models.empty:
        metric = 'roc_auc' if 'roc_auc' in churn_models else churn_models.columns[-1]
        st.plotly_chart(px.bar(churn_models, x='model', y=metric, title=f'Model comparison ({metric})', range_y=[0,1], template='plotly_white'), use_container_width=True)
        st.dataframe(churn_models, use_container_width=True, hide_index=True)
        st.download_button('Download model comparison', churn_models.to_csv(index=False).encode(), 'churn_model_comparison.csv', 'text/csv')
    else: show_empty('Churn model results not found. Run the analytics pipeline.')
    importance = read_csv(OUT / 'churn_feature_importance.csv')
    if not importance.empty:
        st.subheader('Important churn predictors')
        st.plotly_chart(px.bar(importance.head(15), x=importance.columns[-1], y=importance.columns[0], orientation='h', title='Feature importance', template='plotly_white'), use_container_width=True)

elif page == 'Sales Forecasting':
    st.subheader('Future sales forecast')
    if not forecast.empty:
        st.plotly_chart(px.line(forecast, x='week_ending', y='forecast_revenue', markers=True, title='Forecast revenue for the next eight weeks', template='plotly_white'), use_container_width=True)
        if {'lower','upper'}.issubset(forecast.columns):
            fig = go.Figure(); fig.add_trace(go.Scatter(x=forecast.week_ending,y=forecast.upper,mode='lines',line=dict(width=0),showlegend=False)); fig.add_trace(go.Scatter(x=forecast.week_ending,y=forecast.lower,mode='lines',fill='tonexty',line=dict(width=0),name='Forecast range')); fig.add_trace(go.Scatter(x=forecast.week_ending,y=forecast.forecast_revenue,mode='lines+markers',name='Forecast')); fig.update_layout(title='Forecast with lower and upper estimates',template='plotly_white',height=400); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(forecast, use_container_width=True, hide_index=True)
        st.download_button('Download forecast', forecast.to_csv(index=False).encode(), 'sales_forecast.csv', 'text/csv')
    else: show_empty('Forecast output not found. Run the analytics pipeline.')
    comp = read_csv(OUT / 'forecast_model_comparison.csv')
    if not comp.empty: st.subheader('Forecast model evaluation'); st.dataframe(comp, use_container_width=True, hide_index=True)

elif page == 'Market Basket Analysis':
    st.subheader('Frequently purchased product combinations')
    if not rules.empty:
        sort_col = 'lift' if 'lift' in rules else rules.columns[0]
        top = rules.sort_values(sort_col, ascending=False).head(20)
        st.plotly_chart(px.bar(top, x='lift', y='antecedent', color='confidence', orientation='h', hover_data=['consequent','support','confidence'], title='Top association rules by lift', template='plotly_white'), use_container_width=True)
        st.dataframe(top, use_container_width=True, hide_index=True)
        st.download_button('Download association rules', rules.to_csv(index=False).encode(), 'association_rules.csv', 'text/csv')
    else: show_empty('Association rules not found. Run the analytics pipeline.')
    pairs = read_csv(OUT / 'top_product_pairs.csv')
    if not pairs.empty: st.subheader('Top product pairs'); st.dataframe(pairs, use_container_width=True, hide_index=True)

elif page == 'Big Data Pipeline':
    st.subheader('Architecture and processing workflow')
    st.markdown('''
    **Source CSV data** → **Data cleaning / deduplication** → **MapReduce jobs** → **Hive warehouse queries** → **Python analytics & ML** → **Interactive dashboard**

    - **Hadoop MapReduce:** mapper/reducer scripts are included. The local shell pipeline simulates the mapper-sort-reducer flow; a real Hadoop cluster run requires Hadoop Streaming and cluster configuration.
    - **HDFS:** the Hadoop execution script is provided for a configured cluster. Local CSV files are used for the laptop demonstration.
    - **Apache Hive:** table creation, loading and analytical HQL scripts are included. A live Hive service is required to execute them.
    - **Analytics:** EDA, RFM segmentation, churn prediction, sales forecasting and Apriori association rules are generated by the Python pipeline.
    ''')
    st.info('Academic transparency: local MapReduce simulation is not a distributed Hadoop cluster. Do not describe it as a live cluster execution unless you have run it on a configured Hadoop environment.')
    items = [('Raw transactions', DATA/'transactions.csv'),('Customers',DATA/'customers.csv'),('Products',DATA/'products.csv'),('Monthly summary',OUT/'monthly_summary.csv'),('RFM segments',OUT/'rfm_segments.csv'),('Churn results',OUT/'churn_model_comparison.csv'),('Forecast',OUT/'forecast_next_8_weeks.csv'),('Association rules',OUT/'association_rules.csv')]
    status = pd.DataFrame([{'Artifact':n,'Available':p.exists(),'Size (MB)':round(p.stat().st_size/1024/1024,2) if p.exists() else 0} for n,p in items])
    st.dataframe(status,use_container_width=True,hide_index=True)
    st.subheader('Existing analytical figures')
    figs = sorted((OUT/'figures').glob('*.png')) if (OUT/'figures').exists() else []
    if figs:
        cols=st.columns(2)
        for i,p in enumerate(figs):
            with cols[i%2]: st.image(str(p),caption=p.stem,use_container_width=True)

elif page == 'Explore / Upload Data':
    st.subheader('Explore a CSV file')
    st.write('Upload a retail transaction CSV to inspect its structure and calculate basic KPIs. Expected columns include invoice_id, invoice_date, customer_id, quantity and net_amount.')
    uploaded = st.file_uploader('Choose a transaction CSV', type=['csv'])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.success(f'Loaded {len(df):,} rows and {len(df.columns)} columns.')
            st.dataframe(df.head(100), use_container_width=True)
            numeric = df.select_dtypes(include='number').columns.tolist()
            if 'net_amount' in df.columns:
                amount = pd.to_numeric(df.net_amount,errors='coerce').fillna(0)
                a,b,c=st.columns(3); a.metric('Revenue total',money(amount.sum())); b.metric('Average transaction value',money(amount.mean())); c.metric('Missing cells',f'{int(df.isna().sum().sum()):,}')
            if 'invoice_date' in df.columns and 'net_amount' in df.columns:
                temp=df.copy(); temp['invoice_date']=pd.to_datetime(temp.invoice_date,errors='coerce'); temp['net_amount']=pd.to_numeric(temp.net_amount,errors='coerce').fillna(0); temp=temp.dropna(subset=['invoice_date']); temp['month']=temp.invoice_date.dt.to_period('M').astype(str); m=temp.groupby('month',as_index=False).net_amount.sum(); chart_or_empty(m,'month','net_amount','Uploaded file: monthly revenue','line')
            if 'store_city' in df.columns and 'net_amount' in df.columns:
                top=df.groupby('store_city',as_index=False).net_amount.sum().nlargest(15,'net_amount'); st.plotly_chart(px.bar(top,x='store_city',y='net_amount',title='Uploaded file: city revenue',template='plotly_white'),use_container_width=True)
            st.download_button('Download uploaded data copy',df.to_csv(index=False).encode(),'uploaded_data_copy.csv','text/csv')
        except Exception as e: st.error(f'Could not read this CSV: {e}')
    else: st.caption('Your uploaded file is processed in memory and is not saved over the project dataset.')

st.divider()
st.caption('MCA Semester III Project • Big Data Analytics for Retail Sales and Customer Behaviour Prediction')
