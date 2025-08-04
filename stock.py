import streamlit as st
from datetime import date
import yfinance as yf
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go
import pandas as pd
import numpy as np
import requests

# Page setup
st.set_page_config(page_title="Stock Forecast App", layout="wide")
st.title('📈 Stock Forecast App')

# Parameters
START = "2015-01-01"
TODAY = date.today().strftime("%Y-%m-%d")
stocks = ('GOOGL', 'AAPL', 'MSFT', 'GME', 'AMZN', 'TSLA')
selected_stock = st.selectbox('Select dataset for prediction', stocks)
n_years = st.slider('Years of prediction:', 1, 4)
period = n_years * 365

# Optional Alpha Vantage API
with st.expander("Alternative Data Source Settings"):
    alpha_vantage_key = st.text_input("Alpha Vantage API Key (optional)", 
                                     help="Only needed if Yahoo Finance data fails")

# Data loading function with fallbacks
@st.cache_data
def load_data(ticker, alpha_vantage_key=""):
    # Try Yahoo Finance first
    try:
        data = yf.download(ticker, START, TODAY)
        if not data.empty and len(data) >= 10:
            data.reset_index(inplace=True)
            return data
    except Exception:
        pass
    
    # Try Alpha Vantage if API key provided
    if alpha_vantage_key:
        try:
            url = f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED&symbol={ticker}&outputsize=full&apikey={alpha_vantage_key}"
            r = requests.get(url)
            data = r.json()
            
            if "Time Series (Daily)" in data:
                # Convert to DataFrame
                time_series = data["Time Series (Daily)"]
                df_list = []
                
                for date_str, values in time_series.items():
                    row = {
                        'Date': date_str,
                        'Open': float(values['1. open']),
                        'High': float(values['2. high']),
                        'Low': float(values['3. low']),
                        'Close': float(values['4. close']),
                        'Adj Close': float(values['5. adjusted close']),
                        'Volume': float(values['6. volume'])
                    }
                    df_list.append(row)
                    
                df = pd.DataFrame(df_list)
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date')
                df = df[(df['Date'] >= START) & (df['Date'] <= TODAY)]
                
                if len(df) >= 10:
                    return df
        except Exception:
            pass
    
    # Create mock data as last resort
    st.warning("Using simulated data for demonstration purposes only.")
    start_date = pd.to_datetime(START)
    end_date = pd.to_datetime(TODAY)
    date_range = pd.date_range(start=start_date, end=end_date, freq='B')
    
    np.random.seed(42)
    n = len(date_range)
    trend = np.linspace(100, 150, n) + np.random.normal(0, 10, n).cumsum() / 5
    trend = np.maximum(trend, 20)
    
    close_prices = trend + np.random.normal(0, trend/50, n)
    open_prices = close_prices + np.random.normal(0, trend/100, n)
    high_prices = np.maximum(close_prices, open_prices) + np.abs(np.random.normal(0, trend/80, n))
    low_prices = np.minimum(close_prices, open_prices) - np.abs(np.random.normal(0, trend/80, n))
    volume = np.random.normal(1000000, 200000, n) + np.random.exponential(500000, n)
    
    return pd.DataFrame({
        'Date': date_range,
        'Open': open_prices,
        'High': high_prices,
        'Low': low_prices,
        'Close': close_prices,
        'Adj Close': close_prices,
        'Volume': volume
    })

# Load data
with st.spinner('Loading data...'):
    data = load_data(selected_stock, alpha_vantage_key)
    st.success('✅ Data loaded successfully!')

# Display raw data
with st.expander("📊 View Raw Stock Data"):
    st.dataframe(data.tail(10))

# Plot raw data
fig = go.Figure()
fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="Stock Open", line=dict(color='blue', width=1)))
fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="Stock Close", line=dict(color='red', width=1)))
fig.layout.update(
    title_text='📉 Historical Stock Price',
    xaxis_rangeslider_visible=True,
    yaxis_title="Price (USD)",
    hovermode="x unified",
    legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    height=500
)
st.plotly_chart(fig, use_container_width=True)

# Prepare data for Prophet
prophet_data = pd.DataFrame({
    'ds': data['Date'],
    'y': data['Close']
}).dropna(subset=['y'])

# Train Prophet model
with st.spinner('Training forecasting model...'):
    try:
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        model.fit(prophet_data)
        
        future = model.make_future_dataframe(periods=period)
        forecast = model.predict(future)
        
        st.success('✅ Forecast completed!')
        
        # Show forecast plot
        st.subheader(f'📅 Stock Price Forecast for {n_years} years')
        fig1 = plot_plotly(model, forecast)
        fig1.update_layout(height=600)
        st.plotly_chart(fig1, use_container_width=True)
        
        # Display forecast components
        st.subheader("🔍 Forecast Components")
        fig2 = model.plot_components(forecast)
        st.write(fig2)
        
        # Show recent predictions vs actual
        st.subheader("📊 Recent Predictions vs Actual")
        recent_data = pd.merge(
            forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(7),
            prophet_data[['ds', 'y']],
            on='ds',
            how='left'
        )
        recent_data.rename(columns={
            'ds': 'Date',
            'y': 'Actual Price',
            'yhat': 'Predicted Price',
            'yhat_lower': 'Lower Bound',
            'yhat_upper': 'Upper Bound'
        }, inplace=True)
        
        # Format as currency
        for col in ['Actual Price', 'Predicted Price', 'Lower Bound', 'Upper Bound']:
            if col in recent_data.columns:
                recent_data[col] = recent_data[col].map('${:,.2f}'.format)
        
        st.dataframe(recent_data, use_container_width=True)
    except Exception as e:
        st.error(f"⚠️ Forecasting error: {e}")

# Add disclaimer
st.caption("""
*Disclaimer*: This application is for educational purposes only. Stock market predictions are inherently uncertain, 
and this tool should not be used for financial decisions. Past performance is not indicative of future results.
""")
