import streamlit as st
import pandas as pd
import numpy as np
import io
import sqlite3
import hashlib

# --- Plotting Libraries ---
import plotly.graph_objects as go

from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import norm

# --- Set page config at the top level ---
st.set_page_config(layout="wide")

# --- Database Setup for User Authentication ---
# 'check_same_thread=False' is important for Streamlit and SQLite
conn = sqlite3.connect('user_data.db', check_same_thread=False)
c = conn.cursor()

def create_usertable():
    c.execute('CREATE TABLE IF NOT EXISTS userstable(email TEXT, password TEXT)')

def add_userdata(email, password):
    c.execute('INSERT INTO userstable(email, password) VALUES (?,?)', (email, password))
    conn.commit()

def login_user(email, password):
    c.execute('SELECT * FROM userstable WHERE email =? AND password = ?', (email, password))
    data = c.fetchall()
    return data

def make_hashes(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_hashes(password, hashed_text):
    if make_hashes(password) == hashed_text:
        return hashed_text
    return False

# --- Main Dashboard Function ---
def run_dashboard():
    st.title("📈 Interactive Demand Forecasting & Inventory Optimization")

    # --- SESSION STATE INITIALIZATION ---
    if 'forecast_run' not in st.session_state:
        st.session_state.forecast_run = False
    if 'forecast_result' not in st.session_state:
        st.session_state.forecast_result = None
    if 'model_choice' not in st.session_state:
        st.session_state.model_choice = "SARIMA"
    if 'lead_time_days' not in st.session_state:
        st.session_state.lead_time_days = 15
    if 'service_level_percent' not in st.session_state:
        st.session_state.service_level_percent = 95
    if 'ordering_cost' not in st.session_state:
        st.session_state.ordering_cost = 100
    if 'holding_cost' not in st.session_state:
        st.session_state.holding_cost = 10

    # --- Sidebar Controls ---
    st.sidebar.title("Demand Forecasting ")
    st.sidebar.header("📊 Configuration")
    st.sidebar.selectbox("select the option",["Option A", "Option B"])


    if st.sidebar.button("Logout"):
        st.session_state['logged_in'] = False
        st.rerun() # CORRECTED: Use st.rerun()

    uploaded_file = st.sidebar.file_uploader("Upload Your Data File", type=["csv", "xlsx"])
    months_to_forecast = st.sidebar.number_input("Months to Forecast", min_value=1, max_value=36, value=6)
    model_choice = st.sidebar.selectbox("Select Forecast Model", ["SARIMA", "CNN-LSTM"])

    if "last_uploaded_file" not in st.session_state:
        st.session_state.last_uploaded_file = None
    if uploaded_file is not None and uploaded_file.name != st.session_state.last_uploaded_file:
        st.session_state.forecast_run = False
        st.session_state.forecast_result = None
        st.session_state.last_uploaded_file = uploaded_file.name

    if st.sidebar.button("📈 Run Forecast & Optimize Inventory"):
        if uploaded_file is not None:
            st.session_state.forecast_run = True
            st.session_state.model_choice = model_choice
            st.session_state.forecast_result = None
        else:
            st.sidebar.error("Please upload a file first.")

    # --- Main Application Logic ---
    if uploaded_file is None:
        st.info("👋 Welcome! Please upload a data file and click 'Run Forecast' in the sidebar to begin.")
    else:
        try:
            @st.cache_data
            def process_data(file):
                file_ext = file.name.split(".")[-1]
                if file_ext == 'csv':
                    df = pd.read_csv(file)
                else:
                    df = pd.read_excel(file)
                df_processed = df.copy()
                df_processed['Date'] = pd.to_datetime(df_processed['Date'])
                df_processed.set_index('Date', inplace=True)
                monthly_demand_series = df_processed['Demand Forecast'].resample('ME').sum()
                return df, monthly_demand_series


            raw_df, monthly_demand = process_data(uploaded_file)
            st.subheader("📂 Raw Data Preview (First 5 Rows)")
            st.dataframe(raw_df.head())

        except Exception as e:
            st.error(f"Error processing the uploaded file: {e}")
            st.warning("Please ensure your file has 'Date' and 'Demand Forecast' columns.")
            st.stop()

        if st.session_state.forecast_run:
            total_months = len(monthly_demand)
            min_required_data = months_to_forecast + 12
            if total_months < min_required_data:
                st.error(
                    f"**Validation Error:** Your dataset has {total_months} months of data, but you need at least **{min_required_data}** months to reliably forecast for a period of {months_to_forecast} months.")
                st.warning("Please reduce the 'Months to Forecast' or upload a larger dataset.")
                st.stop()

            if st.session_state.forecast_result is None:
                with st.spinner(f"Training {st.session_state.model_choice} model and generating forecast..."):
                    train_data = monthly_demand.iloc[:-months_to_forecast]

                    if st.session_state.model_choice == "SARIMA":
                        model = auto_arima(train_data, seasonal=True, m=12, trace=False, suppress_warnings=True,
                                        error_action='ignore', stepwise=True)
                        forecast = model.predict(n_periods=months_to_forecast).values

                    elif st.session_state.model_choice == "CNN-LSTM":
                        data = monthly_demand.values.reshape(-1, 1)
                        scaler = MinMaxScaler().fit(data)
                        scaled_data = scaler.transform(data)
                        n_steps_in = 12


                        def split_sequences(seq, n_steps_in, n_steps_out):
                            X, y = [], []
                            for i in range(len(seq) - n_steps_in - n_steps_out + 1):
                                X.append(seq[i:i + n_steps_in])
                                y.append(seq[i + n_steps_in:i + n_steps_in + n_steps_out])
                            return np.array(X), np.array(y).reshape(-1, n_steps_out)


                        X, y = split_sequences(scaled_data, n_steps_in, months_to_forecast)
                        X = X.reshape((X.shape[0], X.shape[1], 1))
                        model = Sequential(
                            [Conv1D(64, 2, activation='relu', input_shape=(n_steps_in, 1)), MaxPooling1D(pool_size=2),
                            Flatten(), Dense(50, activation='relu'), Dense(months_to_forecast)])
                        model.compile(optimizer='adam', loss='mse')
                        model.fit(X, y, epochs=200, verbose=0)
                        last_input = scaled_data[-n_steps_in:].reshape((1, n_steps_in, 1))
                        prediction_scaled = model.predict(last_input)[0]
                        forecast = scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).flatten()

                    st.session_state.forecast_result = forecast
                    st.session_state.forecast_index = pd.date_range(start=monthly_demand.index[-1] + pd.offsets.MonthEnd(),
                                                                    periods=months_to_forecast, freq='ME')
                    st.session_state.actual_for_eval = monthly_demand.iloc[-months_to_forecast:]
                    st.success("✅ Forecast Complete!")

            st.header("Results")

            st.subheader("🔢 Interactive Forecast vs. Historical Data")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=monthly_demand.index, y=monthly_demand.values, mode='lines', name='Historical Demand',
                        line=dict(color='blue')))
            fig.add_trace(
                go.Scatter(x=st.session_state.forecast_index, y=st.session_state.forecast_result, mode='lines+markers',
                        name='Forecasted Demand', line=dict(color='red', dash='dash')))

            fig.update_layout(
                title_text=f"{st.session_state.model_choice} Forecast",
                xaxis_title="Date",
                yaxis_title="Demand",
                legend_title="Legend",
                hovermode="x unified",
                plot_bgcolor='white',
                xaxis=dict(
                    showline=True, linewidth=1, linecolor='black', mirror=True,
                    showgrid=True, gridwidth=1, gridcolor='lightgray'
                ),
                yaxis=dict(
                    showline=True, linewidth=1, linecolor='black', mirror=True,
                    showgrid=True, gridwidth=1, gridcolor='lightgray'
                )
            )
            fig.update_traces(hovertemplate='<b>Demand</b>: %{y:,.0f}<extra></extra>')
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("📊 Forecast Evaluation")
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                mae = mean_absolute_error(st.session_state.actual_for_eval, st.session_state.forecast_result)
                st.metric(label="Mean Absolute Error (MAE)", value=f"{mae:.2f}")
            with metric_col2:
                rmse = np.sqrt(mean_squared_error(st.session_state.actual_for_eval, st.session_state.forecast_result))
                st.metric(label="Root Mean Squared Error (RMSE)", value=f"{rmse:.2f}")

            st.subheader("📥 Download Forecast")
            forecast_df = pd.DataFrame({"Date": st.session_state.forecast_index.strftime('%Y-%m-%d'),
                                        "Forecasted_Demand": st.session_state.forecast_result.astype(int)})
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                forecast_df.to_excel(writer, index=False, sheet_name='Forecast')
            excel_data = output.getvalue()
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button("Download CSV", forecast_df.to_csv(index=False).encode('utf-8'), "forecast_output.csv",
                                "text/csv", use_container_width=True)
            with dl_col2:
                st.download_button("Download Excel", excel_data, "forecast_output.xlsx",
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True)

            st.divider()

            st.subheader("📦 Inventory Optimization")
            with st.expander("Configure Inventory Parameters", expanded=True):
                st.number_input("Lead Time (in days)", min_value=1, key='lead_time_days')
                st.slider("Service Level (%)", min_value=80, max_value=99, key='service_level_percent')
                st.number_input("Ordering Cost (₹ per order)", min_value=0, step=10, key='ordering_cost')
                st.number_input("Annual Holding Cost per Unit (₹)", min_value=0.01, step=1.0, key='holding_cost')
                st.text_input("message",value='thank you')
            service_level = st.session_state.service_level_percent / 100
            z_score = norm.ppf(service_level)
            forecast_demand = st.session_state.forecast_result
            avg_daily_demand = np.mean(forecast_demand) / 30.44
            std_dev_daily_demand = np.std(forecast_demand) / np.sqrt(30.44)
            safety_stock = z_score * std_dev_daily_demand * np.sqrt(st.session_state.lead_time_days)
            rop = (avg_daily_demand * st.session_state.lead_time_days) + safety_stock
            annual_demand = np.sum(forecast_demand) * (12 / len(forecast_demand))
            eoq = np.sqrt((2 * annual_demand * st.session_state.ordering_cost) / st.session_state.holding_cost) if st.session_state.holding_cost > 0 else 0
            st.markdown("### 📊 Calculated Inventory Metrics")
            inv_col1, inv_col2, inv_col3 = st.columns(3)
            inv_col1.metric("Safety Stock", f"{round(safety_stock)} units")
            inv_col2.metric("Reorder Point (ROP)", f"{round(rop)} units")
            inv_col3.metric("Economic Order Qty (EOQ)", f"{round(eoq)} units")
            st.markdown("##### 📥 Download Inventory Metrics")
            inventory_df = pd.DataFrame(
                [{"Safety_Stock": round(safety_stock), "Reorder_Point": round(rop), "Economic_Order_Quantity": round(eoq)}])
            inv_output = io.BytesIO()
            with pd.ExcelWriter(inv_output, engine='openpyxl') as writer:
                inventory_df.to_excel(writer, index=False, sheet_name='Inventory_Metrics')
            inv_excel_data = inv_output.getvalue()
            inv_dl_col1, inv_dl_col2 = st.columns(2)
            with inv_dl_col1:
                st.download_button("Download CSV", inventory_df.to_csv(index=False).encode('utf-8'),
                                "inventory_metrics.csv", "text/csv", use_container_width=True, key="inv_csv")
            with inv_dl_col2:
                st.download_button("Download Excel", inv_excel_data, "inventory_metrics.xlsx",
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True, key="inv_excel")

# --- Authentication and Main App Logic ---
def main():
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False

    if not st.session_state['logged_in']:
        st.title("Welcome to the Demand Forecasting App")
        choice = st.sidebar.selectbox("Login/Signup", ["Login", "Sign Up"])

        if choice == "Login":
            st.subheader("Login")
            email = st.text_input("Email")
            password = st.text_input("Password", type='password')
            if st.button("Login"):
                create_usertable()
                hashed_pswd = make_hashes(password)
                result = login_user(email, check_hashes(password, hashed_pswd))
                if result:
                    st.session_state['logged_in'] = True
                    st.success(f"Logged In as {email}")
                    st.rerun() # CORRECTED: Use st.rerun()
                else:
                    st.warning("Incorrect Email/Password")

        elif choice == "Sign Up":
            st.subheader("Create a New Account")
            new_email = st.text_input("Email")
            new_password = st.text_input("Password", type='password')
            confirm_password = st.text_input("Confirm Password", type='password')
            if new_password == confirm_password:
                if st.button("Signup"):
                    create_usertable()
                    add_userdata(new_email, make_hashes(new_password))
                    st.success("You have successfully created an account")
                    st.info("Go to Login Menu to login")
            else:
                st.warning("Passwords do not match")
    else:
        run_dashboard()

if __name__ == '__main__':
    main()
