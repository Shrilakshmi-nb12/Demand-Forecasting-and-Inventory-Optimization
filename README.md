**Demand Forecasting & Inventory Optimization System**

A Streamlit-based web application that forecasts product demand using historical sales data and provides actionable inventory optimization insights to support data-driven decision-making.

This project combines time-series analysis and deep learning models to help businesses reduce stockouts and overstock situations.

 Features
- Upload sales data (CSV / Excel)
- Demand forecasting using:
  - **SARIMA**
  - **CNN-LSTM**
- Interactive visualization of:
  - Historical demand
  - Forecasted demand
- Forecast evaluation using:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
- Inventory optimization calculations:
  - Safety Stock
  - Reorder Point (ROP)
  - Economic Order Quantity (EOQ)
- Download forecast and inventory reports (CSV & Excel)
- User authentication (Login / Sign Up)

 Tech Stack
- **Programming Language:** Python  
- **Framework:** Streamlit  
- **Data & ML:** Pandas, NumPy, Scikit-learn  
- **Time Series Modeling:** SARIMA (statsmodels, pmdarima)  
- **Deep Learning:** CNN-LSTM (TensorFlow / Keras)  
- **Visualization:** Plotly  
- **Database:** SQLite  

Dataset
- The application uses sample sales demand data for demonstration.
- Dataset must contain the following columns:
  - `Date`
  - `Demand Forecast`
- Date column should be in a valid datetime format.

How to Run the Project
```bash
git clone https://github.com/Shrilakshmi-nb12/Demand-Forecasting-and-Inventory-Optimization.git
cd Demand-Forecasting-and-Inventory-Optimization
