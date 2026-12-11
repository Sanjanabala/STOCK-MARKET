
# Stock Price Trend Predictor using LSTM

## Overview

A Python-based deep learning application that uses a pretrained
Long Short-Term Memory (LSTM) model to estimate stock closing
prices from historical market data.

The application provides an interactive Streamlit interface for
visualizing historical prices, model predictions, and price trends.

## Features

- Historical stock data retrieval using Yahoo Finance
- Data preprocessing and feature engineering
- 7-day and 14-day moving averages
- Feature scaling and normalization
- LSTM-based time-series prediction using 60 trading observations
- Actual vs predicted price visualization
- Model evaluation using MSE and RMSE
- Next-session closing price estimation
- Interactive Streamlit dashboard

## Technologies Used

- Python
- TensorFlow and Keras
- Pandas
- NumPy
- Scikit-learn
- yFinance
- Matplotlib
- Streamlit
- Joblib

## Project Structure

    STOCK-MARKET/
    ├── app_aapl_tsla.py
    ├── stock_lstm_aapl_tsla_final.keras
    ├── feat_scaler.save
    ├── target_scaler.save
    ├── requirements.txt
    └── README.md

## How It Works

1. Retrieve historical stock market data.
2. Clean the data and calculate additional features.
3. Transform features using saved scalers.
4. Generate sequences of 60 trading observations.
5. Pass the sequences to the pretrained LSTM model.
6. Convert predicted values back to their original scale.
7. Display predictions, evaluation metrics, and visualizations.

## Installation and Execution

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app_aapl_tsla.py

## Limitations

The pretrained model is intended for Apple (AAPL) and Tesla
(TSLA) stock data. Performance on other stocks is not validated.

This project is developed for academic and educational purposes
and is not intended for financial decision-making.

## Team

Market Forecasters
