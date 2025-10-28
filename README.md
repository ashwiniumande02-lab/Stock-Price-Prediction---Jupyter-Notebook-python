🧠 Project Title:
Stock Price Prediction using LSTM (Jupyter Notebook)

📝 Description:
This project predicts future stock prices using historical market data and a Long Short-Term Memory (LSTM) neural network. Built in a Jupyter Notebook environment, it demonstrates the end-to-end workflow of a time series forecasting problem — from data collection to model training and visualization.
The notebook uses Yahoo Finance (yfinance) to fetch stock data, performs feature engineering (moving averages, RSI, volatility), scales the data using MinMaxScaler, and trains an LSTM model using TensorFlow/Keras. The model’s performance is evaluated by comparing predicted and actual prices, with visual plots showcasing how well the model learns temporal trends in stock movements.

⚙️ Tech Stack:
Python, Jupyter Notebook
TensorFlow / Keras – for LSTM model building
Pandas, NumPy, Scikit-learn – for data processing and scaling
Matplotlib – for result visualization
YFinance – for fetching real stock market data

🎯 Goal:
To forecast stock price trends using deep learning and visualize prediction accuracy through time-series plots.

💡 Key Highlights:
End-to-end LSTM implementation for stock price prediction
Data preprocessing, feature engineering, and scaling
Train/test split for chronological time-series validation
Visual comparison of actual vs predicted prices
Easily customizable for any stock ticker and time period


# Stock Price Prediction using LSTM (Notebook-style)
callbacks = [
EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss'),
ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss'),
ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, monitor='val_loss')
]


history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)


model.save(os.path.join(MODEL_DIR, f'{ticker}_final.h5'))
with open(os.path.join(MODEL_DIR, f'{ticker}_scaler.pkl'), 'wb') as f:
pickle.dump(scaler, f)


pred_scaled = model.predict(X_test)


def inverse_transform_target(scaler, scaled_vals):
dummy = np.zeros((len(scaled_vals), len(feature_cols)))
dummy[:, 0] = scaled_vals[:, 0]
return scaler.inverse_transform(dummy)[:, 0]


y_test_inv = inverse_transform_target(scaler, y_test.reshape(-1, 1))
pred_inv = inverse_transform_target(scaler, pred_scaled)


dates = scaled_df.index[SEQ_LEN + split_idx: SEQ_LEN + split_idx + len(y_test_inv)]
results = pd.DataFrame({'Date': dates, 'Actual': y_test_inv, 'Predicted': pred_inv}).set_index('Date')


mse = np.mean((results['Actual'] - results['Predicted'])**2)
mae = np.mean(np.abs(results['Actual'] - results['Predicted']))
print(f'Test MSE: {mse:.4f}, Test MAE: {mae:.4f}')


return model, scaler, results, history


# Cell 9: Plot helper


def plot_results(results, ticker=TICKER):
plt.figure(figsize=(12,6))
plt.plot(results.index, results['Actual'], label='Actual')
plt.plot(results.index, results['Predicted'], label='Predicted')
plt.title(f'{ticker} - Actual vs Predicted')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()


# Cell 10: Run training (uncomment to run)
# model, scaler, results, history = train_pipeline()
# plot_results(results)
# results.to_csv(os.path.join(MODEL_DIR, f'{TICKER}_predictions.csv'))


# Cell 11: Suggestions for next cells / improvements
# - Add walk-forward cross-validation
# - Try different targets (next-day return, direction instead of price)
# - Add features: technical, on-chain, news sentiment, fundamentals
# - Implement a backtest using the predictions to simulate trades
# - Hyperparameter tuning using KerasTuner or sklearn's RandomizedSearchCV
