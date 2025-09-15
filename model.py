import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dropout, Dense
import matplotlib.pyplot as plt

# Download stock data (you can replace with any ticker like 'RELIANCE.NS' for Indian stock)
stock_symbol = "AAPL"
data = yf.download(stock_symbol, start="2015-01-01", end="2023-01-01")

# Use closing prices
data = data[['Close']]

# Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Prepare training data (60 days → next day)
X_train, y_train = [], []
for i in range(60, len(scaled_data)):
    X_train.append(scaled_data[i-60:i, 0])
    y_train.append(scaled_data[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)

# Reshape for CNN+LSTM [samples, timesteps, features]
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# ----------------- CNN + LSTM MODEL -----------------
model = Sequential([
    Input(shape=(X_train.shape[1], 1)),

    # CNN for local pattern extraction
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    MaxPooling1D(pool_size=2),

    # LSTM for sequence learning
    LSTM(50, return_sequences=False),
    Dropout(0.2),

    # Fully connected layers
    Dense(25, activation='relu'),
    Dense(1)  # Output: next-day price
])

# Compile model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train model
history = model.fit(X_train, y_train, batch_size=32, epochs=10)

# Save model
model.save("cnn_lstm_model.keras")

print("✅ Model trained and saved as cnn_lstm_model.keras")

# ----------------- Visualization -----------------
plt.plot(history.history['loss'], label='Training Loss')
plt.title("Training Loss (CNN-LSTM)")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()
