# 📈 Stock Prediction Web App

A powerful AI-driven stock price prediction web application built with Flask, featuring LSTM and CNN-LSTM neural networks for accurate market analysis.

## ✨ Features

- **🤖 AI-Powered Predictions**: Uses LSTM and CNN-LSTM hybrid models for stock price forecasting
- **📊 Real-time Data**: Fetches live stock data from Yahoo Finance
- **📈 Technical Analysis**: Displays SMA, EMA, RSI indicators and price charts
- **💼 Fundamental Analysis**: Shows P/E ratio, market cap, earnings data
- **🔐 User Authentication**: Secure login and registration system
- **📱 Responsive Design**: Works seamlessly on desktop and mobile devices
- **📚 Educational Content**: Comprehensive terminology section explaining financial concepts

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/stock_web_app.git
   cd stock_web_app
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download model files**
   - Download the pre-trained models and place them in the project root:
     - `model.h5` (LSTM model)
     - `cnn_lstm_model.keras` (CNN-LSTM model)
   - These files are large and not included in the repository

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open your browser**
   Navigate to `http://localhost:5000`

## 🏗️ Project Structure

```
stock_web_app/
├── app.py                 # Main Flask application
├── model.py              # Model training script
├── setup_db.py           # Database setup
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore file
├── README.md            # Project documentation
├── templates/           # HTML templates
│   ├── index.html       # Main page with terminology
│   ├── login.html       # Login page
│   ├── register.html    # Registration page
│   └── result.html      # Prediction results page
├── instance/            # Database files
└── static/             # Static files (if any)
```

## 🧠 AI Models

### LSTM (Long Short-Term Memory)
- **Purpose**: Captures long-term dependencies in time series data
- **Use Case**: Stock price prediction based on historical patterns
- **Input**: 60 days of historical closing prices
- **Output**: Next day price prediction

### CNN-LSTM Hybrid
- **Purpose**: Combines pattern recognition with sequence learning
- **Use Case**: More accurate predictions by detecting local patterns
- **Architecture**: CNN layers for feature extraction + LSTM for sequence modeling

## 📊 Technical Indicators

- **SMA (Simple Moving Average)**: 20, 50, 200-day averages
- **EMA (Exponential Moving Average)**: Weighted moving averages
- **RSI (Relative Strength Index)**: Momentum oscillator (0-100)
- **Volume Analysis**: Trading volume patterns
- **Support & Resistance**: Key price levels

## 🔧 Configuration

### Environment Variables
Create a `.env` file in the project root:
```env
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///users.db
```

### Model Training
To train your own models:
```bash
python model.py
```

## 📱 Usage

1. **Register/Login**: Create an account or sign in
2. **Select Stock**: Enter an Indian stock ticker (e.g., RELIANCE.NS, TCS.NS)
3. **Choose Model**: Select between LSTM or CNN-LSTM
4. **Get Prediction**: View predicted price with technical analysis
5. **Learn**: Explore the terminology section for financial education

## 🌐 Supported Markets

- **NSE (National Stock Exchange)**: Indian stocks with `.NS` suffix
- **BSE (Bombay Stock Exchange)**: Indian stocks with `.BO` suffix
- **Popular Tickers**: RELIANCE, TCS, HDFCBANK, ICICIBANK, INFY, etc.

## 🛠️ Technologies Used

- **Backend**: Flask, SQLAlchemy, Flask-Login
- **AI/ML**: TensorFlow, Keras, scikit-learn
- **Data**: yfinance, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript
- **Database**: SQLite
- **Charts**: Chart.js (for visualization)

## 📈 Features in Detail

### Real-time Data
- Fetches live stock data from Yahoo Finance
- Supports both NSE and BSE markets
- 2-year historical data for analysis

### Technical Analysis
- Multiple moving averages (SMA 20, 50, 200)
- RSI momentum indicator
- Volume analysis
- 52-week high/low ranges

### Fundamental Analysis
- P/E ratio analysis
- Market capitalization
- Earnings per share (EPS)
- Dividend yield information
- Sector and industry classification

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This application is for educational purposes only. Stock market investments carry risks, and past performance does not guarantee future results. Always consult with financial advisors before making investment decisions.

## 📞 Support

If you encounter any issues or have questions:
- Create an issue on GitHub
- Check the terminology section in the app for financial concepts
- Review the code documentation

## 🔮 Future Enhancements

- [ ] Real-time price alerts
- [ ] Portfolio management features
- [ ] More technical indicators (MACD, Bollinger Bands)
- [ ] Sentiment analysis integration
- [ ] Mobile app version
- [ ] Advanced charting capabilities

---

**Happy Trading! 📈🚀**

