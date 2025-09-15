from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Length, Email, EqualTo
from werkzeug.security import generate_password_hash, check_password_hash
import yfinance as yf
import numpy as np
import json
import os
import csv
import re
from sklearn.preprocessing import MinMaxScaler
import math
import pandas as pd
from tensorflow.keras.models import load_model
from datetime import timedelta

app = Flask(__name__)

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['REMEMBER_COOKIE_DURATION'] = timedelta(days=30)
app.config['REMEMBER_COOKIE_HTTPONLY'] = True
app.config['REMEMBER_COOKIE_SAMESITE'] = 'Lax'
app.config['REMEMBER_COOKIE_SECURE'] = False  # Set True when serving over HTTPS

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'info'

# User model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# Forms
class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember_me = BooleanField('Remember Me')
    submit = SubmitField('Sign In')

class RegisterForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=4, max=20)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    password2 = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Register')

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Utility to extract tickers from large CSVs robustly
SYMBOL_HEADER_PATTERNS = [
    re.compile(r"symbol", re.I),
    re.compile(r"ticker", re.I),
    re.compile(r"nse.*symbol", re.I),
    re.compile(r"nse.*code", re.I),
    re.compile(r"code$", re.I),
]

TICKER_CLEAN_RE = re.compile(r"[^A-Z0-9\-.]")

def extract_tickers_from_csv(file_path: str) -> list:
    tickers: set[str] = set()
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            header = [h.strip() for h in header]

            # Find candidate symbol columns
            candidate_indexes: list[int] = []
            for idx, name in enumerate(header):
                for pat in SYMBOL_HEADER_PATTERNS:
                    if pat.search(name or ""):
                        candidate_indexes.append(idx)
                        break
            # If none matched, default to first column
            if not candidate_indexes and header:
                candidate_indexes = [0]

            for row in reader:
                for idx in candidate_indexes:
                    if idx >= len(row):
                        continue
                    raw = (row[idx] or "").strip().upper()
                    if not raw:
                        continue
                    # Clean unexpected chars
                    cleaned = TICKER_CLEAN_RE.sub("", raw)
                    if not cleaned:
                        continue
                    # Map .BSE -> .BO; append .NS if no suffix
                    if cleaned.endswith(".BSE"):
                        cleaned = cleaned[:-4] + ".BO"
                    if not (cleaned.endswith(".NS") or cleaned.endswith(".BO")):
                        cleaned = cleaned + ".NS"
                    # Simple sanity checks
                    if len(cleaned) > 20 or len(cleaned) < 3:
                        continue
                    tickers.add(cleaned)
    except Exception:
        # If anything goes wrong, return what we have
        pass
    return sorted(tickers)


# Load Indian tickers once at startup for fast filtering
base_tickers: list[str] = []
try:
    with open("indian_tickers.json", "r") as _f:
        base_tickers = json.load(_f) or []
except Exception:
    base_tickers = []

# Merge tickers from CSV files if present
csv_sources = [
    "stocks_df.csv",
    "nse_indexes.csv",
    "indexes_df.csv",
]
merged_set: set[str] = set(base_tickers)
for csv_path in csv_sources:
    for t in extract_tickers_from_csv(csv_path):
        merged_set.add(t)

INDIAN_TICKERS = sorted(merged_set)

# Persist merged list back to JSON for faster subsequent startups
try:
    with open("indian_tickers.json", "w", encoding="utf-8") as out_f:
        json.dump(INDIAN_TICKERS, out_f, ensure_ascii=False, indent=2)
except Exception:
    # Non-fatal: continue even if we cannot write the file
    pass

# Load both models
lstm_model = load_model("model.h5")            # Your LSTM-only model
cnn_lstm_model = load_model("cnn_lstm_model.keras")  # CNN-LSTM hybrid model

# Authentication routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user and user.check_password(form.password.data):
            login_user(user, remember=form.remember_me.data)
            flash('Login successful!', 'success')
            next_page = request.args.get('next')
            return redirect(next_page) if next_page else redirect(url_for('index'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html', form=form)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    form = RegisterForm()
    if form.validate_on_submit():
        # Check if user already exists
        if User.query.filter_by(username=form.username.data).first():
            flash('Username already exists', 'error')
            return render_template('register.html', form=form)
        
        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered', 'error')
            return render_template('register.html', form=form)
        
        # Create new user
        user = User(username=form.username.data, email=form.email.data)
        user.set_password(form.password.data)
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/tickers")
def get_tickers():
    query = (request.args.get("q") or "").upper().strip()
    if not query:
        # Return a small popular subset when no query provided
        popular = [
            "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
            "ITC.NS", "SBIN.NS", "LT.NS", "TATAMOTORS.NS", "TATASTEEL.NS"
        ]
        return jsonify(popular)

    # Filter tickers by startswith; fall back to substring if results are few
    startswith_matches = [t for t in INDIAN_TICKERS if t.startswith(query)]
    results = startswith_matches
    if len(results) < 10:
        substring_matches = [t for t in INDIAN_TICKERS if query in t]
        # Merge while preserving order and uniqueness
        seen = set(startswith_matches)
        for t in substring_matches:
            if t not in seen:
                results.append(t)
                seen.add(t)

    # Limit to avoid huge payloads
    return jsonify(results[:100])

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    stock_symbol = (request.form.get("stock") or "").strip().upper()
    model_choice = request.form.get("model")

    if not stock_symbol or not model_choice:
        return "No stock or model selected", 400

    # Normalize Indian ticker input
    # - Map .BSE -> .BO (yfinance uses .BO for BSE)
    # - If no suffix, try NSE (.NS) first, then BSE (.BO)
    candidates = []
    if stock_symbol.endswith(".BSE"):
        candidates = [stock_symbol[:-4] + ".BO"]
    elif stock_symbol.endswith(".NS") or stock_symbol.endswith(".BO"):
        candidates = [stock_symbol]
    elif "." in stock_symbol:
        # Some other suffix provided; use as-is
        candidates = [stock_symbol]
    else:
        candidates = [stock_symbol + ".NS", stock_symbol + ".BO"]

    data = None
    chosen_symbol = None
    for candidate in candidates:
        df = yf.download(candidate, period="2y")
        if not df.empty:
            data = df
            chosen_symbol = candidate
            break

    if data is None or data.empty:
        return f"No data found for {stock_symbol}", 400

    # Keep full OHLCV for stats/indicators
    ohlcv = data.copy()

    # Prepare scaler on Close only
    close_values = ohlcv[['Close']]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_values)

    # Prepare input for prediction
    X_test = []
    X_test.append(scaled_data[-60:, 0])
    X_test = np.array(X_test)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    # Pick the model
    if model_choice == "lstm":
        predicted_price = lstm_model.predict(X_test)
    else:
        predicted_price = cnn_lstm_model.predict(X_test)

    predicted_price = scaler.inverse_transform(predicted_price)

    # Prepare chart data
    # Compute indicators
    close_series = ohlcv['Close']
    sma20 = close_series.rolling(window=20).mean()
    sma50 = close_series.rolling(window=50).mean()
    sma200 = close_series.rolling(window=200).mean()

    # RSI (14) using Wilder's method
    delta = close_series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    roll_up = gain.ewm(alpha=1/14, adjust=False).mean()
    roll_down = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))

    # Limit chart window
    window = 60
    dates = ohlcv.index[-window:].strftime("%Y-%m-%d").tolist()
    prices = close_series[-window:].values.flatten().tolist()
    sma20_list = [None if math.isnan(x) else float(x) for x in sma20[-window:].values]
    sma50_list = [None if math.isnan(x) else float(x) for x in sma50[-window:].values]
    sma200_list = [None if math.isnan(x) else float(x) for x in sma200[-window:].values]
    rsi_list = [None if (pd.isna(x)) else float(x) for x in rsi[-window:].values]
    volumes_list = []
    if 'Volume' in ohlcv.columns:
        for v in ohlcv['Volume'][-window:].values.tolist():
            try:
                volumes_list.append(int(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else None)
            except Exception:
                volumes_list.append(None)

    # Stats
    last_row = ohlcv.iloc[-1]
    prev_close = float(ohlcv['Close'].iloc[-2]) if len(ohlcv) > 1 else float(last_row['Close'])
    last_close = float(last_row['Close'])
    change_pct = 0.0
    if prev_close is not None and not np.isnan(prev_close) and prev_close != 0.0:
        change_pct = (last_close - prev_close) / prev_close * 100.0
    last_open = float(last_row['Open']) if 'Open' in ohlcv.columns else None
    last_high = float(last_row['High']) if 'High' in ohlcv.columns else None
    last_low = float(last_row['Low']) if 'Low' in ohlcv.columns else None
    # Handle Volume robustly (avoid boolean ops on Series)
    last_volume = None
    if 'Volume' in ohlcv.columns:
        vol_val = last_row.get('Volume')
        # Convert to scalar if it's a numpy/pandas 0-d object
        try:
            vol_scalar = vol_val.item() if hasattr(vol_val, 'item') else vol_val
        except Exception:
            vol_scalar = vol_val
        if vol_scalar is not None and pd.notna(vol_scalar):
            try:
                last_volume = int(float(vol_scalar))
            except Exception:
                last_volume = None

    range_52w_high = float(ohlcv['High'].tail(252).max()) if 'High' in ohlcv.columns else None
    range_52w_low = float(ohlcv['Low'].tail(252).min()) if 'Low' in ohlcv.columns else None

    # Fundamentals and corporate actions
    def format_market_cap(market_cap):
        """Convert market cap to crores format"""
        if market_cap is None or market_cap == 0:
            return 'N/A'
        try:
            # Convert to crores (divide by 10^7)
            crores = market_cap / 10000000
            if crores >= 1000:
                # If more than 1000 crores, show in thousands of crores
                return f"{crores/1000:.1f}K Cr"
            else:
                return f"{crores:.1f} Cr"
        except (TypeError, ValueError):
            return 'N/A'

    fundamentals = {}
    earnings_date = None
    calendar_url = f"https://finance.yahoo.com/quote/{chosen_symbol or stock_symbol}/calendar"
    recent_dividends = []
    recent_splits = []

    try:
        ticker = yf.Ticker(chosen_symbol or stock_symbol)
        
        # Try to get info directly first
        info = None
        try:
            info = ticker.get_info()
        except Exception:
            try:
                info = getattr(ticker, 'info', None)
            except Exception:
                pass
        
        # Extract fundamentals from info
        if isinstance(info, dict) and info:
            # Debug: Print available keys (remove in production)
            # print(f"Available keys: {list(info.keys())}")
            
            market_cap_raw = info.get('marketCap') or info.get('market_cap') or info.get('totalAssets')
            pe_ratio = info.get('trailingPE') or info.get('forwardPE') or info.get('peRatio') or info.get('priceToEarnings')
            eps_value = info.get('epsTrailingTwelveMonths') or info.get('trailingEps') or info.get('eps') or info.get('earningsPerShare')
            dividend_yield = info.get('dividendYield') or info.get('dividend_yield') or info.get('yield')
            currency = info.get('currency') or info.get('currencyCode') or info.get('currencySymbol')
            name = info.get('shortName') or info.get('longName') or info.get('name') or info.get('displayName')
            sector = info.get('sector') or info.get('businessSummary')
            industry = info.get('industry') or info.get('category')
            
            # Clean up values
            def clean_value(val):
                if val is None or val == 'N/A' or val == '' or val == '-':
                    return None
                try:
                    # Try to convert to float if it's a number
                    if isinstance(val, (int, float)):
                        return val
                    if isinstance(val, str) and val.replace('.', '').replace('-', '').isdigit():
                        return float(val)
                    return val
                except:
                    return val
            
            fundamentals = {
                'market_cap': format_market_cap(clean_value(market_cap_raw)),
                'pe': clean_value(pe_ratio),
                'eps': clean_value(eps_value),
                'dividend_yield': clean_value(dividend_yield),
                'currency': currency if currency and currency != 'N/A' else 'INR',
                'name': name if name and name != 'N/A' else None,
                'sector': sector if sector and sector != 'N/A' else None,
                'industry': industry if industry and industry != 'N/A' else None
            }
        else:
            # Fallback to fast_info if available
            try:
                fi = ticker.fast_info if hasattr(ticker, 'fast_info') else None
                if fi:
                    def _fi_get(k):
                        try:
                            return fi.get(k)
                        except Exception:
                            return getattr(fi, k, None)
                    
                    market_cap_raw = _fi_get('market_cap')
                    fundamentals = {
                        'market_cap': format_market_cap(market_cap_raw),
                        'pe': _fi_get('trailing_pe') or _fi_get('pe_ratio'),
                        'eps': _fi_get('eps_trailing_twelve_months') or _fi_get('eps_ttm'),
                        'dividend_yield': _fi_get('dividend_yield'),
                        'currency': _fi_get('currency') or 'INR',
                        'name': _fi_get('shortName') or _fi_get('longName')
                    }
            except Exception:
                pass

        # Calendar / earnings date (best-effort)
        try:
            cal = getattr(ticker, 'calendar', None)
            if cal is not None and not isinstance(cal, list):
                # yfinance may return DataFrame or dict
                try:
                    if hasattr(cal, 'loc'):
                        # DataFrame with 'Earnings Date'
                        if 'Earnings Date' in cal.index:
                            val = cal.loc['Earnings Date'].iloc[0]
                            earnings_date = str(val)
                    elif isinstance(cal, dict):
                        earnings_date = str(cal.get('Earnings Date'))
                except Exception:
                    pass
        except Exception:
            pass

        # Dividends and Splits
        try:
            div = ticker.dividends
            if div is not None and getattr(div, 'empty', True) is False:
                tail = div.tail(5)
                recent_dividends = [{ 'date': str(idx.date()), 'amount': float(val) } for idx, val in tail.items()]
        except Exception:
            pass
        try:
            sp = ticker.splits
            if sp is not None and getattr(sp, 'empty', True) is False:
                tail = sp.tail(5)
                recent_splits = [{ 'date': str(idx.date()), 'ratio': float(val) } for idx, val in tail.items()]
        except Exception:
            pass

    except Exception:
        # Swallow any yfinance errors; keep page functional
        pass

    return render_template(
        "result.html",
        stock=chosen_symbol or stock_symbol,
        predicted_price=round(float(predicted_price[0][0]), 2),
        dates=dates,
        prices=prices,
        volumes=volumes_list,
        sma20=sma20_list,
        sma50=sma50_list,
        sma200=sma200_list,
        rsi=rsi_list,
        ohlc={
            'open': last_open,
            'high': last_high,
            'low': last_low,
            'close': last_close,
            'prev_close': prev_close,
            'change_pct': change_pct,
            'volume': last_volume,
            'high_52w': range_52w_high,
            'low_52w': range_52w_low,
        },
        fundamentals=fundamentals,
        earnings_date=earnings_date,
        calendar_url=calendar_url,
        dividends=recent_dividends,
        splits=recent_splits,
        model_choice=model_choice.upper()
    )

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
