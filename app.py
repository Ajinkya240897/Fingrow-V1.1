"""
Fingrow v1.0 (clean restore)
- Intervals: 3-15 days, 1-3 months, 3-6 months, 1-3 years
- Inputs: Ticker (plain), FMP_API_KEY (optional)
- Resilient fetcher tries plain ticker, .NS, .BO, uses FMP fallback if key provided
- Fast Mode and Full Mode; descriptive recommendations and compact table
"""

import streamlit as st
st.set_page_config(page_title="Fingrow", layout="wide", page_icon="🌱")

import pandas as pd, numpy as np, math, requests, io, time
from datetime import datetime, timedelta
import yfinance as yf

# Optional sklearn
try:
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    SKLEARN = True
except Exception:
    SKLEARN = False

st.markdown("<h1 style='color:#0B3D91'>Fingrow — Smart Stock Signals</h1>", unsafe_allow_html=True)
st.markdown("Enter ticker (plain, e.g., TCS). Add FMP API key for fundamentals. Choose interval. Press **Run Prediction**.")

col1, col2, col3, col4 = st.columns([2,1,1,1])
with col1:
    ticker = st.text_input("Ticker (plain)", value="TCS")
with col2:
    interval = st.selectbox("Interval", ["3-15 days","1-3 months","3-6 months","1-3 years"])
with col3:
    fmp_key = st.text_input("FMP API Key (optional)", type="password")
with col4:
    fast_mode = st.checkbox("Fast Mode (quick)", value=True)

run = st.button("Run Prediction")
if not run:
    st.info("Provide inputs and press Run Prediction. Fast Mode gives quicker heuristics; full mode trains lightweight models for better accuracy.")
    st.stop()

HMAP = {"3-15 days":15, "1-3 months":63, "3-6 months":180, "1-3 years":365}
h_days = HMAP[interval]

TICKER_MAP = {"TCS":"TCS.NS","INFY":"INFY.NS","RELIANCE":"RELIANCE.NS","CDSL":"CDSL.NS","BHEL":"BHEL.NS"}

def parse_csv(txt):
    try:
        df = pd.read_csv(io.StringIO(txt), parse_dates=['Date']).set_index('Date')
        return df[['Open','High','Low','Close','Volume']].dropna()
    except Exception:
        return None

def fetch_fmp(sym, key):
    try:
        sym0 = sym.split('.')[0]
        to_date = datetime.now().date()
        from_date = to_date - timedelta(days=365*8)
        url = f"https://financialmodelingprep.com/api/v3/historical-price-full/{sym0}.NS?from={from_date}&to={to_date}&apikey={key}"
        r = requests.get(url, timeout=10)
        if r.status_code==200:
            j = r.json()
            if 'historical' in j and j['historical']:
                df = pd.DataFrame(j['historical'])
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date').sort_index()
                df = df.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})
                return df[['Open','High','Low','Close','Volume']].dropna()
    except Exception:
        return None
    return None

def fetch_prices(ticker_in, fmp_key=None):
    t = ticker_in.strip().upper()
    if t in TICKER_MAP:
        candidates = [TICKER_MAP[t]]
    else:
        candidates = [t] + ([t+".NS", t+".BO"] if '.' not in t else [])
    for sym in candidates:
        try:
            df = yf.download(sym, period="8y", interval="1d", progress=False, threads=False)
            if isinstance(df, pd.DataFrame) and len(df)>=60:
                return df[['Open','High','Low','Close','Volume']], sym, ""
        except Exception:
            pass
        try:
            tk = yf.Ticker(sym)
            hist = tk.history(period="8y", interval="1d", auto_adjust=False)
            if isinstance(hist, pd.DataFrame) and len(hist)>=60:
                return hist[['Open','High','Low','Close','Volume']], sym, ""
        except Exception:
            pass
        try:
            p1 = int(time.mktime(datetime(2000,1,1).timetuple()))
            p2 = int(time.mktime((datetime.now()+timedelta(days=1)).timetuple()))
            url = f"https://query1.finance.yahoo.com/v7/finance/download/{sym}?period1={p1}&period2={p2}&interval=1d&events=history&includeAdjustedClose=true"
            r = requests.get(url, timeout=10)
            if r.status_code==200 and "Date" in r.text:
                parsed = parse_csv(r.text)
                if parsed is not None and len(parsed)>=60:
                    return parsed, sym, ""
        except Exception:
            pass
    if fmp_key:
        df = fetch_fmp(t, fmp_key)
        if df is not None and len(df)>=60:
            return df, t+".NS", ""
    return None, None, "No data"

with st.spinner("Fetching price history..."):
    df, sym_used, debug = fetch_prices(ticker, fmp_key)
    if df is None:
        st.error("No sufficient market data available for this ticker. Try adding .NS or check ticker accuracy.")
        st.stop()

close = df['Close'].dropna()
current = float(close.iloc[-1])

returns = np.log(close/close.shift(1)).dropna()
momentum = float(max(0,min(100, (returns.tail(21).median() + 0.03)/0.06*50 + 50 )))
vol = float(returns.rolling(21).std().iloc[-1] if len(returns)>=21 else returns.std())

fund_score = 50.0
if fmp_key:
    try:
        s = (sym_used or ticker).split('.')[0]
        r = requests.get(f"https://financialmodelingprep.com/api/v3/profile/{s}?apikey={fmp_key}", timeout=8)
        if r.status_code==200:
            j = r.json()
            if isinstance(j, list) and j:
                prof = j[0]
                roe = float(prof.get('returnOnEquity') or 0)
                pe = float(prof.get('pe') or 0)
                de = float(prof.get('debtToEquity') or 0)
                roe_s = max(0,min(30,roe))/30.0
                pe_s = max(0,min(50,50-pe))/50.0
                de_s = max(0,min(2,2-de))/2.0
                fund_score = float(round((roe_s*0.35 + pe_s*0.25 + de_s*0.10 + 0.30*0.5) * 100,1))
    except Exception:
        fund_score = 50.0

def simple_gbm(S0, logret_series, days):
    try:
        mu = float(logret_series.median())
        return S0 * math.exp(mu * days)
    except:
        return S0

def linear_trend(close_series, days):
    try:
        x = np.arange(len(close_series)).reshape(-1,1)
        y = close_series.values.reshape(-1,1)
        coef, *_ = np.linalg.lstsq(np.hstack([x, np.ones_like(x)]), y, rcond=None)
        slope, intercept = float(coef[0][0]), float(coef[1][0])
        future_x = len(x) + days -1
        return float(slope*future_x + intercept)
    except:
        return None

if fast_mode:
    ema = close.ewm(span=12, adjust=False).mean().iloc[-1]
    gbm = simple_gbm(current, returns, h_days)
    pred = 0.45*ema + 0.55*gbm
    model_target = pred
else:
    preds = {}
    lin = linear_trend(close, h_days)
    if lin is not None: preds['linear']=lin
    gbm = simple_gbm(current, returns, h_days)
    preds['gbm'] = gbm
    try:
        if SKLEARN:
            feats = pd.DataFrame({'close':close}).assign(**{f'lag_{i}':close.shift(i) for i in [1,2,3,5,8]}).dropna()
            X = feats.drop(columns=['close']).values
            y = close.loc[feats.index].shift(-h_days).dropna().values
            if len(y)>100:
                from sklearn.linear_model import Ridge
                from sklearn.ensemble import RandomForestRegressor
                r = Ridge().fit(X[:len(y)], y.ravel())
                rf = RandomForestRegressor(n_estimators=80, max_depth=6).fit(X[:len(y)], y.ravel())
                p1 = float(r.predict(X[-1].reshape(1,-1))[0]); p2 = float(rf.predict(X[-1].reshape(1,-1))[0])
                preds['ridge']=p1; preds['rf']=p2
    except Exception:
        pass
    vals = np.array(list(preds.values()))
    model_target = float(np.mean(vals))

def quick_mape(close_series, days):
    try:
        mape_list=[]
        for i in range(252, len(close_series)-days, 14):
            train = close_series.iloc[i-252:i]
            S0 = float(close_series.iloc[i-1])
            p = simple_gbm(S0, np.log(train/train.shift(1)).dropna(), days)
            actual = float(close_series.iloc[i-1+days])
            mape_list.append(abs((actual-p)/actual))
        return np.nanmean(mape_list)*100 if mape_list else None
    except Exception:
        return None

sample_mape = quick_mape(close, h_days)
implied_return = (model_target/current -1)*100
agreement = 1.0 - (np.std([current, model_target])/(abs(np.mean([current, model_target]))+1e-9))
vol_pen = 1/(1+vol*8)
completeness = min(1.0, len(close)/252.0)
qc_factor = 0.6 if sample_mape is None else max(0.2, (100 - sample_mape)/100)
confidence = float(max(0.05, min(0.99, agreement * vol_pen * (0.55 + 0.45*(fund_score/100.0)) * completeness * qc_factor)))

buffer = 0.01 if confidence>0.65 else (0.02 if confidence>0.5 else 0.04)
suggested_buy = round(current*(1-buffer),2)
suggested_target = round(model_target,2)
suggested_stop = round(current*(1-0.08),2)
alloc = int(max(5, min(40, (confidence*50 + (fund_score/100)*50))))

c1,c2,c3,c4,c5,c6 = st.columns([1.3,1.3,1,1,1,1])
c1.metric("Current Price", f"₹{current:,.2f}")
c2.metric("Model Target", f"₹{model_target:,.2f}")
c3.metric("Implied Return", f"{implied_return:+.2f}%")
c4.metric("Confidence", f"{confidence:.2f}")
c5.metric("Fundamentals Score", f"{fund_score:.1f}/100")
c6.metric("Momentum (21d)", f"{momentum:.1f}/100")

st.markdown("## Recommendation (What to do)")
rec = []
if np.isnan(implied_return):
    rec.append("Unable to produce numeric target for this horizon. No action recommended.")
else:
    if confidence>=0.65 and fund_score>65 and implied_return>7:
        rec.append(f"STRONG BUY — Model predicts upside {implied_return:+.2f}%. BUY NEAR ₹{suggested_buy:,} — place stop-loss at ₹{suggested_stop:,}. TARGET ₹{suggested_target:,}. Suggested allocation ~{alloc}%. HOLD for {interval}.")
    elif implied_return>3 and confidence>0.55:
        rec.append(f"BUY — Modest upside {implied_return:+.2f}%. Consider BUY near ₹{suggested_buy:,}. TARGET ₹{suggested_target:,}.")
    elif implied_return>0 and confidence>0.45:
        rec.append(f"HOLD — Small upside {implied_return:+.2f}%. Consider HOLD; wait for confirmation before buying.")
    elif implied_return<-4 and confidence>0.55:
        rec.append(f"REDUCE / SELL — Predicted downside {implied_return:+.2f}%. Consider trimming or protecting position. Re-evaluate if price rises above ₹{suggested_target:,}.")
    else:
        rec.append(f"NEUTRAL / MONITOR — Mixed signals ({implied_return:+.2f}%). No action recommended until clearer signal appears.")
st.info("\n\n".join(rec))

table = {"Field":["Ticker Entered","Resolved Symbol","Current Price","Model Target","Implied Return (%)","Confidence","Fundamentals Score","Momentum(21d)","Suggested Buy","Suggested Target","Suggested Stop","Suggested Allocation (%)","Interval","Sampled MAPE (%)"],
         "Value":[ticker, sym_used or ticker, f"₹{current:,.2f}", f"₹{suggested_target:,.2f}", f"{implied_return:+.2f}%", f"{confidence:.2f}", f"{fund_score:.1f}", f"{momentum:.1f}", f"₹{suggested_buy:,.2f}", f"₹{suggested_target:,.2f}", f"₹{suggested_stop:,.2f}", f"{alloc}%", interval, f"{sample_mape:.2f}" if sample_mape is not None else "N/A"]}
st.table(pd.DataFrame(table).set_index("Field"))

st.markdown("---")
st.markdown("<small>Fingrow v1.0 — Built with Python, yfinance, Streamlit. Educational tool; not financial advice.</small>", unsafe_allow_html=True)
