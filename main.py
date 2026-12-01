import datetime
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import yfinance as yf

warnings.filterwarnings("ignore")

def download_clean_data(ticker, period):
    df = yf.download(ticker, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def compute_rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def run_backtest_for_ticker(ticker, period_data="10y", target_threshold=0.005, top_entry_percent=25):
    fx_ticker = "USDJPY=X"
    index_ticker = "^N225"
    us_ticker = "^GSPC"

    try:
        stock_data = download_clean_data(ticker, period_data)
        if stock_data.empty or len(stock_data) < 500:
            print(f"[{ticker}] データが不足しているためスキップします。")
            return None

        fx_data = download_clean_data(fx_ticker, period_data)
        index_data = download_clean_data(index_ticker, period_data)
        us_data = download_clean_data(us_ticker, period_data)

        data = pd.DataFrame(index=stock_data.index)
        data["Open"] = stock_data["Open"]
        data["High"] = stock_data["High"]
        data["Low"] = stock_data["Low"]
        data["Close"] = stock_data["Close"]
        data["Volume"] = stock_data["Volume"]

        data["FX_Close"] = fx_data["Close"].reindex(data.index).ffill()
        data["Index_Close"] = index_data["Close"].reindex(data.index).ffill()
        data["US_Close"] = us_data["Close"].reindex(data.index).ffill()

        data = data.dropna()

        # 特徴量エンジニアリング
        data["Return_1d"] = data["Close"].pct_change(1)
        data["Return_2d"] = data["Close"].pct_change(2)
        data["Return_3d"] = data["Close"].pct_change(3)
        data["Return_5d"] = data["Close"].pct_change(5)

        data["Intraday_Return"] = (data["Close"] - data["Open"]) / data["Open"]
        data["High_Low_Range"] = (data["High"] - data["Low"]) / data["Close"]
        data["Volatility_5d"] = data["Return_1d"].rolling(5).std()
        data["Volatility_20d"] = data["Return_1d"].rolling(20).std()

        ma5 = data["Close"].rolling(5).mean()
        ma25 = data["Close"].rolling(25).mean()
        ma75 = data["Close"].rolling(75).mean()
        data["MA5_Diff"] = (data["Close"] - ma5) / ma5
        data["MA25_Diff"] = (data["Close"] - ma25) / ma25
        data["MA75_Diff"] = (data["Close"] - ma75) / ma75

        data["RSI_14"] = compute_rsi(data["Close"], 14)
        ema12 = data["Close"].ewm(span=12, adjust=False).mean()
        ema26 = data["Close"].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        data["MACD_Hist_Ratio"] = (macd - macd_signal) / data["Close"]

        ma20 = data["Close"].rolling(20).mean()
        std20 = data["Close"].rolling(20).std()
        bb_upper = ma20 + (std20 * 2)
        bb_lower = ma20 - (std20 * 2)
        data["BB_Width"] = (bb_upper - bb_lower) / ma20
        data["BB_Position"] = (data["Close"] - bb_lower) / (bb_upper - bb_lower)

        vol_ma5 = data["Volume"].rolling(5).mean()
        data["Volume_Ratio_MA5"] = data["Volume"] / vol_ma5.replace(0, np.nan)

        data["FX_Return_1d"] = data["FX_Close"].pct_change(1)
        fx_ma5 = data["FX_Close"].rolling(5).mean()
        data["FX_MA5_Diff"] = (data["FX_Close"] - fx_ma5) / fx_ma5

        data["Index_Return_1d"] = data["Index_Close"].pct_change(1)
        index_ma5 = data["Index_Close"].rolling(5).mean()
        data["Index_MA5_Diff"] = (data["Index_Close"] - index_ma5) / index_ma5

        data["Relative_Strength_Index"] = data["Return_1d"] - data["Index_Return_1d"]

        data["US_Return_1d"] = data["US_Close"].pct_change(1)
        us_ma5 = data["US_Close"].rolling(5).mean()
        data["US_MA5_Diff"] = (data["US_Close"] - us_ma5) / us_ma5

        data["DayOfWeek"] = data.index.dayofweek
        data["Next_Return"] = data["Close"].shift(-1) / data["Close"] - 1.0

        features = [
            "Return_1d", "Return_2d", "Return_3d", "Return_5d",
            "Intraday_Return", "High_Low_Range", "Volatility_5d", "Volatility_20d",
            "MA5_Diff", "MA25_Diff", "MA75_Diff",
            "RSI_14", "MACD_Hist_Ratio", "BB_Width", "BB_Position",
            "Volume_Ratio_MA5",
            "FX_Return_1d", "FX_MA5_Diff",
            "Index_Return_1d", "Index_MA5_Diff", "Relative_Strength_Index",
            "US_Return_1d", "US_MA5_Diff",
            "DayOfWeek",
        ]

        data = data.dropna(subset=features).copy()
        historical_data = data.dropna(subset=["Next_Return"]).copy()
        historical_data["Target"] = (historical_data["Next_Return"] > target_threshold).astype(int)

        X = historical_data[features]
        y = historical_data["Target"]
        next_returns = historical_data["Next_Return"]

        n = len(X)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]
        test_returns = next_returns.iloc[val_end:]

        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.02,
            num_leaves=15,
            max_depth=4,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            importance_type="gain",
            random_state=42,
            verbose=-1,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        val_probs = model.predict_proba(X_val)[:, 1]
        prob_threshold = float(np.percentile(val_probs, 100 - top_entry_percent))

        pred_probs = model.predict_proba(X_test)[:, 1]
        predictions = (pred_probs >= prob_threshold).astype(int)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        auc = roc_auc_score(y_test, pred_probs)

        selected_days = test_returns[predictions == 1]
        win_rate = (selected_days > 0).mean() * 100 if len(selected_days) > 0 else 0.0
        avg_ret = selected_days.mean() * 100 if len(selected_days) > 0 else 0.0
        all_days_ret = test_returns.mean() * 100

        latest_row = data.iloc[[-1]].copy()
        latest_X = latest_row[features]
        next_prob = model.predict_proba(latest_X)[0, 1]
        next_pred = "買い" if next_prob >= prob_threshold else "様子見"

        return {
            "銘柄": ticker,
            "最新AI判定": next_pred,
            "翌日上昇確率": f"{next_prob * 100:.1f}%",
            "勝率(%)": round(win_rate, 2),
            "平均リターン(%)": round(avg_ret, 3),
            "毎日買った場合平均(%)": round(all_days_ret, 3),
            "エントリー回数": len(selected_days),
            "的中率(Precision)": round(precision * 100, 2),
            "AUC": round(auc, 4),
            "テスト期間": f"{X_test.index[0].strftime('%Y/%m/%d')}〜{X_test.index[-1].strftime('%Y/%m/%d')}",
        }

    except Exception as e:
        print(f"[{ticker}] エラー発生: {e}")
        return None

def main():
    tickers = [
        "7974.T",  # 任天堂
        "7203.T",  # トヨタ自動車
        "6758.T",  # ソニーグループ
        "9984.T",  # ソフトバンクグループ
        "8306.T",  # 三菱UFJ
    ]
    period_data = "10y"
    target_threshold = 0.005
    top_entry_percent = 25

    print(f"対象銘柄リスト ({len(tickers)}件) の一括バックテストを開始します...\n")

    results = []
    for ticker in tickers:
        print(f"処理中: {ticker} ...")
        res = run_backtest_for_ticker(ticker, period_data, target_threshold, top_entry_percent)
        if res:
            results.append(res)

    if results:
        df_results = pd.DataFrame(results)
        
        # 1. 画面に一覧表示
        print("\n" + "=" * 100)
        print("【 複数銘柄一括バックテスト・予測結果一覧 】")
        print("=" * 100)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(df_results.to_string(index=False))
        print("=" * 100)

        # 2. CSVファイルとして自動保存（文字化け防止のため utf-8-sig を指定）
        today_str = datetime.date.today().strftime("%Y%m%d")
        csv_filename = f"stock_prediction_results_{today_str}.csv"
        
        df_results.to_csv(csv_filename, index=False, encoding="utf-8-sig")
        print(f"💾 結果をCSVファイルに保存しました: {csv_filename}")
        
    else:
        print("有効な結果が得られませんでした。")

if __name__ == "__main__":
    main()
