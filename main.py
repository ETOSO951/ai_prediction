import datetime
import os
from pathlib import Path
import subprocess
import warnings
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import yfinance as yf

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# 東証プライム主力50銘柄
TICKER_DICT = {
    # 半導体・製造装置・電子部品
    "8035.T": ("東京エレクトロン", "半導体"),
    "6920.T": ("レーザーテック", "半導体"),
    "6857.T": ("アドバンテスト", "半導体"),
    "6146.T": ("ディスコ", "半導体"),
    "7735.T": ("SCREENホールディングス", "半導体"),
    "6723.T": ("ルネサスエレクトロニクス", "半導体"),
    "6981.T": ("村田製作所", "電子部品"),
    "6762.T": ("TDK", "電子部品"),
    "6861.T": ("キーエンス", "電子部品"),
    "6594.T": ("ニデック", "電子部品"),
    # 電機・重電・防衛・機械
    "6501.T": ("日立製作所", "電機・重電"),
    "6503.T": ("三菱電機", "電機・重電"),
    "6702.T": ("富士通", "IT・電機"),
    "6758.T": ("ソニーグループ", "電機・エンタメ"),
    "7011.T": ("三菱重工業", "重工・防衛"),
    "6301.T": ("小松製作所(コマツ)", "機械"),
    "6367.T": ("ダイキン工業", "機械"),
    # 自動車・輸送機器
    "7203.T": ("トヨタ自動車", "自動車"),
    "7267.T": ("本田技研工業(ホンダ)", "自動車"),
    "7270.T": ("SUBARU", "自動車"),
    "6902.T": ("デンソー", "自動車部品"),
    # 銀行・保険・金融
    "8306.T": ("三菱UFJフィナンシャルG", "銀行"),
    "8316.T": ("三井住友フィナンシャルG", "銀行"),
    "8411.T": ("みずほフィナンシャルG", "銀行"),
    "8766.T": ("東京海上ホールディングス", "保険"),
    "8591.T": ("オリックス", "その他金融"),
    # 総合商社
    "8058.T": ("三菱商事", "商社"),
    "8001.T": ("伊藤忠商事", "商社"),
    "8031.T": ("三井物産", "商社"),
    "8002.T": ("丸紅", "商社"),
    "8053.T": ("住友商事", "商社"),
    # 情報・通信・ゲーム・エンタメ
    "9984.T": ("ソフトバンクグループ", "情報・通信"),
    "9432.T": ("日本電信電話(NTT)", "通信"),
    "9433.T": ("KDDI", "通信"),
    "9434.T": ("ソフトバンク", "通信"),
    "7974.T": ("任天堂", "ゲーム"),
    "4307.T": ("野村総合研究所(NRI)", "IT・情報"),
    # 化学・素材・エネルギー
    "4063.T": ("信越化学工業", "化学"),
    "5401.T": ("日本製鉄", "鉄鋼"),
    "1605.T": ("INPEX", "資源・エネルギー"),
    # 医薬品・ヘルスケア
    "4502.T": ("武田薬品工業", "医薬品"),
    "4568.T": ("第一三共", "医薬品"),
    "4519.T": ("中外製薬", "医薬品"),
    "7741.T": ("HOYA", "精密機器"),
    # 小売・食品・消費財
    "9983.T": ("ファーストリテイリング", "小売"),
    "3382.T": ("セブン＆アイ・HD", "小売"),
    "2914.T": ("日本たばこ産業(JT)", "食品"),
    "2502.T": ("アサヒグループHD", "食品"),
    # 不動産・運輸・海運
    "8801.T": ("三井不動産", "不動産"),
    "9101.T": ("日本郵船", "海運"),
}


def download_clean_data(ticker, period):
    """株価データを取得（auto_adjust=Trueで株式分割・配当落ちのギャップを自動補正）"""
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = pd.to_datetime(df.index).normalize()
        df = df[~df.index.duplicated(keep="last")]
        return df
    except Exception as e:
        print(f"[{ticker}] ダウンロードスキップ: {e}", flush=True)
        return pd.DataFrame()


def download_macro_data(period="10y"):
    """マクロ経済・市場全体の指標を一括取得"""
    macro_tickers = {
        "FX": "USDJPY=X",   # ドル円
        "Index": "^N225",   # 日経平均
        "US": "^GSPC",      # S&P500
        "NASDAQ": "^IXIC",  # ナスダック総合
        "SOX": "^SOX",      # フィラデルフィア半導体指数
        "TNX": "^TNX",      # 米国10年債利回り
        "CL": "CL=F",       # WTI原油先物
        "VIX": "^VIX",      # VIX恐怖指数
    }
    macro_dfs = {}
    print("マクロ経済・市場データを取得中...", flush=True)
    for name, t in macro_tickers.items():
        df = download_clean_data(t, period)
        if not df.empty and "Close" in df.columns:
            macro_dfs[name] = df["Close"]
    return macro_dfs


def compute_rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def apply_dynamic_triple_barrier(
    df, pt_mult=1.6, sl_mult=1.2, max_holding_days=5, min_barrier=0.012, max_barrier=0.055
):
    """
    動的ボラティリティ・トリプルバリア法
    異常値の影響を受けにくいよう、日次リターンを±15%でクリップした上で20日標準偏差を計算
    """
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values

    clean_ret = pd.Series(closes).pct_change().clip(-0.15, 0.15)
    daily_vol = clean_ret.rolling(20).std().bfill().fillna(0.015).values
    n = len(df)

    labels = np.full(n, np.nan)
    realized_returns = np.full(n, np.nan)
    current_pt_pct = np.clip(daily_vol * pt_mult, min_barrier, max_barrier)
    current_sl_pct = np.clip(daily_vol * sl_mult, min_barrier * 0.75, max_barrier * 0.75)

    for i in range(n - max_holding_days):
        entry_price = closes[i]
        pt_pct = current_pt_pct[i]
        sl_pct = current_sl_pct[i]

        upper_barrier = entry_price * (1.0 + pt_pct)
        lower_barrier = entry_price * (1.0 - sl_pct)

        outcome_label = 0
        outcome_return = (closes[i + max_holding_days] - entry_price) / entry_price

        for step in range(1, max_holding_days + 1):
            future_high = highs[i + step]
            future_low = lows[i + step]

            hit_upper = future_high >= upper_barrier
            hit_lower = future_low <= lower_barrier

            if hit_lower:
                outcome_label = 0
                outcome_return = -sl_pct
                break
            elif hit_upper:
                outcome_label = 1
                outcome_return = pt_pct
                break

        labels[i] = outcome_label
        realized_returns[i] = outcome_return

    return labels, realized_returns, float(current_pt_pct[-1]), float(current_sl_pct[-1])


def create_features(stock_data, macro_dfs):
    """特徴量エンジニアリング"""
    data = pd.DataFrame(index=stock_data.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        data[col] = stock_data[col]

    for name, series in macro_dfs.items():
        combined_idx = data.index.union(series.index).sort_values()
        aligned_series = series.reindex(combined_idx).ffill().bfill()
        data[f"{name}_Close"] = aligned_series.reindex(data.index)

    data = data.dropna()

    for lag in [1, 2, 3, 5, 10, 20, 60]:
        data[f"Return_{lag}d"] = data["Close"].pct_change(lag)

    for win in [5, 10, 20, 25, 60, 75]:
        ma = data["Close"].rolling(win).mean()
        data[f"MA{win}_Diff"] = (data["Close"] - ma) / ma

    prev_close = data["Close"].shift(1)
    data["Overnight_Gap"] = (data["Open"] - prev_close) / prev_close
    data["Intraday_Return"] = (data["Close"] - data["Open"]) / data["Open"]
    data["High_Low_Range"] = (data["High"] - data["Low"]) / data["Close"]

    tr1 = data["High"] - data["Low"]
    tr2 = (data["High"] - prev_close).abs()
    tr3 = (data["Low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    data["ATR_14_Ratio"] = true_range.rolling(14).mean() / data["Close"]

    data["Volatility_5d"] = data["Return_1d"].rolling(5).std()
    data["Volatility_20d"] = data["Return_1d"].rolling(20).std()
    data["Volatility_60d"] = data["Return_1d"].rolling(60).std()
    data["Risk_Adj_Return_20d"] = data["Return_20d"] / (data["Volatility_20d"] * np.sqrt(20)).replace(0, np.nan)

    data["RSI_14"] = compute_rsi(data["Close"], 14)
    data["RSI_Diff_3d"] = data["RSI_14"].diff(3)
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
    data["BB_Position"] = (data["Close"] - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    vol_ma5 = data["Volume"].rolling(5).mean()
    vol_ma20 = data["Volume"].rolling(20).mean()
    data["Volume_Ratio_MA5"] = data["Volume"] / vol_ma5.replace(0, np.nan)
    data["Volume_Ratio_MA20"] = data["Volume"] / vol_ma20.replace(0, np.nan)

    for name in macro_dfs.keys():
        col = f"{name}_Close"
        if col in data.columns:
            data[f"{name}_Return_1d"] = data[col].pct_change(1)
            data[f"{name}_Return_5d"] = data[col].pct_change(5)
            ma5 = data[col].rolling(5).mean()
            ma20 = data[col].rolling(20).mean()
            data[f"{name}_MA5_Diff"] = (data[col] - ma5) / ma5.replace(0, np.nan)
            data[f"{name}_MA20_Diff"] = (data[col] - ma20) / ma20.replace(0, np.nan)

    if "VIX_Close" in data.columns:
        data["VIX_Level"] = data["VIX_Close"]
    if "TNX_Close" in data.columns:
        data["TNX_Level"] = data["TNX_Close"]

    if "Index_Return_1d" in data.columns:
        data["Relative_Strength_1d"] = data["Return_1d"] - data["Index_Return_1d"]
        data["Relative_Strength_5d"] = data["Return_5d"] - data["Index_Return_5d"]

    data["DayOfWeek"] = data.index.dayofweek

    exclude_cols = {"Open", "High", "Low", "Close", "Volume"} | {
        f"{name}_Close" for name in macro_dfs.keys()
    }
    feature_cols = [c for c in data.columns if c not in exclude_cols]

    data = data.replace([np.inf, -np.inf], np.nan)

    return data, feature_cols


def select_features_and_tune_optuna(
    X_dev, y_dev, max_holding_days=5, n_trials=20, max_features=20
):
    """上位max_features個に特徴量を厳選し、Optunaでチューニング"""
    tscv = TimeSeriesSplit(n_splits=4, gap=max_holding_days)

    importances = np.zeros(X_dev.shape[1])
    base_params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "balanced",
        "importance_type": "gain",
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
    }

    for train_idx, val_idx in tscv.split(X_dev):
        model = lgb.LGBMClassifier(**base_params)
        model.fit(
            X_dev.iloc[train_idx],
            y_dev.iloc[train_idx],
            eval_set=[(X_dev.iloc[val_idx], y_dev.iloc[val_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        importances += model.feature_importances_ / tscv.n_splits

    imp_series = pd.Series(importances, index=X_dev.columns).sort_values(ascending=False)
    positive_features = imp_series[imp_series > 0].index.tolist()

    selected_features = positive_features[:max_features]
    if len(selected_features) < 8:
        selected_features = imp_series.head(10).index.tolist()

    X_dev_sel = X_dev[selected_features]
    top3_features = ", ".join(imp_series.head(3).index.tolist())

    def objective(trial):
        params = {
            "n_estimators": 300,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 25),
            "max_depth": trial.suggest_int("max_depth", 3, 5),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 70),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "class_weight": "balanced",
            "importance_type": "gain",
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }

        aucs = []
        for train_idx, val_idx in tscv.split(X_dev_sel):
            X_tr, y_tr = X_dev_sel.iloc[train_idx], y_dev.iloc[train_idx]
            X_va, y_va = X_dev_sel.iloc[val_idx], y_dev.iloc[val_idx]

            if y_va.nunique() < 2:
                continue

            clf = lgb.LGBMClassifier(**params)
            clf.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            preds = clf.predict_proba(X_va)[:, 1]
            aucs.append(roc_auc_score(y_va, preds))

        return float(np.mean(aucs)) if aucs else 0.5

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        "n_estimators": 300,
        "subsample_freq": 1,
        "class_weight": "balanced",
        "importance_type": "gain",
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
        **study.best_params,
    }

    return selected_features, top3_features, best_params


def run_backtest_for_ticker(
    ticker,
    company_name,
    sector,
    macro_dfs,
    period_data="10y",
    pt_mult=1.6,
    sl_mult=1.2,
    max_holding_days=5,
    top_entry_percent=20,
    n_trials=20,
    max_features=20,
):
    try:
        stock_data = download_clean_data(ticker, period_data)
        if stock_data.empty or len(stock_data) < 600:
            print(f" -> [{ticker} {company_name}] データ不足または上場廃止のためスキップします。", flush=True)
            return None

        data, all_features = create_features(stock_data, macro_dfs)
        labels, realized_returns, latest_pt, latest_sl = apply_dynamic_triple_barrier(
            data, pt_mult=pt_mult, sl_mult=sl_mult, max_holding_days=max_holding_days
        )
        data["Target"] = labels
        data["Realized_Return"] = realized_returns

        data = data.dropna(subset=all_features).copy()
        historical_data = data.dropna(subset=["Target", "Realized_Return"]).copy()
        if len(historical_data) < 300:
            print(f" -> [{ticker} {company_name}] 有効データ数が不足しているためスキップします。", flush=True)
            return None

        historical_data["Target"] = historical_data["Target"].astype(int)

        X = historical_data[all_features]
        y = historical_data["Target"]
        returns = historical_data["Realized_Return"]

        n = len(X)
        dev_end = int(n * 0.80)
        X_dev, y_dev = X.iloc[:dev_end], y.iloc[:dev_end]

        selected_features, top3_features, best_params = select_features_and_tune_optuna(
            X_dev,
            y_dev,
            max_holding_days=max_holding_days,
            n_trials=n_trials,
            max_features=max_features,
        )

        X_sel = X[selected_features]

        step_size = 60
        test_indices = []
        pred_probs_list = []
        predictions_list = []

        for start_idx in range(dev_end, n, step_size):
            end_idx = min(start_idx + step_size, n)
            train_limit = start_idx - max_holding_days
            val_size = int(train_limit * 0.15)
            tr_end = train_limit - val_size

            X_tr, y_tr = X_sel.iloc[:tr_end], y.iloc[:tr_end]
            X_va, y_va = X_sel.iloc[tr_end:train_limit], y.iloc[tr_end:train_limit]
            X_te = X_sel.iloc[start_idx:end_idx]

            model = lgb.LGBMClassifier(**best_params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )

            val_probs = model.predict_proba(X_va)[:, 1]
            prob_threshold = float(np.percentile(val_probs, 100 - top_entry_percent))

            te_probs = model.predict_proba(X_te)[:, 1]
            te_preds = (te_probs >= prob_threshold).astype(int)

            test_indices.extend(X_te.index)
            pred_probs_list.extend(te_probs)
            predictions_list.extend(te_preds)

        pred_probs = np.array(pred_probs_list)
        predictions = np.array(predictions_list)
        y_test = y.loc[test_indices]
        test_returns = returns.loc[test_indices]

        precision = precision_score(y_test, predictions, zero_division=0)
        auc = roc_auc_score(y_test, pred_probs) if y_test.nunique() > 1 else 0.5

        selected_days = test_returns[predictions == 1]
        win_rate = (selected_days > 0).mean() * 100 if len(selected_days) > 0 else 0.0
        avg_ret = selected_days.mean() * 100 if len(selected_days) > 0 else 0.0
        all_days_ret = test_returns.mean() * 100

        val_size_final = int(n * 0.15)
        final_model = lgb.LGBMClassifier(**best_params)
        final_model.fit(
            X_sel.iloc[:-val_size_final],
            y.iloc[:-val_size_final],
            eval_set=[(X_sel.iloc[-val_size_final:], y.iloc[-val_size_final:])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        final_val_probs = final_model.predict_proba(X_sel.iloc[-val_size_final:])[:, 1]
        final_threshold = float(np.percentile(final_val_probs, 100 - top_entry_percent))

        latest_X = data.iloc[[-1]][selected_features]
        next_prob = final_model.predict_proba(latest_X)[0, 1]

        is_reliable_model = (auc >= 0.55) and (avg_ret > all_days_ret)
        if next_prob >= final_threshold:
            if is_reliable_model and win_rate >= 55.0:
                next_pred = "買い(厳選)"
            elif is_reliable_model:
                next_pred = "買い"
            else:
                next_pred = "見送り(精度不足)"
        else:
            next_pred = "様子見"

        return {
            "銘柄コード": ticker,
            "銘柄名": company_name,
            "セクター": sector,
            "最新AI判定": next_pred,
            "利食い到達確率": f"{next_prob * 100:.1f}%",
            "目標利食い/損切り": f"+{latest_pt * 100:.1f}% / -{latest_sl * 100:.1f}%",
            "勝率(%)": round(win_rate, 2),
            "AI平均リターン(%)": round(avg_ret, 3),
            "毎日平均リターン(%)": round(all_days_ret, 3),
            "エントリー回数": len(selected_days),
            "的中率(Precision)": round(precision * 100, 2),
            "AUC": round(auc, 4),
            "採用特徴量数": f"{len(selected_features)}/{len(all_features)}",
            "重要特徴量TOP3": top3_features,
            "テスト期間": f"{test_indices[0].strftime('%Y/%m/%d')}〜{test_indices[-1].strftime('%Y/%m/%d')}",
        }

    except Exception as e:
        print(f" -> [{ticker} {company_name}] エラー発生によりスキップ: {e}", flush=True)
        return None


def df_to_markdown_table(df):
    """DataFrameをMarkdownテーブルに変換する"""
    if df.empty:
        return "_現在、条件を満たす「買い」シグナル該当銘柄はありません。_\n"

    df_disp = df.copy()
    badge_map = {
        "買い(厳選)": "🟢 **買い(厳選)**",
        "買い": "🟡 **買い**",
        "様子見": "⚪ 様子見",
        "見送り(精度不足)": "⚫ 見送り(精度不足)",
    }
    if "最新AI判定" in df_disp.columns:
        df_disp["最新AI判定"] = df_disp["最新AI判定"].map(lambda x: badge_map.get(x, x))

    headers = list(df_disp.columns)
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"

    rows = []
    for _, row in df_disp.iterrows():
        row_vals = [str(val).replace("|", "\\|") for val in row.values]
        rows.append("| " + " | ".join(row_vals) + " |")

    return "\n".join([header_line, sep_line] + rows) + "\n"


def sort_results_df(results_list):
    """結果リストを買い優先＆AUC降順にソートする"""
    df_results = pd.DataFrame(results_list)
    priority_map = {"買い(厳選)": 0, "買い": 1, "様子見": 2, "見送り(精度不足)": 3}
    df_results["_sort_key"] = df_results["最新AI判定"].map(priority_map).fillna(9)
    df_results = (
        df_results.sort_values(by=["_sort_key", "AUC"], ascending=[True, False])
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )
    return df_results


def save_organized_results(df_results, stage_git=False):
    """
    1. results/YYYY-MM/stock_prediction_YYYYMMDD.csv (月別アーカイブ)
    2. results/latest_prediction.csv (最新全銘柄)
    3. results/buy_signals_latest.csv (買いシグナルのみ)
    4. results/README.md ＆ ルート直下 README.md (GitHub表示用Markdown表)
    5. Pythonから直接 `git add results/ README.md` を実行し、古いYAMLのままでもGitHubに強制保存
    """
    jst_tz = datetime.timezone(datetime.timedelta(hours=9))
    now_jst = datetime.datetime.now(jst_tz)
    month_str = now_jst.strftime("%Y-%m")
    today_str = now_jst.strftime("%Y%m%d")
    datetime_disp = now_jst.strftime("%Y年%m月%d日 %H:%M (JST)")

    base_dir = Path.cwd() / "results"
    month_dir = base_dir / month_str
    month_dir.mkdir(parents=True, exist_ok=True)

    # 1. 月別アーカイブCSV
    dated_path = month_dir / f"stock_prediction_{today_str}.csv"
    df_results.to_csv(dated_path, index=False, encoding="utf-8-sig")

    # 2. 最新全銘柄CSV
    latest_path = base_dir / "latest_prediction.csv"
    df_results.to_csv(latest_path, index=False, encoding="utf-8-sig")

    # 3. 買いシグナル銘柄のみのCSV
    df_buy = df_results[df_results["最新AI判定"].isin(["買い(厳選)", "買い"])].copy()
    buy_path = base_dir / "buy_signals_latest.csv"
    df_buy.to_csv(buy_path, index=False, encoding="utf-8-sig")

    # 4. 旧YAML互換用のルート直下CSV
    root_compat_path = Path.cwd() / f"stock_prediction_results_{today_str}.csv"
    df_results.to_csv(root_compat_path, index=False, encoding="utf-8-sig")

    # 5. GitHub表示用 Markdownダッシュボード (results/README.md ＆ トップ画面のREADME.md)
    strict_buy_count = int((df_results["最新AI判定"] == "買い(厳選)").sum())
    normal_buy_count = int((df_results["最新AI判定"] == "買い").sum())
    avg_auc = float(df_results["AUC"].mean())
    high_auc_count = int((df_results["AUC"] >= 0.60).sum())

    md_content = "\n".join([
        "# 📈 AI株価予測ダッシュボード（東証プライム主力50銘柄）",
        "",
        f"**最終更新日時:** `{datetime_disp}`  ",
        "**モデル仕様:** 動的ボラティリティ・トリプルバリア法（分割調整済・最大保有5営業日） × LightGBM（特徴量上位20個厳選・Optuna最適化） × Walk-Forward検証",
        "",
        "## 📌 本日のサマリー",
        f"- **解析完了銘柄数:** {len(df_results)} 銘柄",
        f"- **🟢 買い(厳選) シグナル:** **{strict_buy_count} 銘柄** （AUC 0.55以上 ＆ 勝率55%以上 ＆ 毎日平均より高リターン）",
        f"- **🟡 買い シグナル:** **{normal_buy_count} 銘柄** （AUC 0.55以上 ＆ 毎日平均より高リターン）",
        f"- **モデル全体平均AUC:** `{avg_auc:.4f}` （AUC 0.60以上の高適合銘柄: {high_auc_count}銘柄）",
        "",
        "---",
        "",
        "## 🎯 本日の「買い」シグナル銘柄一覧",
        "",
        df_to_markdown_table(df_buy),
        "",
        "---",
        "",
        "## 📊 全銘柄バックテスト・予測結果一覧（AI判定・AUC順）",
        "",
        df_to_markdown_table(df_results),
        "",
        "---",
        "### 📁 保存ファイル構成 (`results/` ディレクトリ)",
        "- `results/buy_signals_latest.csv` : 最新日の「買い(厳選)」「買い」シグナル銘柄のみのCSV",
        "- `results/latest_prediction.csv` : 最新日の全50銘柄の結果CSV",
        f"- `results/{month_str}/stock_prediction_{today_str}.csv` : 日次アーカイブCSV",
    ])

    readme_results_path = base_dir / "README.md"
    readme_results_path.write_text(md_content, encoding="utf-8")

    # リポジトリのトップページを開いただけで表が見えるようにルート直下のREADME.mdにも書き出す
    readme_root_path = Path.cwd() / "README.md"
    readme_root_path.write_text(md_content, encoding="utf-8")

    # 【重要】YAML側が古い `git add stock_prediction_results_*.csv` のままでも
    # 確実に results/ フォルダと README.md がコミットされるよう Python から git add を実行
    if stage_git:
        try:
            subprocess.run(["git", "add", "results/", "README.md"], check=False)
            print("\n✅ Gitステージング完了: results/ フォルダと README.md をコミット対象に登録しました。", flush=True)
        except Exception as e:
            print(f"Git add スキップ: {e}", flush=True)


def main():
    period_data = "10y"
    pt_mult = 1.6
    sl_mult = 1.2
    max_holding_days = 5
    top_entry_percent = 20
    n_trials = 20
    max_features = 20

    macro_dfs = download_macro_data(period_data)
    total_tickers = len(TICKER_DICT)
    print(f"\n対象銘柄リスト ({total_tickers}銘柄) の一括バックテストを開始します...\n", flush=True)

    results = []
    for idx, (ticker, (company_name, sector)) in enumerate(TICKER_DICT.items(), 1):
        print(f"[{idx}/{total_tickers}] 処理中: {ticker} ({company_name} / {sector}) ...", flush=True)
        res = run_backtest_for_ticker(
            ticker=ticker,
            company_name=company_name,
            sector=sector,
            macro_dfs=macro_dfs,
            period_data=period_data,
            pt_mult=pt_mult,
            sl_mult=sl_mult,
            max_holding_days=max_holding_days,
            top_entry_percent=top_entry_percent,
            n_trials=n_trials,
            max_features=max_features,
        )
        if res:
            results.append(res)
            df_temp = sort_results_df(results)
            save_organized_results(df_temp, stage_git=False)

    if results:
        df_results = sort_results_df(results)

        print("\n" + "=" * 140, flush=True)
        print("【 50銘柄一括バックテスト・予測結果一覧（動的トリプルバリア × 特徴量厳選 × AUCフィルタ） 】", flush=True)
        print("=" * 140, flush=True)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1400)
        print(df_results.to_string(index=False), flush=True)
        print("=" * 140, flush=True)

        # 最終保存と同時に git add results/ README.md を自動実行
        save_organized_results(df_results, stage_git=True)
    else:
        print("有効な結果が得られませんでした。", flush=True)


if __name__ == "__main__":
    main()
