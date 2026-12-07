import datetime
import os
from pathlib import Path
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


def download_clean_data(ticker, period):
    """株価データを取得し、マルチインデックス解除と日付の正規化を行う"""
    df = yf.download(ticker, period=period, progress=False, auto_adjust=False)
    if df.empty:
        return df

    # MultiIndex（yfinanceの新仕様）をフラット化
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # タイムゾーンを除去し、時刻を00:00:00に統一（日米市場の日付ズレ防止）
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index).normalize()

    # 重複インデックスがあれば最新を残す
    df = df[~df.index.duplicated(keep="last")]
    return df


def download_macro_data(period="10y"):
    """マクロ経済・市場全体の指標を一括取得"""
    macro_tickers = {
        "FX": "USDJPY=X",   # ドル円
        "Index": "^N225",   # 日経平均
        "US": "^GSPC",      # S&P500
        "TNX": "^TNX",      # 米国10年債利回り
        "CL": "CL=F",       # WTI原油先物
        "VIX": "^VIX",      # VIX（恐怖指数）
    }
    macro_dfs = {}
    print("マクロ経済・市場データを取得中...")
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


def apply_triple_barrier(df, pt_pct=0.02, sl_pct=0.015, max_holding_days=5):
    """トリプルバリア法によるラベリング"""
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)

    labels = np.full(n, np.nan)
    realized_returns = np.full(n, np.nan)

    for i in range(n - max_holding_days):
        entry_price = closes[i]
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

    return labels, realized_returns


def create_features(stock_data, macro_dfs):
    """特徴量エンジニアリング（マクロ指標・VIX・テクニカル指標の追加）"""
    data = pd.DataFrame(index=stock_data.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        data[col] = stock_data[col]

    # マクロ指標を個別株の日付に合わせて結合（休場日のズレを前方・後方補完）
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

    data["Intraday_Return"] = (data["Close"] - data["Open"]) / data["Open"]
    data["High_Low_Range"] = (data["High"] - data["Low"]) / data["Close"]
    data["Volatility_5d"] = data["Return_1d"].rolling(5).std()
    data["Volatility_20d"] = data["Return_1d"].rolling(20).std()
    data["Volatility_60d"] = data["Return_1d"].rolling(60).std()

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

    # 無限大(inf)をNaNに置換
    data = data.replace([np.inf, -np.inf], np.nan)

    return data, feature_cols


def select_features_and_tune_optuna(X_dev, y_dev, max_holding_days=5, n_trials=10):
    tscv = TimeSeriesSplit(n_splits=4, gap=max_holding_days)

    importances = np.zeros(X_dev.shape[1])
    base_params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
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
    selected_features = imp_series[imp_series > 0].index.tolist()
    if len(selected_features) < 5:
        selected_features = imp_series.head(10).index.tolist()

    X_dev_sel = X_dev[selected_features]
    top3_features = ", ".join(imp_series.head(3).index.tolist())

    def objective(trial):
        params = {
            "n_estimators": 300,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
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
        "importance_type": "gain",
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
        **study.best_params,
    }

    return selected_features, top3_features, best_params


def run_backtest_for_ticker(
    ticker,
    macro_dfs,
    period_data="10y",
    pt_pct=0.02,
    sl_pct=0.015,
    max_holding_days=5,
    top_entry_percent=25,
    n_trials=10,
):
    try:
        stock_data = download_clean_data(ticker, period_data)
        if stock_data.empty or len(stock_data) < 600:
            print(f"[{ticker}] データが不足しているためスキップします。")
            return None

        data, all_features = create_features(stock_data, macro_dfs)
        labels, realized_returns = apply_triple_barrier(
            data, pt_pct=pt_pct, sl_pct=sl_pct, max_holding_days=max_holding_days
        )
        data["Target"] = labels
        data["Realized_Return"] = realized_returns

        data = data.dropna(subset=all_features).copy()
        historical_data = data.dropna(subset=["Target", "Realized_Return"]).copy()
        if len(historical_data) < 300:
            print(f"[{ticker}] 前処理後の有効データ数が不足しているためスキップします。")
            return None

        historical_data["Target"] = historical_data["Target"].astype(int)

        X = historical_data[all_features]
        y = historical_data["Target"]
        returns = historical_data["Realized_Return"]

        n = len(X)
        dev_end = int(n * 0.80)
        X_dev, y_dev = X.iloc[:dev_end], y.iloc[:dev_end]

        selected_features, top3_features, best_params = select_features_and_tune_optuna(
            X_dev, y_dev, max_holding_days=max_holding_days, n_trials=n_trials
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
        next_pred = "買い" if next_prob >= final_threshold else "様子見"

        return {
            "銘柄": ticker,
            "最新AI判定": next_pred,
            "利食い到達確率": f"{next_prob * 100:.1f}%",
            "勝率(%)": round(win_rate, 2),
            "平均リターン(%)": round(avg_ret, 3),
            "毎日エントリー平均(%)": round(all_days_ret, 3),
            "エントリー回数": len(selected_days),
            "的中率(Precision)": round(precision * 100, 2),
            "AUC": round(auc, 4),
            "採用特徴量数": f"{len(selected_features)}/{len(all_features)}",
            "重要特徴量TOP3": top3_features,
            "テスト期間": f"{test_indices[0].strftime('%Y/%m/%d')}〜{test_indices[-1].strftime('%Y/%m/%d')}",
        }

    except Exception as e:
        print(f"[{ticker}] エラー発生: {e}")
        return None


def save_results_safely(df_results):
    """どのような実行環境でも確実にCSVを保存し、保存場所を表示する関数"""
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"top25_stock_prediction_results_{timestamp_str}.csv"

    # 1. 保存候補ディレクトリのリストを作成
    candidate_dirs = []

    # (A) スクリプトファイル(.py)が存在するフォルダ
    if "__file__" in globals():
        candidate_dirs.append(Path(__file__).resolve().parent)

    # (B) 現在の作業ディレクトリ (Jupyter / Colab / コマンド実行場所)
    candidate_dirs.append(Path.cwd())

    # (C) ユーザーの「ダウンロード」フォルダ (Windows/Mac共通で探しやすい場所)
    downloads_dir = Path.home() / "Downloads"
    if downloads_dir.exists():
        candidate_dirs.append(downloads_dir)

    # (D) ユーザーのホームディレクトリ
    candidate_dirs.append(Path.home())

    # 重複を除去しつつ順番を維持
    unique_dirs = []
    for d in candidate_dirs:
        if d not in unique_dirs:
            unique_dirs.append(d)

    saved_paths = []
    for target_dir in unique_dirs[:2]:  # スクリプトの場所（または作業フォルダ）とダウンロードフォルダの両方に保存を試みる
        save_path = target_dir / csv_filename
        try:
            df_results.to_csv(save_path, index=False, encoding="utf-8-sig")
            if save_path.exists():
                saved_paths.append(save_path)
        except Exception as e:
            print(f"[警告] {save_path} への保存をスキップしました: {e}")

    if saved_paths:
        print("\n✅ 結果をCSVファイルに正常に保存しました！")
        for p in saved_paths:
            print(f" 📁 保存先フルパス: {p}")

        # Google Colab環境の場合はブラウザからの自動ダウンロードも実行
        try:
            from google.colab import files
            files.download(str(saved_paths[0]))
            print(" 🌐 Google Colabからブラウザへのダウンロードを開始しました。")
        except ImportError:
            pass
    else:
        print("\n❌ すべての候補先へのCSV保存に失敗しました。権限設定などを確認してください。")


def main():
    # 日本株を代表する25銘柄のリスト（主要セクターを網羅）
    tickers = [
        "7203.T",  # トヨタ自動車 (自動車)
        "7267.T",  # 本田技研工業 (自動車)
        "8306.T",  # 三菱UFJフィナンシャル・グループ (銀行)
        "8316.T",  # 三井住友フィナンシャルグループ (銀行)
        "8411.T",  # みずほフィナンシャルグループ (銀行)
        "9984.T",  # ソフトバンクグループ (情報・通信)
        "9432.T",  # 日本電信電話 / NTT (通信)
        "9433.T",  # KDDI (通信)
        "6758.T",  # ソニーグループ (電機・エンタメ)
        "6501.T",  # 日立製作所 (電機・重電)
        "6861.T",  # キーエンス (電気機器)
        "7974.T",  # 任天堂 (ゲーム)
        "8035.T",  # 東京エレクトロン (半導体製造装置)
        "6920.T",  # レーザーテック (半導体関連)
        "8058.T",  # 三菱商事 (総合商社)
        "8001.T",  # 伊藤忠商事 (総合商社)
        "2914.T",  # 日本たばこ産業 / JT (食料品・高配当)
        "2503.T",  # キリンホールディングス (食料品)
        "4502.T",  # 武田薬品工業 (医薬品)
        "4568.T",  # 第一三共 (医薬品)
        "3382.T",  # セブン＆アイ・ホールディングス (小売)
        "4063.T",  # 信越化学工業 (化学)
        "6301.T",  # 小松製作所 / コマツ (機械)
        "8801.T",  # 三井不動産 (不動産)
        "9020.T",  # 東日本旅客鉄道 / JR東日本 (陸運・インフラ)
    ]
    period_data = "10y"

    pt_pct = 0.020
    sl_pct = 0.015
    max_holding_days = 5
    top_entry_percent = 25
    n_trials = 50

    macro_dfs = download_macro_data(period_data)
    print(f"\n対象銘柄リスト ({len(tickers)}件) の一括バックテストを開始します...\n")

    results = []
    for idx, ticker in enumerate(tickers, 1):
        print(f"[{idx}/{len(tickers)}] 処理中 (特徴量選択・Optuna最適化・Walk-Forward検証): {ticker} ...")
        res = run_backtest_for_ticker(
            ticker=ticker,
            macro_dfs=macro_dfs,
            period_data=period_data,
            pt_pct=pt_pct,
            sl_pct=sl_pct,
            max_holding_days=max_holding_days,
            top_entry_percent=top_entry_percent,
            n_trials=n_trials,
        )
        if res:
            results.append(res)

    if results:
        df_results = pd.DataFrame(results)

        print("\n" + "=" * 120)
        print("【 25銘柄一括バックテスト・予測結果一覧（トリプルバリア法 × Optuna × Walk-Forward） 】")
        print("=" * 120)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1200)
        print(df_results.to_string(index=False))
        print("=" * 120)

        # 確実にファイル保存を行う専用関数を呼び出し
        save_results_safely(df_results)
    else:
        print("有効な結果が得られませんでした。")


if __name__ == "__main__":
    main()
