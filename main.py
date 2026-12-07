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


# 東証プライム主力80銘柄（22セクター網羅）
TICKER_DICT = {
    # 1. 半導体・製造装置・素材
    "8035.T": ("東京エレクトロン", "半導体"),
    "6920.T": ("レーザーテック", "半導体"),
    "6857.T": ("アドバンテスト", "半導体"),
    "6146.T": ("ディスコ", "半導体"),
    "7735.T": ("SCREENホールディングス", "半導体"),
    "6723.T": ("ルネサスエレクトロニクス", "半導体"),
    "6526.T": ("ソシオネクスト", "半導体"),
    "6323.T": ("ローツェ", "半導体"),
    "3436.T": ("SUMCO", "半導体素材"),
    "4062.T": ("イビデン", "半導体素材"),
    # 2. AIデータセンター・電線・非鉄金属
    "5803.T": ("フジクラ", "電線・AIインフラ"),
    "5801.T": ("古河電気工業", "電線・AIインフラ"),
    "5802.T": ("住友電気工業", "電線・AIインフラ"),
    "5713.T": ("住友金属鉱山", "非鉄金属"),
    # 3. 電子部品・精密機器
    "6981.T": ("村田製作所", "電子部品"),
    "6762.T": ("TDK", "電子部品"),
    "6861.T": ("キーエンス", "電子部品"),
    "6594.T": ("ニデック", "電子部品"),
    "6971.T": ("京セラ", "電子部品"),
    "7741.T": ("HOYA", "精密機器"),
    "7751.T": ("キヤノン", "精密機器"),
    "4901.T": ("富士フイルムHD", "精密・医療"),
    # 4. 電機・重電・ITソリューション
    "6501.T": ("日立製作所", "電機・重電"),
    "6503.T": ("三菱電機", "電機・重電"),
    "6701.T": ("NEC(日本電気)", "IT・電機"),
    "6702.T": ("富士通", "IT・電機"),
    "6758.T": ("ソニーグループ", "電機・エンタメ"),
    "6752.T": ("パナソニックHD", "電機"),
    "4307.T": ("野村総合研究所(NRI)", "IT・情報"),
    # 5. 重工・防衛・機械・FA
    "7011.T": ("三菱重工業", "重工・防衛"),
    "7012.T": ("川崎重工業", "重工・防衛"),
    "7013.T": ("IHI", "重工・防衛"),
    "6301.T": ("小松製作所(コマツ)", "機械"),
    "6367.T": ("ダイキン工業", "機械"),
    "6954.T": ("ファナック", "機械・FA"),
    "6273.T": ("SMC", "機械・FA"),
    "6326.T": ("クボタ", "機械"),
    # 6. 自動車・輸送機器
    "7203.T": ("トヨタ自動車", "自動車"),
    "7267.T": ("本田技研工業(ホンダ)", "自動車"),
    "7270.T": ("SUBARU", "自動車"),
    "7269.T": ("スズキ", "自動車"),
    "6902.T": ("デンソー", "自動車部品"),
    "5108.T": ("ブリヂストン", "タイヤ・ゴム"),
    # 7. 銀行・証券・保険・リース
    "8306.T": ("三菱UFJフィナンシャルG", "銀行"),
    "8316.T": ("三井住友フィナンシャルG", "銀行"),
    "8411.T": ("みずほフィナンシャルG", "銀行"),
    "8308.T": ("りそなホールディングス", "銀行"),
    "8604.T": ("野村ホールディングス", "証券"),
    "8766.T": ("東京海上ホールディングス", "保険"),
    "8750.T": ("第一生命ホールディングス", "保険"),
    "8591.T": ("オリックス", "その他金融"),
    # 8. 総合商社
    "8058.T": ("三菱商事", "商社"),
    "8001.T": ("伊藤忠商事", "商社"),
    "8031.T": ("三井物産", "商社"),
    "8002.T": ("丸紅", "商社"),
    "8053.T": ("住友商事", "商社"),
    # 9. 情報・通信・ネットサービス
    "9984.T": ("ソフトバンクグループ", "情報・通信"),
    "9432.T": ("日本電信電話(NTT)", "通信"),
    "9433.T": ("KDDI", "通信"),
    "9434.T": ("ソフトバンク", "通信"),
    "6098.T": ("リクルートホールディングス", "情報・サービス"),
    "4755.T": ("楽天グループ", "ネット・金融"),
    # 10. ゲーム・IP・エンタメ
    "7974.T": ("任天堂", "ゲーム・IP"),
    "9697.T": ("カプコン", "ゲーム・IP"),
    "9766.T": ("コナミグループ", "ゲーム・IP"),
    "7832.T": ("バンダイナムコHD", "ゲーム・IP"),
    "8136.T": ("サンリオ", "IP・エンタメ"),
    "4661.T": ("オリエンタルランド", "レジャー"),
    # 11. 化学・素材・エネルギー
    "4063.T": ("信越化学工業", "化学"),
    "5401.T": ("日本製鉄", "鉄鋼"),
    "1605.T": ("INPEX", "資源・エネルギー"),
    "5020.T": ("ENEOSホールディングス", "資源・エネルギー"),
    # 12. 医薬品・ヘルスケア
    "4502.T": ("武田薬品工業", "医薬品"),
    "4568.T": ("第一三共", "医薬品"),
    "4519.T": ("中外製薬", "医薬品"),
    # 13. 小売・食品・不動産・海運
    "9983.T": ("ファーストリテイリング", "小売"),
    "3382.T": ("セブン＆アイ・HD", "小売"),
    "7532.T": ("パン・パシフィックHD(ドンキ)", "小売"),
    "9843.T": ("ニトリホールディングス", "小売"),
    "8267.T": ("イオン", "小売"),
    "2914.T": ("日本たばこ産業(JT)", "食品"),
    "2502.T": ("アサヒグループHD", "食品"),
    "2802.T": ("味の素", "食品"),
    "8801.T": ("三井不動産", "不動産"),
    "8802.T": ("三菱地所", "不動産"),
    "1812.T": ("鹿島建設", "建設"),
    "9101.T": ("日本郵船", "海運"),
    "9104.T": ("商船三井", "海運"),
    "9020.T": ("JR東日本", "陸運"),
    "9202.T": ("ANAホールディングス", "空運"),
}


def download_clean_data(ticker, period):
    """株価データを取得（auto_adjust=Trueで分割・配当調整）"""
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
    """
    マクロ経済・市場全体の指標を一括取得
    【精度向上】米国市場での日本株夜間先行指標(EWJ)および銅・金先物を追加
    """
    macro_tickers = {
        "FX": "USDJPY=X",   # ドル円
        "Index": "^N225",   # 日経平均
        "US": "^GSPC",      # S&P500
        "NASDAQ": "^IXIC",  # ナスダック総合
        "SOX": "^SOX",      # フィラデルフィア半導体指数
        "EWJ": "EWJ",       # 米国上場MSCIジャパンETF（日本株の夜間先行指標）
        "TNX": "^TNX",      # 米国10年債利回り
        "CL": "CL=F",       # WTI原油先物
        "GOLD": "GC=F",     # 金先物（リスクオフ・資源指標）
        "COPPER": "HG=F",   # 銅先物（電線・商社・世界景気先行指標）
        "VIX": "^VIX",      # VIX恐怖指数
    }
    macro_dfs = {}
    print("マクロ経済・グローバル先行指標データを取得中...", flush=True)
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
    【精度向上】ロバストな中央値ベースの日次変動幅を用いた動的トリプルバリア法
    外れ値（データ分割境界のノイズ等）に影響されないよう、20日間の「絶対リターンの中央値×1.4826」
    と「20日標準偏差」の小さい方を採用することで、ディフェンシブ株のバリア張り付きを完全に防ぐ。
    """
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values

    ret_series = pd.Series(closes).pct_change()
    # 外れ値を除外したロバスト標準偏差（移動中央値ベース）
    rolling_mad_vol = ret_series.abs().rolling(20).median() * 1.4826
    rolling_std_vol = ret_series.clip(-0.10, 0.10).rolling(20).std()
    daily_vol = (
        pd.concat([rolling_mad_vol, rolling_std_vol], axis=1)
        .min(axis=1)
        .bfill()
        .fillna(0.015)
        .values
    )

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
    """
    【精度向上】日本株特有のテクニカル指標（一目均衡表・52週高値位置・ストキャスティクス）
    および米国夜間ETF(EWJ)・VIXパニックリバウンド交互作用特徴量を追加
    """
    data = pd.DataFrame(index=stock_data.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        data[col] = stock_data[col]

    for name, series in macro_dfs.items():
        combined_idx = data.index.union(series.index).sort_values()
        aligned_series = series.reindex(combined_idx).ffill().bfill()
        data[f"{name}_Close"] = aligned_series.reindex(data.index)

    data = data.dropna()

    # 1. リターン特徴量（異常値を±25%にクリップしてノイズを防止）
    for lag in [1, 2, 3, 5, 10, 20, 60]:
        data[f"Return_{lag}d"] = data["Close"].pct_change(lag).clip(-0.25, 0.25)

    # 2. 移動平均乖離率
    for win in [5, 10, 20, 25, 60, 75]:
        ma = data["Close"].rolling(win).mean()
        data[f"MA{win}_Diff"] = (data["Close"] - ma) / ma

    # 3. 一目均衡表（転換線9日・基準線26日・均衡ギャップ）
    high_9 = data["High"].rolling(9).max()
    low_9 = data["Low"].rolling(9).min()
    tenkan = (high_9 + low_9) / 2.0

    high_26 = data["High"].rolling(26).max()
    low_26 = data["Low"].rolling(26).min()
    kijun = (high_26 + low_26) / 2.0

    data["Ichimoku_Tenkan_Diff"] = (data["Close"] - tenkan) / data["Close"]
    data["Ichimoku_Kijun_Diff"] = (data["Close"] - kijun) / data["Close"]
    data["Ichimoku_TK_Spread"] = (tenkan - kijun) / data["Close"]

    # 4. 52週（240営業日）高値・安値からの位置とストキャスティクス(%K)
    high_240 = data["High"].rolling(240, min_periods=60).max()
    low_240 = data["Low"].rolling(240, min_periods=60).min()
    data["Drawdown_52w_High"] = (data["Close"] - high_240) / high_240
    data["Position_52w_Range"] = (data["Close"] - low_240) / (high_240 - low_240).replace(0, np.nan)

    high_14 = data["High"].rolling(14).max()
    low_14 = data["Low"].rolling(14).min()
    data["Stoch_K_14"] = (data["Close"] - low_14) / (high_14 - low_14).replace(0, np.nan)

    # 5. ローソク足・ギャップ・ATR
    prev_close = data["Close"].shift(1)
    data["Overnight_Gap"] = ((data["Open"] - prev_close) / prev_close).clip(-0.15, 0.15)
    data["Intraday_Return"] = ((data["Close"] - data["Open"]) / data["Open"]).clip(-0.15, 0.15)
    data["High_Low_Range"] = ((data["High"] - data["Low"]) / data["Close"]).clip(0, 0.20)

    tr1 = data["High"] - data["Low"]
    tr2 = (data["High"] - prev_close).abs()
    tr3 = (data["Low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    data["ATR_14_Ratio"] = (true_range / data["Close"]).clip(0, 0.15).rolling(14).mean()

    # 6. ボラティリティ・リスク調整後リターン
    clean_ret_1d = data["Return_1d"].clip(-0.12, 0.12)
    data["Volatility_5d"] = clean_ret_1d.rolling(5).std()
    data["Volatility_20d"] = clean_ret_1d.rolling(20).std()
    data["Volatility_60d"] = clean_ret_1d.rolling(60).std()
    data["Risk_Adj_Return_20d"] = data["Return_20d"] / (data["Volatility_20d"] * np.sqrt(20)).replace(0, np.nan)

    # 7. RSI・MACD・ボリンジャーバンド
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

    # 8. 出来高モメンタム
    vol_ma5 = data["Volume"].rolling(5).mean()
    vol_ma20 = data["Volume"].rolling(20).mean()
    data["Volume_Ratio_MA5"] = data["Volume"] / vol_ma5.replace(0, np.nan)
    data["Volume_Ratio_MA20"] = data["Volume"] / vol_ma20.replace(0, np.nan)

    # 9. グローバル・マクロ指標の変化率・乖離率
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

    # 10. 相対強度＆夜間先行ギャップ交互作用特徴量
    if "Index_Return_1d" in data.columns:
        data["Relative_Strength_1d"] = data["Return_1d"] - data["Index_Return_1d"]
        data["Relative_Strength_5d"] = data["Return_5d"] - data["Index_Return_5d"]

    if "EWJ_Return_1d" in data.columns and "Index_Return_1d" in data.columns:
        # 米国時間の日本株ETF(EWJ)と前日の日経平均の差 ＝ 翌朝のギャップアップ/ダウン先行シグナル
        data["Overnight_US_Japan_Lead"] = data["EWJ_Return_1d"] - data["Index_Return_1d"]

    if "VIX_Return_1d" in data.columns and "US_Return_1d" in data.columns:
        # 恐怖指数急低下×米国株反発の交互作用
        data["VIX_US_Interaction"] = data["US_Return_1d"] - data["VIX_Return_1d"]

    data["DayOfWeek"] = data.index.dayofweek

    exclude_cols = {"Open", "High", "Low", "Close", "Volume"} | {
        f"{name}_Close" for name in macro_dfs.keys()
    }
    feature_cols = [c for c in data.columns if c not in exclude_cols]

    data = data.replace([np.inf, -np.inf], np.nan)

    return data, feature_cols


def compute_time_decay_weights(n_samples, min_weight=0.5, max_weight=1.5):
    """【精度向上】古いデータより直近の市場レジームを重視して学習する時間減衰重み"""
    return np.linspace(min_weight, max_weight, n_samples)


def select_features_and_tune_optuna(
    X_dev, y_dev, max_holding_days=5, n_trials=18, max_features=22
):
    """上位max_features個に特徴量を厳選し、時間減衰重み付きでOptunaチューニング"""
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
        w_tr = compute_time_decay_weights(len(train_idx))
        model = lgb.LGBMClassifier(**base_params)
        model.fit(
            X_dev.iloc[train_idx],
            y_dev.iloc[train_idx],
            sample_weight=w_tr,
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

            w_tr = compute_time_decay_weights(len(train_idx))
            clf = lgb.LGBMClassifier(**params)
            clf.fit(
                X_tr,
                y_tr,
                sample_weight=w_tr,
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


def fit_and_predict_ensemble(X_tr, y_tr, X_va, y_va, X_eval_list, best_params, seeds=(42, 100)):
    """
    【精度向上】複数シードのLightGBMモデルを時間減衰重み付きで学習し、
    予測確率をアンサンブル平均することで予測の分散(ブレ)を抑える。
    """
    w_tr = compute_time_decay_weights(len(X_tr))
    ensemble_preds = [np.zeros(len(x_ev)) for x_ev in X_eval_list]

    for seed in seeds:
        params = {**best_params, "random_state": seed}
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        for i, x_ev in enumerate(X_eval_list):
            ensemble_preds[i] += model.predict_proba(x_ev)[:, 1] / len(seeds)

    return ensemble_preds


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
    n_trials=18,
    max_features=22,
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

            val_probs, te_probs = fit_and_predict_ensemble(
                X_tr, y_tr, X_va, y_va, [X_va, X_te], best_params, seeds=(42, 100)
            )
            prob_threshold = float(np.percentile(val_probs, 100 - top_entry_percent))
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

        # 最新日の予測（3シードのアンサンブルでさらに精度強化）
        val_size_final = int(n * 0.15)
        X_tr_final = X_sel.iloc[:-val_size_final]
        y_tr_final = y.iloc[:-val_size_final]
        X_va_final = X_sel.iloc[-val_size_final:]
        y_va_final = y.iloc[-val_size_final:]
        latest_X = data.iloc[[-1]][selected_features]

        final_val_probs, latest_probs = fit_and_predict_ensemble(
            X_tr_final,
            y_tr_final,
            X_va_final,
            y_va_final,
            [X_va_final, latest_X],
            best_params,
            seeds=(42, 100, 2026),
        )
        final_threshold = float(np.percentile(final_val_probs, 100 - top_entry_percent))
        next_prob = float(latest_probs[0])

        # 信頼度フィルタリング（さらに厳選した「買い(超厳選)」ランクも新設）
        is_reliable_model = (auc >= 0.55) and (avg_ret > all_days_ret)
        if next_prob >= final_threshold:
            if is_reliable_model and auc >= 0.60 and win_rate >= 60.0:
                next_pred = "買い(超厳選)"
            elif is_reliable_model and win_rate >= 55.0:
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
        "買い(超厳選)": "🔥 **買い(超厳選)**",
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
    priority_map = {
        "買い(超厳選)": 0,
        "買い(厳選)": 1,
        "買い": 2,
        "様子見": 3,
        "見送り(精度不足)": 4,
    }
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
    4. results/README.md ＆ ルート直下 README.md (GitHub表示用Markdownダッシュボード)
    5. stock_prediction_results_YYYYMMDD.csv (旧YAML互換用)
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
    buy_labels = ["買い(超厳選)", "買い(厳選)", "買い"]
    df_buy = df_results[df_results["最新AI判定"].isin(buy_labels)].copy()
    buy_path = base_dir / "buy_signals_latest.csv"
    df_buy.to_csv(buy_path, index=False, encoding="utf-8-sig")

    # 4. 旧YAML互換用のルート直下CSV
    root_compat_path = Path.cwd() / f"stock_prediction_results_{today_str}.csv"
    df_results.to_csv(root_compat_path, index=False, encoding="utf-8-sig")

    # 5. GitHub表示用 Markdownダッシュボード (results/README.md ＆ トップ画面のREADME.md)
    super_buy_count = int((df_results["最新AI判定"] == "買い(超厳選)").sum())
    strict_buy_count = int((df_results["最新AI判定"] == "買い(厳選)").sum())
    normal_buy_count = int((df_results["最新AI判定"] == "買い").sum())
    avg_auc = float(df_results["AUC"].mean())
    high_auc_count = int((df_results["AUC"] >= 0.60).sum())

    # セクター別平均AUCランキング（上位5セクター）
    sector_summary = (
        df_results.groupby("セクター")
        .agg(
            銘柄数=("銘柄コード", "count"),
            平均AUC=("AUC", lambda s: round(s.mean(), 4)),
            平均勝率=("勝率(%)", lambda s: round(s.mean(), 1)),
            買いシグナル数=("最新AI判定", lambda s: int(s.isin(buy_labels).sum())),
        )
        .sort_values(by="平均AUC", ascending=False)
        .reset_index()
    )

    md_content = "\n".join([
        "# 📈 AI株価予測ダッシュボード（東証プライム主力80銘柄・22セクター）",
        "",
        f"**最終更新日時:** `{datetime_disp}`  ",
        "**モデル仕様:** ロバスト動的トリプルバリア法（最大保有5営業日） × 時間減衰重み付きLightGBMアンサンブル（77特徴量→上位22個厳選・Optuna最適化） × Walk-Forward検証",
        "",
        "## 📌 本日のサマリー",
        f"- **解析完了銘柄数:** {len(df_results)} 銘柄",
        f"- **🔥 買い(超厳選) シグナル:** **{super_buy_count} 銘柄** （AUC 0.60以上 ＆ 勝率60%以上 ＆ 毎日平均より高リターン）",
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
        "## 🏆 セクター別AI予測適合度（平均AUC順）",
        "",
        df_to_markdown_table(sector_summary),
        "",
        "---",
        "",
        "## 📊 全80銘柄バックテスト・予測結果一覧（AI判定・AUC順）",
        "",
        df_to_markdown_table(df_results),
        "",
        "---",
        "### 📁 保存ファイル構成 (`results/` ディレクトリ)",
        "- `results/buy_signals_latest.csv` : 最新日の「買い」シグナル銘柄のみのCSV",
        "- `results/latest_prediction.csv` : 最新日の全80銘柄の結果CSV",
        f"- `results/{month_str}/stock_prediction_{today_str}.csv` : 日次アーカイブCSV",
    ])

    readme_results_path = base_dir / "README.md"
    readme_results_path.write_text(md_content, encoding="utf-8")

    readme_root_path = Path.cwd() / "README.md"
    readme_root_path.write_text(md_content, encoding="utf-8")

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
    n_trials = 18
    max_features = 22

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
        print("【 80銘柄一括バックテスト・予測結果一覧（ロバスト動的バリア × 時間減衰アンサンブル × 夜間先行指標） 】", flush=True)
        print("=" * 140, flush=True)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1400)
        print(df_results.to_string(index=False), flush=True)
        print("=" * 140, flush=True)

        save_organized_results(df_results, stage_git=True)
    else:
        print("有効な結果が得られませんでした。", flush=True)


if __name__ == "__main__":
    main()
