"""
金価格予測Webアプリ v3 (Flask + NumPy + FRED API)
=================================================
実行: python app.py
ブラウザで http://localhost:5000 を開く

v3 での追加点:
  - FRED API からインフレ率・USD強度をリアルタイム取得
  - 取得失敗時はフォールバック値で動作継続 (アプリが止まらない)
  - /api/macro エンドポイントを追加 (ページ読み込み時に自動取得)
"""

from flask import Flask, render_template, jsonify, request
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta

# FRED APIクライアントをインポート
from fred_client import get_macro_data

app = Flask(__name__)

# ============================================================
# 定数
# ============================================================

BASE_PRICE = 3248
BASE_DATE = datetime(2026, 4, 18)

# 過去10年分の月次価格シード (2016年1月〜2026年4月)
SEED_PRICES = np.array([
    1820, 1890, 1920, 1750, 1800, 1950,
    2000, 1980, 2050, 2100, 2200, 2150,
    2300, 2250, 2400, 2350, 2500, 2450,
    2600, 2550, 2700, 2650, 2800, 2900,
    3000, 2950, 3100, 3050, 3200, 3150, 3248
], dtype=float)

# インフレ率・USD強度のシード (多変数回帰モデルの学習データ用)
INFLATION_SEED = np.array([
    1.5, 1.8, 2.0, 2.1, 2.3, 2.5,
    2.7, 2.6, 3.0, 3.5, 4.0, 5.0,
    6.5, 7.0, 8.0, 7.5, 6.0, 5.0,
    4.5, 4.0, 3.8, 3.5, 3.3, 3.2,
    3.4, 3.3, 3.5, 3.4, 3.6, 3.5, 3.5
], dtype=float)

USD_SEED = np.array([
    98,  99, 100, 102, 103, 101,
    100, 102, 104, 106, 108, 107,
    106, 105, 104, 103, 102, 101,
    103, 104, 105, 106, 105, 104,
    103, 102, 103, 104, 103, 103, 103
], dtype=float)


# ============================================================
# ヘルパー関数
# ============================================================

def _label(base: datetime, delta_months: int, forward: bool = False) -> str:
    """日付ラベルを生成する (例: "26年4月")"""
    if forward:
        d = base + relativedelta(months=delta_months)
    else:
        d = base - relativedelta(months=delta_months)
    return d.strftime("%y年%-m月")


def generate_historical(years: int) -> tuple[list[str], list[float]]:
    """
    過去データを生成する
    シードデータを線形補間 + 周期ノイズで月次価格系列を作成する
    """
    months = years * 12
    labels, data = [], []

    for i in range(months, -1, -1):
        labels.append(_label(BASE_DATE, i))

        t = (months - i) / months
        idx = min(int(t * (len(SEED_PRICES) - 1)), len(SEED_PRICES) - 2)
        frac = t * (len(SEED_PRICES) - 1) - idx
        interp = SEED_PRICES[idx] + \
            (SEED_PRICES[idx + 1] - SEED_PRICES[idx]) * frac
        noise = np.sin(i * 0.7) * 40 + np.sin(i * 2.3) * 20
        data.append(float(round(interp + noise)))

    return labels, data


# ============================================================
# 予測アルゴリズム (3種類)
# ============================================================

def _forecast_linear(hist_prices, inflation, usd, forecast_months=12):
    """線形回帰予測: np.polyfit で傾きを推定しマクロ経済値で補正"""
    n = len(hist_prices)
    t = np.arange(n)
    coeffs = np.polyfit(t, hist_prices, 1)
    slope, intercept = coeffs
    residuals = hist_prices - np.polyval(coeffs, t)
    std_base = np.std(residuals)

    inflation_adj = 1.0 + (inflation - 3.0) * 0.04
    usd_adj = 1.0 - (usd - 103.0) * 0.005
    adj_slope = slope * inflation_adj * usd_adj

    forecast = np.array([intercept + adj_slope * (n + i)
                        for i in range(1, forecast_months + 1)])
    std_err = np.array([std_base * np.sqrt(1 + i / n)
                       for i in range(1, forecast_months + 1)])
    return forecast, std_err


def _forecast_ema(hist_prices, inflation, usd, forecast_months=12, alpha=0.3):
    """EMA予測: 指数平滑化で直近トレンドを重視"""
    ema = np.zeros(len(hist_prices))
    ema[0] = hist_prices[0]
    for i in range(1, len(hist_prices)):
        ema[i] = alpha * hist_prices[i] + (1 - alpha) * ema[i - 1]

    recent_n = min(12, len(ema))
    recent_coeffs = np.polyfit(np.arange(recent_n), ema[-recent_n:], 1)
    recent_slope = recent_coeffs[0]

    inflation_adj = 1.0 + (inflation - 3.0) * 0.05
    usd_adj = 1.0 - (usd - 103.0) * 0.006
    adj_slope = recent_slope * inflation_adj * usd_adj

    last_ema = ema[-1]
    forecast = np.array(
        [last_ema + adj_slope * i for i in range(1, forecast_months + 1)])
    residuals = hist_prices[-recent_n:] - ema[-recent_n:]
    std_base = np.std(residuals)
    std_err = np.array([std_base * (1 + i * 0.05)
                       for i in range(1, forecast_months + 1)])
    return forecast, std_err


def _forecast_multivariate(hist_prices, hist_inflation, hist_usd,
                           target_inflation, target_usd, forecast_months=12):
    """多変数線形回帰: [時間, インフレ率, USD強度] で係数推定"""
    n = len(hist_prices)
    t = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), t, hist_inflation[:n], hist_usd[:n]])

    try:
        beta = np.linalg.lstsq(X, hist_prices, rcond=None)[0]
    except np.linalg.LinAlgError:
        return _forecast_linear(hist_prices, target_inflation, target_usd, forecast_months)

    forecast = np.array([
        beta[0] + beta[1] * (n + i) + beta[2] *
        target_inflation + beta[3] * target_usd
        for i in range(1, forecast_months + 1)
    ])
    residuals = hist_prices - X @ beta
    std_base = np.std(residuals)
    std_err = np.array([std_base * np.sqrt(1 + i / n)
                       for i in range(1, forecast_months + 1)])
    return forecast, std_err


# ============================================================
# ルーティング
# ============================================================

@app.route("/")
def index():
    """トップページ"""
    return render_template("index.html", base_price=f"{BASE_PRICE:,}")


@app.route("/api/macro")
def macro_data():
    """
    FRED API からリアルタイムのマクロ経済データを返すエンドポイント
    ページ読み込み時にフロントエンドが呼び出し、スライダーの初期値に使う

    レスポンス例:
        {
            "inflation": 3.2,
            "inflation_date": "2026年3月",
            "usd": 104.5,
            "usd_date": "2026年4月18日",
            "source": "FRED API",
            "error": null
        }
    """
    data = get_macro_data()
    return jsonify(data)


@app.route("/api/chart")
def chart_data():
    """
    チャートデータ API
    クエリパラメータ: years / model / inflation / usd
    """
    years = int(request.args.get("years", 3))
    model = request.args.get("model", "ema")
    inflation = float(request.args.get("inflation", 3.5))
    usd = float(request.args.get("usd", 103))

    hist_labels, hist_data = generate_historical(years)
    hist_arr = np.array(hist_data, dtype=float)
    fc_labels = [_label(BASE_DATE, i, forward=True) for i in range(1, 13)]

    if model == "linear":
        fc_arr, std_err = _forecast_linear(hist_arr, inflation, usd)
        model_name = "線形回帰 (最小二乗法)"
    elif model == "ema":
        fc_arr, std_err = _forecast_ema(hist_arr, inflation, usd)
        model_name = "EMA (指数移動平均)"
    else:
        n = len(hist_arr)
        infl_hist = np.interp(np.linspace(0, len(INFLATION_SEED)-1, n),
                              np.arange(len(INFLATION_SEED)), INFLATION_SEED)
        usd_hist = np.interp(np.linspace(0, len(USD_SEED)-1, n),
                             np.arange(len(USD_SEED)), USD_SEED)
        fc_arr, std_err = _forecast_multivariate(
            hist_arr, infl_hist, usd_hist, inflation, usd)
        model_name = "多変数回帰 (インフレ率・USD)"

    fc_upper = (fc_arr + 1.96 * std_err).round().astype(int).tolist()
    fc_lower = (fc_arr - 1.96 * std_err).round().astype(int).tolist()
    fc_data = fc_arr.round().astype(int).tolist()

    pred_1m = fc_data[0]
    pred_12m = fc_data[11]
    ch_1m = round((pred_1m - BASE_PRICE) / BASE_PRICE * 100, 1)
    ch_12m = round((pred_12m - BASE_PRICE) / BASE_PRICE * 100, 1)

    eval_n = min(24, len(hist_arr))
    t_eval = np.arange(len(hist_arr))
    coeffs = np.polyfit(t_eval, hist_arr, 1)
    fitted = np.polyval(coeffs, t_eval[-eval_n:])
    rmse = float(np.sqrt(np.mean((hist_arr[-eval_n:] - fitted) ** 2)))

    rate_label = "高い (強気)" if inflation > 5 else (
        "中程度" if inflation > 3 else "低い")
    rate_pct = int(inflation / 10 * 100)
    usd_pct = int((120 - usd) / 40 * 100)
    sentiment = "強気" if usd < 100 else ("中立" if usd < 110 else "弱気")

    return jsonify({
        "hist_labels": hist_labels,
        "hist_data": [int(v) for v in hist_data],
        "fc_labels": fc_labels,
        "fc_data": fc_data,
        "fc_upper": fc_upper,
        "fc_lower": fc_lower,
        "pred_1m": pred_1m,
        "pred_12m": pred_12m,
        "ch_1m": ch_1m,
        "ch_12m": ch_12m,
        "model_name": model_name,
        "rmse": round(rmse, 1),
        "factors": {
            "rate_label": rate_label,
            "rate_pct": rate_pct,
            "sentiment_label": sentiment,
            "sentiment_pct": usd_pct,
        },
    })


if __name__ == "__main__":
    app.run(debug=True)
