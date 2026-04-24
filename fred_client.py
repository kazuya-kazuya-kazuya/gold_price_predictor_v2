"""
fred_client.py
==============
FRED API (米連邦準備銀行) からマクロ経済データを取得するモジュール。

取得するデータ:
  - CPIAUCSL  : 米国消費者物価指数 (月次) → インフレ率の計算に使用
  - DTWEXBGS  : 名目広義ドル指数 (月次, 2006年=100基準)
                → アプリのスライダー範囲 80〜120 に正規化して使用

【修正履歴】
  v1: DTWEXBGS を日次データとして取得しようとしていた (誤り)
      → 実際は月次データのため空レスポンスが返り USD が自動設定されなかった
  v2: sort_order="desc" + observation_start で正しく月次最新値を取得
      → DTWEXBGS の基準値 (2006年=100) をアプリ想定範囲 (80〜120) に線形変換

キャッシュ機能:
  APIの呼び出し回数を減らすため、取得したデータを
  メモリ上に一定時間 (CACHE_TTL秒) キャッシュする。
"""

import os
import time
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

# .env ファイルから環境変数を読み込む
load_dotenv()

# ============================================================
# 定数
# ============================================================

FRED_API_KEY = os.getenv("FRED_API_KEY")
FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

# キャッシュ有効期間: 1時間
CACHE_TTL = 3600

# DTWEXBGS の正規化パラメータ
# 過去データの実績から算出した概算値
#   2006年基準 (=100) → アプリ想定の103付近に対応
#   範囲: 実績は概ね 95〜130 → アプリの 80〜120 に線形マッピング
DTWEXBGS_IN_MIN = 95.0   # FRED実績の下限
DTWEXBGS_IN_MAX = 130.0  # FRED実績の上限
APP_USD_MIN = 80.0   # アプリスライダーの下限
APP_USD_MAX = 120.0  # アプリスライダーの上限

# ============================================================
# キャッシュ
# ============================================================
_cache: dict = {}


def _fetch_series(series_id: str, limit: int = 13) -> list[dict]:
    """
    FRED API から指定シリーズのデータを取得する (内部関数)
    -------------------------------------------------------
    引数:
        series_id : FREDのシリーズID (例: "CPIAUCSL")
        limit     : 取得する最新データ数
    戻り値:
        [{"date": "2026-03-01", "value": "314.1"}, ...] 新しい順
    """
    if not FRED_API_KEY:
        raise ValueError(
            "FRED_API_KEY が未設定です。"
            ".env ファイルに FRED_API_KEY=your_key を追記してください。"
        )

    # キャッシュチェック
    now = time.time()
    if series_id in _cache:
        cached = _cache[series_id]
        if now - cached["fetched_at"] < CACHE_TTL:
            print(f"[FRED] キャッシュから返却: {series_id}")
            return cached["data"]

    print(f"[FRED] APIから取得: {series_id}")

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "sort_order": "desc",   # 新しい順
        "limit": limit,
    }

    try:
        resp = requests.get(FRED_BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        raise RuntimeError("FRED APIへの接続がタイムアウトしました。")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"FRED APIリクエスト失敗: {e}")

    body = resp.json()

    if "error_message" in body:
        raise RuntimeError(f"FRED APIエラー: {body['error_message']}")

    # "." (欠損値) を除外
    observations = [
        obs for obs in body.get("observations", [])
        if obs["value"] != "."
    ]

    _cache[series_id] = {"data": observations, "fetched_at": now}
    return observations


def get_inflation_rate() -> tuple[float, str]:
    """
    米国の最新インフレ率 (前年同月比, %) を返す
    -----------------------------------------------
    計算式:
        インフレ率 = (今月CPI - 12ヶ月前CPI) / 12ヶ月前CPI × 100

    戻り値:
        (inflation_rate, date_str)
        例: (3.2, "2026年3月")
    """
    # 18件取得して欠損除外後に確実に13件以上確保する
    # (最新月のCPIは公表タイミングで "." になる場合があるため多めに取得)
    obs = _fetch_series("CPIAUCSL", limit=18)

    if len(obs) < 13:
        raise RuntimeError(
            f"CPIデータが不足しています (取得:{len(obs)}件, 13件必要)。"
            "しばらく待ってから再試行してください。"
        )

    # sort_order=desc なので obs[0]=最新, obs[12]=1年前
    latest = float(obs[0]["value"])
    year_ago = float(obs[12]["value"])
    date = datetime.strptime(obs[0]["date"], "%Y-%m-%d")

    rate = (latest - year_ago) / year_ago * 100
    date_str = date.strftime("%Y年%-m月")

    return round(rate, 2), date_str


def get_usd_strength() -> tuple[float, str]:
    """
    米ドル強度をアプリのスライダー範囲 (80〜120) に正規化して返す
    -----------------------------------------------
    データソース: DTWEXBGS (名目広義ドル指数, 月次, 2006年=100基準)

    【正規化の理由】
      DTWEXBGS の実値は 95〜130 程度の範囲だが、
      アプリのスライダーは 80〜120 を想定している。
      線形変換で対応する:
        app_value = APP_MIN + (raw - IN_MIN) / (IN_MAX - IN_MIN)
                    × (APP_MAX - APP_MIN)

    戻り値:
        (usd_index, date_str)
        例: (103.5, "2026年3月")
    """
    # 月次データ: 最新1件のみ取得
    obs = _fetch_series("DTWEXBGS", limit=1)

    if not obs:
        raise RuntimeError("DTWEXBGS データが取得できませんでした。")

    raw_value = float(obs[0]["value"])
    date = datetime.strptime(obs[0]["date"], "%Y-%m-%d")
    date_str = date.strftime("%Y年%-m月")

    # 線形正規化: FRED実値 → アプリスライダー範囲
    normalized = APP_USD_MIN + (
        (raw_value - DTWEXBGS_IN_MIN)
        / (DTWEXBGS_IN_MAX - DTWEXBGS_IN_MIN)
        * (APP_USD_MAX - APP_USD_MIN)
    )

    # スライダーの範囲にクランプ (念のため)
    normalized = max(APP_USD_MIN, min(APP_USD_MAX, normalized))

    return round(normalized, 1), date_str


def get_macro_data() -> dict:
    """
    インフレ率とUSD強度をまとめて取得する (メイン公開関数)
    -----------------------------------------------
    どちらかの取得に失敗してもフォールバック値で動作継続する。

    戻り値:
        {
            "inflation"      : 3.2,
            "inflation_date" : "2026年3月",
            "usd"            : 103.5,
            "usd_date"       : "2026年3月",
            "source"         : "FRED API" | "fallback",
            "error"          : null | "エラーメッセージ"
        }
    """
    result = {
        "inflation": 3.5,    # フォールバック値
        "inflation_date": "—",
        "usd": 103.0,  # フォールバック値
        "usd_date": "—",
        "source": "fallback",
        "error": None,
    }

    errors = []

    # インフレ率の取得
    try:
        infl, infl_date = get_inflation_rate()
        result["inflation"] = infl
        result["inflation_date"] = infl_date
    except Exception as e:
        errors.append(f"インフレ率: {e}")

    # USD強度の取得
    try:
        usd, usd_date = get_usd_strength()
        result["usd"] = usd
        result["usd_date"] = usd_date
    except Exception as e:
        errors.append(f"USD強度: {e}")

    if not errors:
        result["source"] = "FRED API"
    else:
        result["error"] = " / ".join(errors)

    return result
