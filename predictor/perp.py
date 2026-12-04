"""해외 무기한 선물(24시간·주말에도 거래)로 다음 거래일 시작가 신호.
신호 = 지금(또는 시작 직전 08:50) 선물 가격 ÷ 직전 거래일 15:30 선물 가격 - 1.
1순위 바이낸스(SAMSUNGUSDT 등, 2026-06 상장), 안 되면 하이퍼리퀴드(xyz:SMSN 등). 공개 시세라 키가 필요 없어요.
2026-12-05 검증(약 100거래일): 시작가 오차 삼성 2.15→0.89%, 하이닉스 2.43→0.99%, 현대차 1.21→0.63%,
코스피(EWY) 1.38→0.82%, 삼성전기(EWY로 대신) 2.98→1.83%. 월요일(주말 지난 뒤)도 비슷하게 개선."""
import datetime as dt
import json
import time

import pandas as pd
import requests

KST = dt.timezone(dt.timedelta(hours=9))
# 종목 → (바이낸스 심볼, 하이퍼리퀴드 코인)
SOURCES = {
    "kospi": ("EWYUSDT", "xyz:EWY"),
    "samsung": ("SAMSUNGUSDT", "xyz:SMSN"),
    "hynix": ("SKHYNIXUSDT", "xyz:SKHX"),  # xyz:SKHY는 다른 상품 (2026-12-05 확인)
    "semco": ("EWYUSDT", "xyz:EWY"),      # 삼성전기는 선물이 없어 한국 ETF(EWY)로 대신
    "hyundai": ("HYUNDAIUSDT", "xyz:HYUNDAI"),
}
NAMES = {"EWYUSDT": "한국 ETF(EWY)", "SAMSUNGUSDT": "삼성전자", "SKHYNIXUSDT": "SK하이닉스", "HYUNDAIUSDT": "현대차"}


def _ms(ts):
    return int(ts.timestamp() * 1000)


def _binance(sym, ts=None):
    if ts is None:
        r = requests.get("https://fapi.binance.com/fapi/v1/ticker/price", params=dict(symbol=sym), timeout=10)
        r.raise_for_status()
        return float(r.json()["price"])
    r = requests.get("https://fapi.binance.com/fapi/v1/klines",
                     params=dict(symbol=sym, interval="15m", endTime=_ms(ts) - 1, limit=1), timeout=10)
    r.raise_for_status()
    k = r.json()
    if not k or ts.timestamp() * 1000 - (k[-1][0] + 15 * 60000) > 2 * 3600e3:
        return None
    return float(k[-1][4])


def _hyper(coin, ts=None):
    end = ts or pd.Timestamp.now(tz=KST)
    r = requests.post("https://api.hyperliquid.xyz/info", json=dict(type="candleSnapshot", req=dict(
        coin=coin, interval="15m", startTime=_ms(end) - 3 * 3600 * 1000, endTime=_ms(end) - 1)), timeout=10)
    r.raise_for_status()
    k = [c for c in r.json() if ts is None or c["T"] < _ms(ts)]
    return float(k[-1]["c"]) if k else None


def price(aid, ts=None):
    """선물 가격 (ts=None 이면 지금, 아니면 그 시각 직전 15분봉 종가). (가격, 출처) 또는 (None, None)."""
    bn, hl = SOURCES[aid]
    for name, f, s in (("바이낸스", _binance, bn), ("하이퍼리퀴드", _hyper, hl)):
        try:
            p = f(s, ts)
            if p:
                return p, name
        except Exception:  # noqa: BLE001
            continue
    return None, None


def signal(aid, prev_day, upto=None):
    """직전 거래일 15:30 → upto(없으면 지금) 선물 수익률. 같은 출처끼리만 비교."""
    t0 = pd.Timestamp(prev_day).tz_localize(KST) + pd.Timedelta(hours=15, minutes=30)
    bn, hl = SOURCES[aid]
    for name, f, s in (("바이낸스", _binance, bn), ("하이퍼리퀴드", _hyper, hl)):
        try:
            a, b = f(s, t0), f(s, upto)
            if a and b:
                return b / a - 1, name
        except Exception:  # noqa: BLE001
            continue
    return None, None


def refs(aid, prev_day):
    """사이트 실시간 계산용: 직전 거래일 15:30 선물 가격 (출처별)."""
    t0 = pd.Timestamp(prev_day).tz_localize(KST) + pd.Timedelta(hours=15, minutes=30)
    bn, hl = SOURCES[aid]
    out = dict(bn=bn, hl=hl)
    for key, f, s in (("bn_ref", _binance, bn), ("hl_ref", _hyper, hl)):
        try:
            out[key] = f(s, t0)
        except Exception:  # noqa: BLE001
            out[key] = None
    return out


def update_history(path, days):
    """지난 거래일들의 '시작 직전(08:50) 신호'를 기록 (모델 기울기 학습용). days = [(직전 거래일, 그날)]."""
    hist = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    changed = False
    for aid in SOURCES:
        h = hist.setdefault(aid, {})
        for prev, day in days:
            k = day.strftime("%Y-%m-%d")
            if k in h:
                continue
            s, _ = signal(aid, prev, pd.Timestamp(day).tz_localize(KST) + pd.Timedelta(hours=8, minutes=50))
            if s is not None:
                h[k] = round(s, 6)
                changed = True
            time.sleep(.1)
    if changed:
        path.write_text(json.dumps(hist, indent=0), encoding="utf-8")
    return hist
