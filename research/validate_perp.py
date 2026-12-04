"""해외 무기한 선물(바이낸스·하이퍼리퀴드)로 다음 거래일 시작가 맞히기 검증.
신호 = (시작 직전 08:50 선물 가격 / 직전 거래일 15:30 선물 가격 - 1). 주말·평일 밤 모두.
비교: 0(전일 종가 그대로), 신호 그대로, 신호×기울기(앞 기간으로 학습)."""
import datetime as dt
import json
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

KST = dt.timezone(dt.timedelta(hours=9))


def binance(sym, start="2026-06-02"):
    out, t = [], int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    while True:
        r = requests.get("https://fapi.binance.com/fapi/v1/klines",
                         params=dict(symbol=sym, interval="15m", startTime=t, limit=1500), timeout=20).json()
        if not r:
            break
        out += r
        t = r[-1][0] + 1
        if len(r) < 1500:
            break
        time.sleep(.2)
    s = pd.Series([float(x[4]) for x in out], index=pd.to_datetime([x[0] + 15 * 60000 for x in out], unit="ms", utc=True))
    return s.tz_convert(KST)  # 봉 끝 시각 기준 종가


def hyper(coin, start="2026-06-02"):
    out, t = [], int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    while t < end:
        r = requests.post("https://api.hyperliquid.xyz/info", json=dict(type="candleSnapshot",
                          req=dict(coin=coin, interval="15m", startTime=t, endTime=end)), timeout=20).json()
        if not r:
            break
        out += r
        nt = r[-1]["t"] + 1
        if nt <= t:
            break
        t = nt
        time.sleep(.2)
    s = pd.Series([float(x["c"]) for x in out], index=pd.to_datetime([x["T"] + 1 for x in out], unit="ms", utc=True))
    return s[~s.index.duplicated()].tz_convert(KST)


def at(s, ts):
    v = s[s.index <= ts]
    return float(v.iloc[-1]) if len(v) and (ts - v.index[-1]) < pd.Timedelta(hours=2) else np.nan


def evaluate(name, perp, ticker):
    d = yf.download(ticker, start="2026-05-25", progress=False, auto_adjust=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d = d[(d.Open > 0) & (d.Close > 0)]
    rows = []
    days = list(d.index)
    for p, c in zip(days[:-1], days[1:]):
        t0 = pd.Timestamp(p.date()).tz_localize(KST) + pd.Timedelta(hours=15, minutes=30)
        t1 = pd.Timestamp(c.date()).tz_localize(KST) + pd.Timedelta(hours=8, minutes=50)
        a, b = at(perp, t0), at(perp, t1)
        if np.isnan(a) or np.isnan(b):
            continue
        rows.append(dict(date=c, sig=b / a - 1, gap=d.Open[c] / d.Close[p] - 1, wk=(c - p).days > 1))
    r = pd.DataFrame(rows).set_index("date")
    if len(r) < 30:
        print(name, "자료 부족", len(r))
        return
    # 기울기: 앞 기간 학습 → 뒤 기간 평가 (확장 창)
    pred = []
    for i in range(len(r)):
        tr = r.iloc[max(0, i - 120):i]
        k = float((tr.sig * tr.gap).sum() / (tr.sig ** 2).sum()) if len(tr) >= 20 else 1.0
        pred.append(k * r.sig.iloc[i])
    r["pred"] = pred
    ev = r.iloc[20:]
    for lab, sub in (("전체", ev), ("월요일(주말)", ev[ev.wk])):
        mae0 = (sub.gap.abs()).mean() * 100
        mae1 = ((sub.gap - sub.sig).abs()).mean() * 100
        mae2 = ((sub.gap - sub.pred).abs()).mean() * 100
        hit = (np.sign(sub.sig) == np.sign(sub.gap)).mean() * 100
        print(f"{name:10s} {lab:8s} {len(sub):3d}일  시작가 오차: 그대로 {mae0:.2f}% / 선물 신호 {mae1:.2f}% / 신호×기울기 {mae2:.2f}%  방향 {hit:.0f}%  상관 {sub.sig.corr(sub.gap):.2f}")
    r.to_csv(f"research/perp_{name}.csv")


if __name__ == "__main__":
    tests = [("samsung_bn", lambda: binance("SAMSUNGUSDT"), "005930.KS"),
             ("hynix_bn", lambda: binance("SKHYNIXUSDT"), "000660.KS"),
             ("hyundai_bn", lambda: binance("HYUNDAIUSDT"), "005380.KS"),
             ("kospi_ewy_bn", lambda: binance("EWYUSDT"), "^KS11"),
             ("samsung_hl", lambda: hyper("xyz:SMSN"), "005930.KS"),
             ("hynix_hl", lambda: hyper("xyz:SKHY"), "000660.KS"),
             ("hyundai_hl", lambda: hyper("xyz:HYUNDAI"), "005380.KS"),
             ("kospi_kr200_hl", lambda: hyper("xyz:KR200"), "^KS11"),
             ("semco_ewy_bn", lambda: binance("EWYUSDT"), "009150.KS")]
    for name, f, tk in tests:
        try:
            evaluate(name, f(), tk)
        except Exception as e:  # noqa: BLE001
            print(name, "실패", str(e)[:120])
