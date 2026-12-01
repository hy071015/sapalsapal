"""코스피200 야간선물(전날 18:00~당일 05:00) 종가가 다음 날 시작가(갭) 예측을 개선하는지 검증."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(r"C:\Users\hy071\OneDrive\바탕 화면\파이썬'")
os.environ["SAPAL_DATA_DIR"] = str(ROOT / "data_repo")
sys.path.insert(0, str(ROOT / "predictor"))
import build as B

def num(x):
    try: return float(str(x).replace(",", ""))
    except ValueError: return np.nan

rows = {}
for f in sorted((ROOT / "data_private/krx_api/drv_fut_bydd_trd").glob("*.json")):
    r = [x for x in json.loads(f.read_text(encoding="utf-8")) if x["PROD_NM"] == "코스피200 선물" and " F " in x["ISU_NM"]]
    reg = [x for x in r if x.get("MKT_NM") == "정규"]; ngt = [x for x in r if x.get("MKT_NM") == "야간"]
    if not reg: continue
    front = max(reg, key=lambda x: num(x["ACC_TRDVOL"])); code = front["ISU_CD"]
    n = [x for x in ngt if x["ISU_CD"] == code and num(x["TDD_CLSPRC"]) > 0]
    rows[pd.Timestamp(f.stem)] = dict(reg_close=num(front["TDD_CLSPRC"]), reg_open=num(front["TDD_OPNPRC"]),
                                      night_close=num(n[0]["TDD_CLSPRC"]) if n else np.nan,
                                      night_base=num(n[0]["TDD_CLSPRC"]) - num(n[0]["CMPPREVDD_PRC"]) if n else np.nan)
fu = pd.DataFrame(rows).T.sort_index()
fu["night_ret"] = fu.night_close / fu.night_base - 1     # BAS_DD D의 야간 = D-1 저녁~D 05:00, 기준 = D-1 정규 종가
print("야간선물 있는 날:", int(fu.night_ret.notna().sum()), fu.night_ret.dropna().index.min().date(), "~", fu.index.max().date())

daily = B.fetch_daily(sorted({t for a in B.ASSETS for t in a["drivers"]} | set(B.COMMON) | {"EWY"} | {a["ticker"] for a in B.ASSETS[1:]}))
for a in B.ASSETS:
    if a.get("kis_index"): daily[a["ticker"]] = B.load_index_daily(a)
    else: B.patch_stock_daily(a, daily)
    kr = B.clean_korean(daily[a["ticker"]])
    df, f_m, _, _ = B.build_frame(kr, a["drivers"], daily)
    df["night"] = fu.night_ret.reindex(df.index)
    valid = df.iloc[:-1].dropna(subset=f_m + ["night", "gap", "hi", "lo", "cl", "base_hi", "base_lo"])
    if len(valid) < 150: print(a["name"], "자료 부족", len(valid)); continue
    def wf(feats):
        parts = [B.predict_rows(valid.iloc[:i], valid.iloc[i:i + 20], feats) for i in range(100, len(valid), 20)]
        p = pd.concat(parts).join(valid[["gap"]])
        return (p.p_gap - p.gap).abs().mean() * 100, (np.sign(p.p_gap) == np.sign(p.gap)).mean() * 100, len(p)
    m0, d0, n = wf(f_m); m1, d1, _ = wf(f_m + ["night"])
    print(f"[{a['name']}] {n}일 | 시작가 오차 {m0:.3f}% → {m1:.3f}% ({(1-m1/m0)*100:+.1f}%) | 방향 적중 {d0:.1f}% → {d1:.1f}% | 야간선물-갭 상관 {np.corrcoef(valid.night, valid.gap)[0,1]:.2f}")
