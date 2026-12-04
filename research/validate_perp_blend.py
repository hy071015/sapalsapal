"""우리 모델(아침 예측, 야간선물 포함 전) 시작가 + 바이낸스 선물 신호를 섞으면 더 좋아지나 (워크포워드)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "predictor"))
import build as B  # noqa: E402

PERP = {"samsung": "samsung_bn", "hynix": "hynix_bn", "hyundai": "hyundai_bn", "kospi": "kospi_ewy_bn", "semco": "semco_ewy_bn"}
daily = B.fetch_daily(sorted({t for a in B.ASSETS for t in a["drivers"]} | set(B.COMMON) | {"EWY", "^KS11"} | {a["ticker"] for a in B.ASSETS}))
for a in B.ASSETS:
    if a.get("kis_index"):
        daily[a["ticker"]] = B.load_index_daily(a)
    else:
        B.patch_stock_daily(a, daily)
night, _ = B.load_night(B.now_kst())
for a in B.ASSETS:
    kr = B.clean_korean(daily[a["ticker"]])
    df, f_m, f_e, nd = B.build_frame(kr, a["drivers"], daily)
    need = B.TARGETS + ["base_hi", "base_lo"]
    vm = df.iloc[:-1].dropna(subset=f_m + need)
    wf = B.walk_forward(vm, f_m)
    df["night"] = night.reindex(df.index)
    vn = df.iloc[:-1].dropna(subset=f_m + need + ["night"])
    wfn = B.walk_forward(vn, f_m + ["night"]) if len(vn) > 260 else None
    r = pd.read_csv(ROOT / f"research/perp_{PERP[a['id']]}.csv", index_col=0, parse_dates=True)
    r.index = pd.to_datetime(r.index.date)
    x = r.join(wf[["p_gap"]], how="inner")
    if wfn is not None:
        x = x.join(wfn[["p_gap"]].rename(columns={"p_gap": "p_gapn"}), how="left")
    x = x.dropna(subset=["p_gap"])
    preds = []
    for i in range(len(x)):
        tr = x.iloc[max(0, i - 120):i]
        if len(tr) < 25:
            preds.append(np.nan)
            continue
        X = np.c_[tr.p_gap, tr.sig]
        coef = np.linalg.lstsq(X.T @ X + 1e-6 * np.eye(2), X.T @ tr.gap, rcond=None)[0]
        preds.append(coef @ [x.p_gap.iloc[i], x.sig.iloc[i]])
    x["blend"] = preds
    ev = x.dropna(subset=["blend"])
    m = lambda c: (ev.gap - ev[c]).abs().mean() * 100  # noqa: E731
    line = f"{a['name']:6s} {len(ev):3d}일  모델 {m('p_gap'):.2f}%"
    if "p_gapn" in ev and ev.p_gapn.notna().all():
        line += f" / 모델+야간선물 {m('p_gapn'):.2f}%"
    line += f" / 선물신호 {m('sig'):.2f}% / 섞기 {m('blend'):.2f}%"
    wk = ev[ev.wk]
    line += f" | 월요일 {len(wk)}일: 모델 {(wk.gap - wk.p_gap).abs().mean() * 100:.2f}% 섞기 {(wk.gap - wk.blend).abs().mean() * 100:.2f}% 신호 {(wk.gap - wk.sig).abs().mean() * 100:.2f}%"
    print(line)
