"""검색 노출용: 날짜별 '예측 vs 실제' 글 페이지 + RSS + 사이트맵을 매 실행마다 다시 만들어요.

- site/daily/YYYY-MM-DD.html : 그날 9:30 예측과 실제 결과를 글로 (자바스크립트 없이 읽힘)
- site/daily/index.html      : 날짜별 목록
- site/rss.xml               : 최근 30개 (네이버 서치어드바이저 'RSS 제출'용)
- site/sitemap.xml           : 메인 + 목록 + 날짜별 페이지 전부
"""
from __future__ import annotations

import datetime as dt
import html
from email.utils import format_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
BASE = "https://sapalsapal.com"
KST = ZoneInfo("Asia/Seoul")
DAYS = "월화수목금토일"

CSS = """
:root{--bg:#F4F5F8;--card:#fff;--text:#1A1F29;--muted:#5B6472;--line:#E3E6EB;--up:#E5484D;--down:#2F6FEB;--ok:#1F9D55}
@media (prefers-color-scheme:dark){:root{--bg:#0D1117;--card:#161B22;--text:#E6E9EE;--muted:#9AA3AE;--line:#2A313C;--up:#FF5A5F;--down:#5B9BFF;--ok:#3FB950}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:'Noto Sans KR',system-ui,-apple-system,sans-serif;line-height:1.7}
.wrap{max-width:860px;margin:0 auto;padding:24px 16px 48px}a{color:var(--down)}h1{font-size:24px;line-height:1.4;margin:8px 0 6px}
h2{font-size:17px;margin:26px 0 8px}.muted{color:var(--muted);font-size:14px}.top a{font-weight:800;text-decoration:none;color:var(--text)}
.top a span{color:var(--up)}table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:14px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:12px}.up{color:var(--up)}.down{color:var(--down)}.ok{color:var(--ok);font-weight:700}
.scroll{overflow-x:auto}.cta{display:inline-block;margin-top:18px;padding:10px 16px;border-radius:10px;background:var(--text);color:var(--bg);text-decoration:none;font-weight:700}
ul.list{padding-left:18px}footer{margin-top:32px;font-size:12px;color:var(--muted)}
"""


def fmt(v, d):
    return f"{v:,.{d}f}"


def kday(day):
    d = dt.date.fromisoformat(day)
    return f"{d.year}년 {d.month}월 {d.day}일({DAYS[d.weekday()]})"


def page(title, desc, url, body):
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><meta name="description" content="{html.escape(desc)}">
<link rel="canonical" href="{url}"><link rel="icon" type="image/svg+xml" href="/favicon.svg">
<meta property="og:title" content="{html.escape(title)}"><meta property="og:description" content="{html.escape(desc)}">
<meta property="og:url" content="{url}"><meta property="og:image" content="{BASE}/og.png"><meta property="og:type" content="article">
<link rel="alternate" type="application/rss+xml" title="사팔사팔" href="{BASE}/rss.xml">
<style>{CSS}</style></head><body><div class="wrap">
<div class="top"><a href="/">사팔<span>사팔</span></a> <span class="muted">· 오늘 주가의 머리와 발바닥 예측</span></div>
{body}
<footer>본 페이지의 수치는 통계 모델로 계산한 참고용 정보이며 투자 권유나 매매 추천이 아닙니다. 가격은 KRX 정규장(09:00~15:30) 기준이에요.
VKOSPI 출처: 한국거래소 통계정보.<br>제휴 제안 &amp; 광고 문의 <a href="mailto:sapalsapal.kospi@gmail.com">sapalsapal.kospi@gmail.com</a></footer>
</div><script type='module' src='https://static.cloudflareinsights.com/beacon.min.js' data-cf-beacon='{{"token": "55f1c274ae1f44a8b2efd8fc8debf4d4"}}'></script></body></html>
"""


LEGACY = dict(id="kospi200", name="코스피200", decimals=2)  # 2026-12-02까지 맨 위 지수 (12-03부터 코스피)


def day_rows(rec, assets):
    rows = []
    if "kospi" not in rec and "kospi200" in rec:  # 옛날 날짜는 코스피200으로
        assets = [LEGACY] + [a for a in assets if a["id"] != "kospi"]
    for a in assets:
        x = rec.get(a["id"], {})
        if x.get("open"):
            rows.append((a, x["open"], x.get("actual")))
    return rows


def summary_line(rows):
    """설명·RSS용 한 줄 요약"""
    parts = []
    for a, o, act in rows:
        d = a["decimals"]
        s = f"{a['name']} 상방 {fmt(o['high'], d)}·하방 {fmt(o['low'], d)}"
        if act:
            s += f"(실제 고가 {fmt(act['high'], d)}·저가 {fmt(act['low'], d)})"
        parts.append(s)
    return ", ".join(parts)


def day_page(day, rows):
    has_act = all(act for _, _, act in rows)
    title = f"{kday(day)} 코스피·삼성전자·SK하이닉스 고가·저가 예측" + (" vs 실제 결과" if has_act else "") + " | 사팔사팔"
    desc = f"{kday(day)} 9:30 예측: " + summary_line(rows)
    trs = []
    notes = []
    for a, o, act in rows:
        d = a["decimals"]
        chg = (o["open"] / o["prev_close"] - 1) * 100
        cells = [f"<td><b>{a['name']}</b></td>", f"<td>{fmt(o['prev_close'], d)}</td>",
                 f"<td class=\"{'up' if chg > 0 else 'down' if chg < 0 else ''}\">{fmt(o['open'], d)} ({chg:+.2f}%)</td>",
                 f"<td class=\"up\">{fmt(o['high'], d)}</td>", f"<td class=\"down\">{fmt(o['low'], d)}</td>"]
        if act:
            dh, dl = (act["high"] / o["high"] - 1) * 100, (act["low"] / o["low"] - 1) * 100
            cl = (act["close"] / o["prev_close"] - 1) * 100
            inside = o["band_low"] <= act["low"] and act["high"] <= o["band_high"]
            cells += [f"<td>{fmt(act['high'], d)} <span class=\"{'ok' if abs(dh) <= 0.3 else 'muted'}\">({dh:+.2f}%)</span></td>",
                      f"<td>{fmt(act['low'], d)} <span class=\"{'ok' if abs(dl) <= 0.3 else 'muted'}\">({dl:+.2f}%)</span></td>",
                      f"<td class=\"{'up' if cl > 0 else 'down' if cl < 0 else ''}\">{fmt(act['close'], d)} ({cl:+.2f}%)</td>",
                      f"<td>{'<span class=ok>안</span>' if inside else '벗어남'}</td>"]
            for lab, v, p, q in (("고가", dh, o["high"], act["high"]), ("저가", dl, o["low"], act["low"])):
                if abs(v) <= 0.3:
                    notes.append(f"{a['name']} {lab}: 예측 {fmt(p, d)} → 실제 {fmt(q, d)} (차이 {v:+.2f}%)")
        trs.append("<tr>" + "".join(cells) + "</tr>")
    head = "<th>종목</th><th>전일 종가</th><th>시작가</th><th>예측 상방</th><th>예측 하방</th>"
    if has_act:
        head += "<th>실제 고가</th><th>실제 저가</th><th>종가</th><th>최대 범위</th>"
    body = f"""
<h1>{kday(day)} 고가·저가 예측{' vs 실제 결과' if has_act else ''}</h1>
<p class="muted">사팔사팔이 {kday(day)} 9:30에 시작가와 장 초반 30분 움직임을 보고 계산한 오늘의 상방(예상 고가)·하방(예상 저가){'과 장 마감 실제 결과예요' if has_act else '이에요. 장 마감 후 실제 결과가 추가돼요'}.</p>
<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>
{('<h2>거의 맞힌 예측 (차이 0.3% 이내)</h2><ul class="list">' + ''.join(f'<li>{html.escape(n)}</li>' for n in notes) + '</ul>') if notes else ''}
<h2>이 숫자는 어떻게 계산하나요?</h2>
<p>밤사이 미국 시장(나스닥·S&amp;P500 선물, 반도체지수, 한국 ETF), 미국 공포지수(VIX), 원/달러 환율, 코스피 공포지수(VKOSPI), 최근 변동폭,
그리고 9:00~9:30 장 초반 실제 움직임을 통계 모델에 넣어 계산해요. 상방·하방은 '가장 흔한 고가·저가(중앙값)'라서 원래 절반 정도의 날은 넘어가요.
최대 범위는 하루 전체가 들어올 것으로 보는 넓은 범위예요.</p>
<a class="cta" href="/">오늘 예측 보러 가기 →</a>
<p class="muted" style="margin-top:14px"><a href="/daily/">지난 예측 결과 전체 보기</a></p>
"""
    return title, desc, body


def make(log, assets):
    """build.py에서 호출. 9:30 예측이 있는 모든 날짜로 페이지·RSS·사이트맵을 다시 만들어요."""
    out = SITE / "daily"
    out.mkdir(parents=True, exist_ok=True)
    # 종목 구성이 바뀐 날(2026-12-03 코스피200 → 코스피)에도 지난 페이지가 빠지지 않게 '대부분 있으면' 포함
    days = sorted((d for d, rec in log.items() if len(day_rows(rec, assets)) >= len(assets) - 1), reverse=True)
    items = []
    for day in days:
        rows = day_rows(log[day], assets)
        title, desc, body = day_page(day, rows)
        url = f"{BASE}/daily/{day}.html"
        (out / f"{day}.html").write_text(page(title, desc, url, body), encoding="utf-8")
        items.append((day, title, desc, url))
    lis = "".join(f'<li><a href="/daily/{d}.html">{kday(d)} 예측{" vs 실제" if all(x for _, _, x in day_rows(log[d], assets)) else ""}</a></li>'
                  for d in days)
    (out / "index.html").write_text(page(
        "지난 고가·저가 예측과 실제 결과 모음 | 사팔사팔",
        "사팔사팔이 매일 9:30에 예측한 코스피·삼성전자·SK하이닉스·삼성전기·현대차의 상방·하방과 실제 결과를 날짜별로 모았어요.",
        f"{BASE}/daily/",
        f"<h1>지난 예측과 실제 결과</h1><p class=\"muted\">틀린 날도 전부 그대로 남겨둬요.</p><ul class=\"list\">{lis}</ul>"
        '<a class="cta" href="/">오늘 예측 보러 가기 →</a>'), encoding="utf-8")

    now = dt.datetime.now(KST)
    rss_items = "".join(
        f"<item><title>{html.escape(t)}</title><link>{u}</link><guid isPermaLink=\"true\">{u}</guid>"
        f"<pubDate>{format_datetime(dt.datetime.combine(dt.date.fromisoformat(d), dt.time(16, 20), KST))}</pubDate>"
        f"<description>{html.escape(ds)}</description></item>" for d, t, ds, u in items[:30])
    (SITE / "rss.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel>'
        f"<title>사팔사팔 - 오늘 고가·저가 예측</title><link>{BASE}/</link>"
        "<description>매일 9:30 코스피·삼성전자·SK하이닉스·삼성전기·현대차의 오늘 고가·저가 예측과 실제 결과</description>"
        f"<language>ko</language><lastBuildDate>{format_datetime(now)}</lastBuildDate>{rss_items}</channel></rss>\n", encoding="utf-8")

    urls = [(f"{BASE}/", now.date().isoformat(), "daily", "1.0"), (f"{BASE}/daily/", now.date().isoformat(), "daily", "0.8")]
    urls += [(f"{BASE}/stock.html?s={a['id']}", now.date().isoformat(), "daily", "0.9") for a in assets]  # 종목 페이지
    urls += [(u, d, "weekly", "0.6") for d, _, _, u in items]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{u}</loc><lastmod>{m}</lastmod><changefreq>{c}</changefreq><priority>{p}</priority></url>\n"
                  for u, m, c, p in urls) + "</urlset>\n", encoding="utf-8")
    return len(items)


if __name__ == "__main__":
    import json
    log = json.loads((SITE / "log.json").read_text(encoding="utf-8-sig"))
    data = json.loads((SITE / "data.json").read_text(encoding="utf-8-sig"))
    print("날짜별 페이지", make(log, data["assets"]), "개")
