"""tickers.csv의 모든 티커를 yfinance로 받아 보고 기간을 확인한다 (2026-11-29).

출력: data/prices/ticker_check.csv (ticker, first, last, n_days, ok)
기간 시작(2024-07-01)보다 늦게 시작하는 티커는 상장이 늦었거나 잘못된 티커일 수 있어 따로 출력한다.
"""
import csv
from pathlib import Path

import FinanceDataReader as fdr
import yfinance as yf

HERE = Path(__file__).parent


def main():
    rows = list(csv.DictReader(open(HERE / "tickers.csv", encoding="utf-8-sig")))
    tks = sorted({t for r in rows for col in ("ticker", "alt_ticker") for t in r[col].split("|") if t})
    yf_tks = [t for t in tks if not t.startswith("fdr:")]
    data = yf.download(yf_tks, start="2024-06-01", auto_adjust=True, progress=False, threads=True)["Close"]
    out = []
    for t in tks:
        if t.startswith("fdr:"):
            s = fdr.DataReader(t[4:], "2024-06-01")["Close"].dropna()
        else:
            s = data[t].dropna() if t in data else None
        ok = s is not None and len(s) > 0
        out.append({"ticker": t, "first": s.index[0].date() if ok else "", "last": s.index[-1].date() if ok else "",
                    "n_days": len(s) if ok else 0, "ok": int(ok)})
    with open(HERE / "ticker_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    bad = [o for o in out if not o["ok"]]
    late = [o for o in out if o["ok"] and str(o["first"]) > "2024-07-05"]
    stale = [o for o in out if o["ok"] and str(o["last"]) < "2026-11-01"]
    print(f"티커 {len(tks)}개: 실패 {len(bad)}, 늦게 시작 {len(late)}, 일찍 끝남 {len(stale)}")
    for name, lst in (("실패", bad), ("늦게 시작", late), ("일찍 끝남", stale)):
        for o in lst:
            print(f"  {name}: {o['ticker']} {o['first']}~{o['last']}")


if __name__ == "__main__":
    main()
