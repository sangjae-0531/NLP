"""tickers.csv의 모든 티커 일별 가격을 받는다 (2026-11-29).

- yfinance, 수정주가(auto_adjust=True: 배당·분할 반영) 종가. 'fdr:'로 시작하는 티커는 FinanceDataReader
- 기간: 2024-06-01(콜 기간 2024-07 시작 전 여유) ~ 오늘
- 출력: data/prices/prices.csv (date, ticker, close) — 긴 형식. 날짜는 각 거래소 현지 날짜
  코인은 주말에도 값이 있고, 주식은 거래일만 있다. 채점은 달력 날짜 기준으로 맞춘다
- prices.csv는 Yahoo 데이터라 저장소에 올리지 않는다 (.gitignore)

사용: python3 data/prices/download_prices.py [START]   # 점수화(p_j 1년 과거)용으로 2023-06-01부터 받음
"""
import csv
import sys
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd
import yfinance as yf

HERE = Path(__file__).parent
START = sys.argv[1] if len(sys.argv) > 1 else "2024-06-01"


def main():
    rows = list(csv.DictReader(open(HERE / "tickers.csv", encoding="utf-8-sig")))
    tks = sorted({t for r in rows for col in ("ticker", "alt_ticker") for t in r[col].split("|") if t})
    yf_tks = [t for t in tks if not t.startswith("fdr:")]
    print(f"티커 {len(tks)}개 받는 중 (yfinance {len(yf_tks)}, fdr {len(tks) - len(yf_tks)})", flush=True)
    close = yf.download(yf_tks, start=START, auto_adjust=True, progress=False, threads=True)["Close"]
    parts = [close.stack().rename("close").reset_index().set_axis(["date", "ticker", "close"], axis=1)]
    for t in tks:
        if t.startswith("fdr:"):
            s = fdr.DataReader(t[4:], START)["Close"].dropna()
            parts.append(pd.DataFrame({"date": s.index, "ticker": t, "close": s.values}))
    df = pd.concat(parts).dropna()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values(["ticker", "date"])
    df.to_csv(HERE / "prices.csv", index=False)
    got = set(df.ticker)
    miss = [t for t in tks if t not in got]
    print(f"{len(df):,}행, 티커 {len(got)}/{len(tks)}, {df.date.min()} ~ {df.date.max()}")
    if miss:
        print("못 받음:", miss)
        sys.exit(1)


if __name__ == "__main__":
    main()
