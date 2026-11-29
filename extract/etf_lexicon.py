"""국내 상장 ETF 표기 사전: KRX ETF 목록 → data/lexicon/etf_kr.csv (2026-11-29).

"코덱스 AI 전력 핵심 설비", "타이거 화장품"처럼 상품명이 나오면 그 ETF를 대상으로 잡는다.
브랜드만 나오면("코덱스", "타이거") 지금처럼 '국내 상장 ETF'로 남는다 (lexicon.load가 긴 표기부터 찾으므로).

표기 만들기
- 브랜드: 영문 + 한글 읽기 (KODEX/코덱스, TIGER/타이거 ...). 기간 중 이름이 바뀐 브랜드의 옛 이름도 넣음
  (KBSTAR→RISE 2024-07, ARIRANG→PLUS 2024-10, KOSEF→KIWOOM 2025)
- 상품명: 괄호 부분((H), (합성) 등)은 뺌. 앞의 '미국'은 말할 때 자주 빠지므로 뺀 표기도 넣음
- 띄어쓰기는 lexicon.load가 알아서 허용 (한글↔영문·숫자 경계, 4글자 이상 한글)
- TOP → 탑, S&P → 에스앤피·SP 표기도 넣음
- 같은 표기가 여러 ETF에 걸리면 시가총액이 가장 큰 ETF에 준다

사용: python3 extract/etf_lexicon.py   (FinanceDataReader 필요)
"""
import csv
import re
from pathlib import Path

import FinanceDataReader as fdr

LEX = Path(__file__).resolve().parent.parent / "data" / "lexicon"

BRANDS = {
    "KODEX": ["KODEX", "코덱스"], "TIGER": ["TIGER", "타이거"], "RISE": ["RISE", "라이즈", "KBSTAR", "케이비스타"],
    "ACE": ["ACE", "에이스"], "PLUS": ["PLUS", "플러스", "ARIRANG", "아리랑"], "SOL": ["SOL", "쏠", "솔"],
    "KIWOOM": ["KIWOOM", "키움", "KOSEF", "코세프"], "HANARO": ["HANARO", "하나로"], "1Q": ["1Q", "원큐"],
    "KoAct": ["KoAct", "코액트"], "TIME": ["TIME", "타임"],
}


def surfaces(name):
    brand, _, rest = name.partition(" ")
    if brand not in BRANDS or not rest:
        return []
    rest = re.sub(r"\(.*?\)", "", rest).strip()
    rests = {rest}
    if rest.startswith("미국") and len(rest) > 4:
        rests.add(rest[2:])
    rests |= {r.replace("S&P", v) for r in rests if "S&P" in r for v in ("에스앤피", "SP")}
    # TOP10 → "탑텐"/"탑 10" (자막의 "타이거 반도체 탑텐"이 TIGER 반도체로 잡히던 문제)
    rests |= {r.replace("TOP10", "탑텐") for r in rests if "TOP10" in r}
    rests |= {r.replace("TOP", "탑") for r in rests if "TOP" in r}
    return [f"{b} {r}" for b in BRANDS[brand] for r in rests if r]


def main():
    etf = fdr.StockListing("ETF/KR")
    etf = etf.sort_values("MarCap", ascending=False)
    rows, owner = [], {}
    for code, name, cap in zip(etf.Symbol, etf.Name, etf.MarCap):
        for s in surfaces(name):
            key = s.replace(" ", "").upper()
            if key in owner:  # 시가총액 큰 ETF가 이미 가져감
                continue
            owner[key] = name
            rows.append({"surface": s, "canonical": name, "target_type": "etf_kr", "needs_context": 0,
                         "df": "", "note": code})
    with open(LEX / "etf_kr.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["surface", "canonical", "target_type", "needs_context", "df", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"ETF {len(etf)}개 중 {len({r['canonical'] for r in rows})}개, 표기 {len(rows)}개 → etf_kr.csv")


if __name__ == "__main__":
    main()
