"""사전 대상(464개) → 가격 티커 표 (2026-11-29).

- 한국 종목: FinanceDataReader KRX 상장 목록에서 이름으로 코드 찾기 (.KS 코스피 / .KQ 코스닥)
  이름이 바뀐 종목은 KR_RENAMED로 직접 지정
- 해외 종목·지수·금리·원자재·환율·코인·ETF: 아래 사전에 yfinance 티커를 직접 적음
- 국내 ETF 상품(etf_kr): 자막에 나온 상품만, 종목코드.KS
- 섹터: 대용 지수(ETF). 한국 섹터인지 미국 섹터인지 영상만으로는 모르므로 kr / us 두 개를 둠
- sign: 대상이 '오른다'고 할 때 티커도 오르면 +1, 반대면 -1 (예: 원화 강세 = USD/KRW 하락)
- ticker가 'fdr:'로 시작하면 yfinance 대신 FinanceDataReader로 받는다 (yfinance에 없는 것)
- kind: direct(그 자산 자체) / proxy(대용) / basket(여러 티커 평균) / none(가격 없음)

사용: python3 data/prices/make_tickers.py   → data/prices/tickers.csv
검증: python3 data/prices/check_tickers.py  → 실제로 가격이 받아지는지 확인
"""
import csv
from pathlib import Path

import FinanceDataReader as fdr

HERE = Path(__file__).parent
ROOT = HERE.parent

# 상장명이 사전 이름과 다른 한국 종목 (이름: 코드)
KR_RENAMED = {
    "LS일렉트릭": "010120", "삼성SDS": "018260", "LIG넥스원": "079550", "LG CNS": "064400",
    "엔씨소프트": "036570", "PSK홀딩스": "031980", "GC녹십자": "006280", "KMW": "032500",
    "네페스": "033640", "SY스틸텍": "365330", "큐리옥스": "445680",
}

# 해외 종목: yfinance 티커 (미국 상장이면 미국 티커, 아니면 본국 거래소)
FOREIGN = {
    "엔비디아": "NVDA", "테슬라": "TSLA", "알파벳(구글)": "GOOGL", "애플": "AAPL", "마이크론": "MU",
    "마이크로소프트": "MSFT", "아마존": "AMZN", "TSMC": "TSM", "인텔": "INTC", "AMD": "AMD",
    "브로드컴": "AVGO", "팔란티어": "PLTR", "JP모건": "JPM", "오라클": "ORCL", "골드만삭스": "GS",
    "모건스탠리": "MS", "샌디스크": "SNDK", "넷플릭스": "NFLX", "포드": "F", "퀄컴": "QCOM",
    "ASML": "ASML", "뱅크오브아메리카": "BAC", "코어위브": "CRWV", "알리바바": "BABA", "월마트": "WMT",
    "쿠팡": "CPNG", "도요타": "7203.T", "소프트뱅크": "9984.T", "키오시아": "285A.T",
    "버크셔 해서웨이": "BRK-B", "코인베이스": "COIN", "마벨 테크놀로지": "MRVL", "CATL": "300750.SZ",
    "폭스바겐": "VOW3.DE", "나이키": "NKE", "BYD": "1211.HK", "블룸에너지": "BE", "IBM": "IBM",
    "시스코": "CSCO", "보잉": "BA", "스타벅스": "SBUX", "BMW": "BMW.DE", "록히드마틴": "LMT",
    "네비우스": "NBIS", "스트래티지": "MSTR", "오클로": "OKLO", "루멘텀": "LITE", "우버": "UBER",
    "웨스턴디지털": "WDC", "로빈후드": "HOOD", "웰스파고": "WFC", "램리서치": "LRCX", "맥도날드": "MCD",
    "샤오미": "1810.HK", "뉴스케일파워": "SMR", "아이온큐": "IONQ", "시게이트": "STX", "세일즈포스": "CRM",
    "RTX": "RTX", "코스트코": "COST", "페이팔": "PYPL", "SMIC": "0981.HK", "컨스텔레이션 에너지": "CEG",
    "노보노디스크": "NVO", "디즈니": "DIS", "블랙스톤": "BX", "캐터필러": "CAT", "셰브론": "CVX",
    "노키아": "NOK", "GE버노바": "GEV", "소니": "SONY", "크라우드스트라이크": "CRWD", "마스터카드": "MA",
    "비스트라": "VST", "어도비": "ADBE", "리비안": "RIVN", "씨티그룹": "C", "스텔란티스": "STLA",
    "버티브": "VRT", "일라이릴리": "LLY", "UPS": "UPS", "모더나": "MRNA", "존슨앤드존슨": "JNJ",
    "알트리아": "MO", "유나이티드헬스": "UNH", "레딧": "RDDT", "혼다": "HMC", "파나소닉": "6752.T",
    "코히런트": "COHR", "비트마인": "BMNR", "화이자": "PFE", "어플라이드 머티리얼즈": "AMAT",
    "홈디포": "HD", "미디어텍": "2454.TW", "할로자임": "HALO", "텐센트": "0700.HK", "AT&T": "T",
    "지멘스": "SIE.DE", "퍼스트솔라": "FSLR", "루시드": "LCID", "스노우플레이크": "SNOW", "머크": "MRK",
    "메타": "META", "KKR": "KKR", "바이두": "BIDU", "팔로알토 네트웍스": "PANW", "스포티파이": "SPOT",
    "닌텐도": "7974.T", "페라리": "RACE", "사노피": "SNY", "SAP": "SAP", "코닝": "GLW",
    "트럼프 미디어": "DJT", "페덱스": "FDX", "치폴레": "CMG", "아메리칸 익스프레스": "AXP",
    "룰루레몬": "LULU", "넥스트에라 에너지": "NEE", "버라이즌": "VZ", "이비덴": "4062.T",
    "히타치": "6501.T", "아스트라제네카": "AZN", "도쿄일렉트론": "8035.T", "로블록스": "RBLX",
    "피그마": "FIG", "GM": "GM", "롤스로이스": "RR.L", "UMC": "UMC", "텍사스 인스트루먼트": "TXN",
    "캠브리콘": "688256.SS", "암젠": "AMGN", "센트러스 에너지": "LEU", 
    "에르메스": "RMS.PA", "쇼피파이": "SHOP", "GSK": "GSK",
    "MP 머티리얼즈": "MP", "액센츄어": "ACN", "엑손모빌": "XOM", "로슈": "RO.SW", "에어버스": "AIR.PA",
    "카메코": "CCJ", "아디다스": "ADS.DE", "ABB": "ABBN.SW", "KLA": "KLAC", "레노버": "0992.HK",
    "플루언스 에너지": "FLNC", "AAOI": "AAOI", "시에나": "CIEN", "펩시코": "PEP", "앰코": "AMKR",
     "부킹홀딩스": "BKNG", "익스피디아": "EXPE", "노바티스": "NVS", "LVMH": "MC.PA",
    "로레알": "OR.PA", "크라토스": "KTOS", "카바나": "CVNA", "메르세데스벤츠": "MBG.DE", "AXT": "AXTI",
    "NXP": "NXPI", "일본제철": "5401.T", "포티넷": "FTNT", "허니웰": "HON", "뉴몬트": "NEM",
    "아폴로 글로벌": "APO", "울프스피드": "WOLF", "조비 에비에이션": "JOBY", "ARM": "ARM",
    "델 테크놀로지스": "DELL", "IREN": "IREN", "포르쉐": "P911.DE", "페르미": "FRMI", "넥슨": "3659.T",
    "이튼": "ETN",
}

NOTES = {
    "울프스피드": "2025 파산보호 후 재상장 — 기간 중 주식 교체",
    "TSMC": "미국 ADR (대만 본주 2330.TW)",
}

# (티커, 대체 티커, kind, sign, 메모) — 종목이 아닌 대상
OTHER = {
    # 지수
    "미국 증시": ("^GSPC", "", "proxy", 1, "S&P500으로 대신"),
    "코스피": ("^KS11", "", "direct", 1, ""),
    "나스닥": ("^IXIC", "", "direct", 1, ""),
    "코스닥": ("^KQ11", "", "direct", 1, ""),
    "S&P500": ("^GSPC", "", "direct", 1, ""),
    "한국 증시": ("^KS11", "", "proxy", 1, "코스피로 대신"),
    "다우": ("^DJI", "", "direct", 1, ""),
    "필라델피아 반도체지수": ("^SOX", "", "direct", 1, ""),
    "니케이": ("^N225", "", "direct", 1, ""),
    "상하이종합지수": ("000001.SS", "", "direct", 1, ""),
    "나스닥100": ("^NDX", "", "direct", 1, ""),
    "VIX": ("^VIX", "", "direct", 1, ""),
    "러셀2000": ("^RUT", "", "direct", 1, ""),
    "대만 가권지수": ("^TWII", "", "direct", 1, ""),
    "항셍지수": ("^HSI", "", "direct", 1, ""),
    "유럽 증시": ("^STOXX50E", "", "proxy", 1, "유로스톡스50으로 대신"),
    "니프티50": ("^NSEI", "", "direct", 1, ""),
    "DAX": ("^GDAXI", "", "direct", 1, ""),
    "VKOSPI": ("", "", "none", 1, "yfinance에 없음 — KRX에서 따로 받아야 함"),
    # 금리: '금리가 오른다' = 수익률 상승
    "미국 국채금리": ("^TNX", "", "direct", 1, "10년물 수익률"),
    "기준금리": ("", "", "none", 1, "결정 이벤트 — 미국(FRED DFEDTARU)/한국(BOK) 문맥 필요, 가격 채점 대상 아님"),
    "시장금리": ("^TNX", "", "proxy", 1, "미국 10년물로 대신"),
    "채권": ("TLT", "", "proxy", 1, "채권 '가격' — 금리와 반대 방향"),
    # 원자재
    "원유": ("CL=F", "", "direct", 1, "WTI 선물"),
    "원자재": ("DBC", "", "proxy", 1, "원자재 지수 ETF"),
    "금": ("GC=F", "", "direct", 1, ""),
    "구리": ("HG=F", "", "direct", 1, ""),
    "천연가스": ("NG=F", "", "direct", 1, ""),
    "은": ("SI=F", "", "direct", 1, ""),
    # 환율: 대상이 오른다 = 그 통화 가치 상승
    "원/달러 환율": ("KRW=X", "", "direct", 1, "USD/KRW — 환율 상승 = 원화 약세"),
    "원화": ("KRW=X", "", "direct", -1, "원화 강세 = USD/KRW 하락"),
    "달러인덱스": ("DX-Y.NYB", "", "direct", 1, ""),
    "엔화": ("JPY=X", "JPYKRW=X", "direct", -1, "엔화 강세 = USD/JPY 하락 (원 대비는 JPYKRW, sign +1)"),
    "위안화": ("CNY=X", "", "direct", -1, "위안화 강세 = USD/CNY 하락"),
    "유로화": ("EURUSD=X", "", "direct", 1, ""),
    # 코인
    "암호화폐 전체": ("BTC-USD", "", "proxy", 1, "비트코인으로 대신"),
    "비트코인": ("BTC-USD", "", "direct", 1, ""),
    "이더리움": ("ETH-USD", "", "direct", 1, ""),
    "리플": ("XRP-USD", "", "direct", 1, ""),
    "솔라나": ("SOL-USD", "", "direct", 1, ""),
    "도지코인": ("DOGE-USD", "", "direct", 1, ""),
    "BNB": ("BNB-USD", "", "direct", 1, ""),
    "수이": ("SUI20947-USD", "", "direct", 1, ""),
    # ETF
    "국내 상장 ETF": ("", "", "none", 1, "브랜드만 나옴 (상품명까지 나오면 etf_kr 대상으로 잡힘)"),
    **{k: (k, "", "direct", 1, "") for k in
       ("SCHD", "QQQ", "QLD", "TQQQ", "EWY", "TLT", "SOXL", "SMH", "SOXX", "SGOV", "XBI")},
    # 묶음 종목
    "삼성전자+SK하이닉스": ("005930.KS|000660.KS", "", "basket", 1, "두 종목 평균"),
    "현대차+기아": ("005380.KS|000270.KS", "", "basket", 1, "두 종목 평균"),
    "스페이스X": ("", "", "none", 1, "비상장"),
    "US스틸": ("", "", "none", 1, "2025-06 일본제철 인수로 상장폐지 — yfinance에 기록 없음"),
    "파라마운트": ("", "", "none", 1, "PSKY는 yfinance에 하루치뿐, PARA는 다른 회사(Parabolic)가 재사용"),
    "워너브라더스": ("", "", "none", 1, "yfinance에 하루치(2026-10-05)만 있음"),
    "HD현대미포": ("fdr:010620", "", "direct", 1, "2025-12 HD현대중공업에 합병·상장폐지 — FinanceDataReader로 받음"),
}

# 섹터: (한국 대용, 미국 대용, 메모). 2024-07 이전에 상장된 ETF만 씀
SECTOR = {
    "반도체": ("091160.KS", "^SOX", "KODEX 반도체 / 필라델피아 반도체"),
    "빅테크": ("", "MAGS", "매그니피센트7 ETF"),
    "바이오·제약": ("244580.KS", "XBI", "KODEX 바이오"),
    "로봇": ("445290.KS", "BOTZ", "KODEX 로봇액티브"),
    "전력 인프라": ("", "GRID", "한국 전력기기 ETF는 2024-07 이후 상장 → 미국만"),
    "2차전지": ("305720.KS", "LIT", "KODEX 2차전지산업"),
    "조선": ("466920.KS", "", "SOL 조선TOP3플러스"),
    "메모리 반도체": ("005930.KS|000660.KS", "MU", "삼성전자+SK하이닉스 평균 / 마이크론"),
    "방산": ("449450.KS", "ITA", "PLUS K방산"),
    "원전": ("434730.KS", "URA", "HANARO 원자력iSelect / 우라늄·원전 ETF"),
    "반도체 장비·소부장": ("091160.KS", "SOXX", "한국 소부장 ETF가 짧아 반도체 ETF로 대신"),
    "기술주·성장주": ("", "QQQ", ""),
    "대형주": ("fdr:KS200", "^GSPC", "코스피200 / S&P500"),
    "태양광·신재생": ("", "TAN", ""),
    "우주항공": ("", "UFO", ""),
    "파운드리": ("", "TSM", "TSMC로 대신"),
    "화장품": ("228790.KS", "", "TIGER 화장품"),
    "철강": ("117680.KS", "SLX", "KODEX 철강"),
    "정유·화학": ("117460.KS", "XLE", "KODEX 에너지화학"),
    "엔터": ("228810.KS", "", "TIGER 미디어컨텐츠"),
    "금융주": ("139270.KS", "XLF", "TIGER 200 금융"),
    "가치주·배당주": ("161510.KS", "VTV", "PLUS 고배당주"),
    "중소형주": ("^KQ11", "^RUT", "코스닥 / 러셀2000"),
    "양자컴퓨터": ("", "QTUM", ""),
    "지주사": ("307520.KS", "", "TIGER 지주회사"),
    "증권": ("102970.KS", "IAI", "KODEX 증권"),
    "AI 관련주": ("", "AIQ", ""),
    "건설": ("117700.KS", "ITB", "KODEX 건설"),
    "은행": ("091170.KS", "KBE", "KODEX 은행"),
    "해운": ("011200.KS", "", "HMM으로 대신"),
    "유틸리티": ("", "XLU", ""),
    "광통신": ("", "LITE|COHR|CIEN", "루멘텀·코히런트·시에나 평균"),
    "방어주": ("", "SPLV", "저변동성 ETF로 대신 — 약한 대용"),
    "기판": ("007660.KS|353200.KS|222800.KQ", "", "이수페타시스·대덕전자·심텍 평균"),
    "경기민감주": ("", "XLI", "산업재로 대신 — 약한 대용"),
    "통신": ("017670.KS|030200.KS|032640.KS", "XLC", "SKT·KT·LGU+ 평균"),
    "항공": ("003490.KS", "JETS", "대한항공으로 대신"),
    "리츠": ("329200.KS", "VNQ", "TIGER 리츠부동산인프라"),
    "자동차": ("091180.KS", "CARZ", "KODEX 자동차"),
    "보험": ("140700.KS", "KIE", "KODEX 보험"),
    "사이버 보안": ("", "CIBR", ""),
    "소프트웨어": ("", "IGV", ""),
    "에너지": ("", "XLE", ""),
    "게임": ("300950.KS", "", "KODEX 게임산업"),
}


def main():
    krx = fdr.StockListing("KRX")
    suffix = {"KOSPI": ".KS", "KOSDAQ": ".KQ", "KOSDAQ GLOBAL": ".KQ"}
    kr = {n: c + suffix.get(m, ".KS") for n, c, m in zip(krx.Name, krx.Code, krx.Market)}
    kr_mkt = {c: suffix.get(m, ".KS") for c, m in zip(krx.Code, krx.Market)}
    targets = list(csv.DictReader(open(ROOT / "lexicon" / "target_df_full.csv", encoding="utf-8-sig")))
    etf_code = {r["canonical"]: r["note"] for r in csv.DictReader(
        open(ROOT / "lexicon" / "etf_kr.csv", encoding="utf-8-sig"))}
    out, missing = [], []
    for t in targets:
        name, typ = t["canonical"], t["target_type"]
        if typ == "etf_kr":  # 국내 ETF 상품명 (extract/etf_lexicon.py). 자막에 한 번도 안 나온 ETF는 뺀다
            if int(t["df"]) > 0:
                out.append({"canonical": name, "target_type": typ, "df": t["df"], "ticker": etf_code[name] + ".KS",
                            "alt_ticker": "", "kind": "direct", "sign": 1, "market": "KR", "note": ""})
            continue
        row = {"canonical": name, "target_type": typ, "df": t["df"], "ticker": "", "alt_ticker": "",
               "kind": "direct", "sign": 1, "market": "", "note": NOTES.get(name, "")}
        if typ == "sector":
            k, u, note = SECTOR[name]
            row.update(ticker=k or u, alt_ticker=u if k else "", kind="proxy", note=note,
                       market="KR" if k else "US")
        elif name in OTHER:
            tk, alt, kind, sign, note = OTHER[name]
            row.update(ticker=tk, alt_ticker=alt, kind=kind, sign=sign, note=note or row["note"])
        elif name in kr:
            row.update(ticker=kr[name], market="KR")
        elif name in KR_RENAMED:
            c = KR_RENAMED[name]
            row.update(ticker=c + kr_mkt.get(c, ".KS"), market="KR")
        elif name in FOREIGN:
            tk = FOREIGN[name]
            row.update(ticker=tk, market="US" if "." not in tk else tk.split(".")[-1])
        else:
            missing.append(name)
            row["kind"] = "none"
        out.append(row)
    with open(HERE / "tickers.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)}개 대상, 티커 없음 {sum(r['kind'] == 'none' for r in out)}개")
    if missing:
        print("매핑 안 됨:", missing)


if __name__ == "__main__":
    main()
