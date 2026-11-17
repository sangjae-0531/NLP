"""인터뷰 채널 영상 제목에서 출연자(이름+직함)를 뽑아 발언자 단위 표본 규모를 가늠한다.

입력: interview_videos/{channel_id}.json (yt-dlp flat-playlist), interview_videos/date_probes.json
출력: guests_by_video.csv (영상별 출연자), guest_counts.csv (출연자별 횟수, 시황 제목 영상만)
최근 12개월만 보고, 1부·2부·풀버전은 한 세션으로 묶는다.

제목 규칙에 기대는 근사치다. 실제 표본은 자막에서 발언자를 확인한 뒤 확정한다.
"""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "interview_videos"

CHANNELS = {
    "UChlv4GSd7OQl3js-jkLOnFA": "삼프로TV",
    "UCaJdckl6MBdDPDf75Ec_bJA": "신사임당",
    "UCvil4OAt-zShzkKHsg9EQAw": "김작가 TV",
    "UCxfko2YOD6DODYRGzeOPhIQ": "머니인사이드",
    "UCBM86JVoHLqg9irpR2XKvGw": "달란트투자",
    "UCCG6BEYjfQMGzypJw2EJCDQ": "815머니톡",
    "UCupslRq5jW95UGzPjOZz0FA": "와이스트릿",
    "UCpsfkRRT7L2nBnizBn_u9YA": "E트렌드",
    "UCDjaj6eENGMvgIXfeRErPmA": "경제 원탑",
}

# 이름 뒤(소속 0~2단어 건너뛰고)에 오는 직함. 긴 것부터 매칭
TITLES = sorted("""센터장 본부장 연구위원 연구원 애널리스트 이코노미스트 대표이사 대표 이사 상무 전무 부사장 사장 회장
부장 차장 과장 팀장 실장 단장 원장 소장 국장 위원 교수 박사 기자 특파원 작가 평론가 세무사 회계사 변호사
PB 매니저 전문가 영업이사 운용역 CIO 편집장 선생 고문 의장""".split(), key=len, reverse=True)
TITLE_RE = "|".join(map(re.escape, TITLES))
# 이름 + (소속 단어 0~2개) + 직함
GUEST_RE = re.compile(rf"(?<![가-힣])([가-힣]{{2,4}})\s+(?:[A-Za-z0-9가-힣·&]+\s+){{0,2}}?({TITLE_RE})(?![가-힣])")
# 직함이 이름 앞에 오는 경우: '분기 박세익', '슈퍼개미 이정윤'
ALIAS = {"분기 박세익": "박세익", "호돌이' 우황제": "우황제", "정프로": "정프로"}

NOT_NAMES = set("""삼성전자 하이닉스 코스피 코스닥 나스닥 반도체 이번 지금 미국 한국 중국 일본 유럽 증권 투자 시장 주식 경제
삼프로 삼프로TV 신사임당 머니 김작가 와이스트릿 오늘 내일 진짜 결국 전문 글로벌 테크 유안타증권 하나증권 키움증권""".split())

MARKET_KW = re.compile(r"코스피|코스닥|증시|주가|주식|삼성전자|하이닉스|삼전|닉스|반도체|나스닥|S&P|금리|환율|달러|ETF|"
                       r"매수|매도|폭락|폭등|급락|급등|반등|바닥|상승|하락|금값|금 |비트코인|2차전지|원전|방산|조선|바이오")
PART_RE = re.compile(r"\(?\s*(\d)부\s*\)?|풀버전|full", re.I)


def guests_in(title: str) -> list[str]:
    found = []
    for alias, name in ALIAS.items():
        if alias in title:
            found.append(name)
    for m in GUEST_RE.finditer(title):
        # '래블업 신정규 대표'처럼 소속이 이름 앞에 오면 직함 바로 앞의 이름다운 단어를 쓴다
        words = m.group(0).split()[:-1]
        names = [w for w in words if re.fullmatch(r"[가-힣]{2,4}", w)
                 and w not in NOT_NAMES and not w.endswith(("증권", "운용", "투자", "자산"))]
        if names:
            found.append(names[-1])
    return list(dict.fromkeys(found))


def interpolate_dates(n: int, probes: dict[str, str]) -> list[str]:
    """probe_dates.py가 찍은 표본 날짜 사이를 선형 보간한다. 마지막 표본 이후는 버린다('')."""
    pts = sorted((int(i), datetime.strptime(d, "%Y%m%d")) for i, d in probes.items() if d)
    dates = [""] * n
    for (i0, d0), (i1, d1) in zip(pts, pts[1:]):
        for i in range(i0, i1 + 1):
            dates[i] = (d0 + (d1 - d0) * ((i - i0) / (i1 - i0))).strftime("%Y%m%d")
    return dates


def main() -> None:
    since = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    probes = json.load(open(SRC / "date_probes.json"))
    rows = []
    for cid, ch in CHANNELS.items():
        path = SRC / f"{cid}.json"
        if not path.exists():
            continue
        entries = json.load(open(path))["entries"]
        dates = interpolate_dates(len(entries), probes.get(cid, {}))
        for v, date in zip(entries, dates):
            if not date or date < since:
                continue
            t = unicodedata.normalize("NFC", v.get("title") or "")
            g = guests_in(t)
            rows.append({
                "channel": ch, "upload_date": date, "video_id": v.get("id"), "title": t,
                "duration": v.get("duration"), "guests": ";".join(g), "n_guests": len(g),
                "market": int(bool(MARKET_KW.search(t))),
                "part": (PART_RE.search(t).group(0) if PART_RE.search(t) else ""),
            })

    # 같은 채널·같은 출연자 조합이 7일 안에 다시 올라오면 한 번의 녹화(1부·2부·풀버전)로 본다
    rows.sort(key=lambda r: (r["channel"], r["guests"], r["upload_date"]))
    session, prev = 0, None
    for r in rows:
        d = datetime.strptime(r["upload_date"], "%Y%m%d") if r["upload_date"] else None
        if not (prev and r["guests"] and prev[0] == (r["channel"], r["guests"])
                and d and prev[1] and (d - prev[1]).days <= 7):
            session += 1
        r["session"] = session
        prev = ((r["channel"], r["guests"]), d)
    rows.sort(key=lambda r: (r["channel"], r["upload_date"]), reverse=True)

    with open(HERE / "guests_by_video.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    videos, sessions, solo, months = Counter(), defaultdict(set), defaultdict(set), defaultdict(set)
    channels = defaultdict(Counter)
    for r in rows:
        if not r["market"]:
            continue
        for g in filter(None, r["guests"].split(";")):
            videos[g] += 1
            sessions[g].add(r["session"])
            channels[g][r["channel"]] += 1
            months[g].add(r["upload_date"][:6])
            if r["n_guests"] == 1:
                solo[g].add(r["session"])
    with open(HERE / "guest_counts.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["guest", "market_videos", "market_sessions", "solo_sessions", "active_months",
                    "n_channels", "channels"])
        for g in sorted(videos, key=lambda g: (-len(sessions[g]), -videos[g])):
            w.writerow([g, videos[g], len(sessions[g]), len(solo[g]), len(months[g]), len(channels[g]),
                        "; ".join(f"{c} {k}" for c, k in channels[g].most_common())])


if __name__ == "__main__":
    main()
