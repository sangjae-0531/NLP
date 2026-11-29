"""대상 사전: data/lexicon/targets_seed.txt → targets.csv, 자막에서 대상 찾기.

사용
  python extract/lexicon.py build      # seed → targets.csv (표기별 df 붙임, units.csv에 없는 표기 표시)
  python extract/lexicon.py coverage   # v5 결과와 비교: 발언 quote에서 사전이 대상을 찾는지 + 영상당 후보 수

find(text): 문맥 확인 필요(?) 표기는 기본으로 빼고, 나머지 표기를 찾아 정식이름별 등장 위치를 돌려준다.
한글 표기는 부분 문자열로 찾되 앞 글자가 한글이면 버린다 ("반도체" in "비반도체"는 제외하지 않지만 "삼전" in "고삼전"은 제외).
영문 표기는 앞뒤가 영문·숫자가 아니어야 한다 ("SK" in "SKT" 제외).
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEX = ROOT / "data" / "lexicon"


def parse_seed():
    rows = []
    for line in (LEX / "targets_seed.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        canon, typ, surfaces = parts[0], parts[1], parts[2]
        note = parts[3] if len(parts) > 3 else ""
        seen = set()
        # 정식이름도 표기로 넣는다 (2026-11-28). 파일럿 사전은 Kiwi 덩어리로 나온 표기만 적어서
        # 기아·LG에너지솔루션·한화오션처럼 정식이름이 빠진 대상이 66개였다.
        # 업종·묶음·설명형 이름(괄호, +, /, 공백 뒤 '전체')과 이미 ?로 적힌 이름은 그대로 둔다.
        listed = {x.strip().lstrip("?").replace(" ", "") for x in surfaces.split(",")}
        if (typ != "sector" and not re.search(r"[()+/]|전체$|^국내 상장", canon)
                and canon.replace(" ", "") not in listed):
            surfaces = canon + "," + surfaces
        for s in surfaces.split(","):
            s = s.strip()
            ctx = s.startswith("?")
            s = s.lstrip("?")
            if s and s not in seen:
                seen.add(s)
                rows.append({"surface": s, "canonical": canon, "target_type": typ,
                             "needs_context": int(ctx), "note": note})
    return rows


def build():
    df = {}
    with open(LEX / ("units_full.csv" if (LEX / "units_full.csv").exists() else "units.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            df[r["unit"]] = int(r["df"])
    rows = parse_seed()
    dup = defaultdict(set)
    for r in rows:
        r["df"] = df.get(r["surface"], "")
        dup[r["surface"]].add(r["canonical"])
    with open(LEX / "targets.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["surface", "canonical", "target_type", "needs_context", "df", "note"])
        w.writeheader()
        w.writerows(rows)
    n_can = len({r["canonical"] for r in rows})
    missing = [r["surface"] for r in rows if r["df"] == ""]
    print(f"targets {n_can}  surfaces {len(rows)}  (문맥 확인 {sum(r['needs_context'] for r in rows)})")
    print(f"units.csv에 없는 표기 {len(missing)}: {' '.join(missing)}")
    clash = {s: c for s, c in dup.items() if len(c) > 1}
    if clash:
        print("표기가 여러 대상에 걸림:", clash)


_CASE_KEEP = {"HMM", "UPS", "ARM", "GLASS"}


def load(include_context=False):
    with open(LEX / "targets.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if include_context or r["needs_context"] == "0"]
    # 국내 ETF 상품명 표기 (extract/etf_lexicon.py, 2026-11-29). 브랜드만 나오면 '국내 상장 ETF'로 남는다
    if (LEX / "etf_kr.csv").exists():
        with open(LEX / "etf_kr.csv", encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    pats = []
    for r in sorted(rows, key=lambda r: -len(r["surface"])):  # 긴 표기 먼저 (SK하이닉스 > 하이닉스)
        s = re.escape(r["surface"]).replace(r"\ ", r"\s?")  # "국채 금리" = "국채금리"
        # 한글↔영문·숫자 경계는 띄어쓰기가 들쭉날쭉하다 ("삼성 SDI" 817개 영상 vs "삼성SDI") → 공백 선택 (2026-11-28)
        s = re.sub(r"(?<=[가-힣])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])(?=[가-힣])", lambda m: r"\s?", s)
        # 4글자 이상 한글 이름은 글자 사이 띄어쓰기도 허용 ("한화 오션" 93개 영상 vs "한화오션" 0개)
        if len(re.findall(r"[가-힣]", r["surface"])) >= 4:
            s = re.sub(r"(?<=[가-힣])(?=[가-힣])", lambda m: r"\s?", s)
        if r["target_type"] == "etf_kr":  # ETF 이름은 영문↔숫자 사이도 띄어 말함 ("SP 500", "200 IT")
            s = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", lambda m: r"\s?", s)
        if r["target_type"] == "etf_kr" and r["surface"][-1].isdigit():
            s += r"(?![0-9]|\s?[조억만원%])"  # "하나로 200조" ≠ HANARO 200
        if r["surface"].isascii():
            p = rf"(?<![A-Za-z0-9]){s}(?![A-Za-z0-9])"
        else:
            p = rf"(?<![가-힣]){s}"
        # 영문 3글자 이상 표기는 대소문자 무시 ("tsmc" 466개 영상, "hbm" 542개). 2글자(SK·KT·AI·MS)와
        # 영어 단어와 겹치는 표기(Hmm 감탄사, ups, arm)는 대소문자를 지킨다 (2026-11-28)
        ci = len(re.findall(r"[A-Za-z]", r["surface"])) >= 3 and r["surface"].upper() not in _CASE_KEEP
        pats.append((re.compile(p, re.I if ci else 0), r))
    return pats


def _etf_groups(pats):
    """ETF 상품명 표기를 첫 단어(브랜드)별로 묶는다 → {브랜드 정규식: [(패턴, 행)]}"""
    groups = defaultdict(list)
    for p, r in pats:
        if r["target_type"] == "etf_kr":
            groups[r["surface"].split()[0]].append((p, r))
    # 브랜드는 대소문자를 지킨다 (영어 자막의 "plus 200"이 PLUS 200으로 잡혔음)
    return {re.compile(rf"(?<![가-힣A-Za-z0-9]){re.escape(b)}"): g for b, g in groups.items()}


_GROUPS = {}


def find(text, pats=None):
    """→ {정식이름: [(위치, 표기)]}. 이미 더 긴 표기가 잡은 자리는 다시 세지 않는다.
    ETF 상품명 표기(3,800개)는 영상마다 다 돌리면 느리므로, 브랜드 이름이 나온 자리에서만 맞춰 본다."""
    pats = pats or load()
    key = id(pats)
    if key not in _GROUPS:
        _GROUPS[key] = _etf_groups(pats)
    out = defaultdict(list)
    taken = [False] * (len(text) + 1)
    for brand, group in _GROUPS[key].items():
        for bm in brand.finditer(text):
            for p, r in group:  # 긴 표기 먼저 정렬돼 있음
                m = p.match(text, bm.start())
                if m and not any(taken[m.start():m.end()]):
                    for i in range(m.start(), m.end()):
                        taken[i] = True
                    out[r["canonical"]].append((m.start(), r["surface"]))
                    break
    pats = [(p, r) for p, r in pats if r["target_type"] != "etf_kr"]
    for p, r in pats:
        for m in p.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            out[r["canonical"]].append((m.start(), r["surface"]))
    return dict(out)


def coverage():
    sys.path.insert(0, str(Path(__file__).parent))
    from preprocess import clean
    pats = load()
    runs = ROOT / "data" / "extract_test" / "runs" / "v5" / "gpt-5-mini_low"
    hit = miss = 0
    misses, per_video = [], []
    for fp in sorted(runs.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        found = find(clean(d["video_id"]).text, pats)
        per_video.append((d["video_id"], len(found), sum(len(v) for v in found.values())))
        for c in d["calls"]:
            if not c["is_call"]:
                continue
            f = find(c["quote"] + " " + c["target"], pats)
            if f:
                hit += 1
            else:
                miss += 1
                misses.append((c["target"], c["quote"][:60]))
    print(f"v5 발언 {hit + miss}개 중 사전이 quote·target에서 대상 찾음 {hit} ({hit / (hit + miss):.0%})")
    print("못 찾은 발언:")
    for t, q in misses:
        print(f"  [{t}] {q}")
    print("영상별 (정식이름 수, 등장 횟수):")
    for v, a, b in per_video:
        print(f"  {v} {a} {b}")


if __name__ == "__main__":
    {"build": build, "coverage": coverage}[sys.argv[1]]()
