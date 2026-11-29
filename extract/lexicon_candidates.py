"""대상 사전 후보 뽑기 (2026-11-18): 파일럿 자막 전체 → 명사·영문 덩어리 → 영상 수(df) 집계.

방법
- preprocess.clean() 텍스트를 Kiwi로 형태소 분석
- 띄어쓰기 없이 붙어 있는 명사·영문·숫자 토큰은 하나로 붙임 (Kiwi가 SK|하이닉스, S|&|P로 쪼개므로)
  → 덩어리(unit). 고유명사(NNP)·영문(SL)·한자(SH)가 하나라도 있으면 kind=proper, 일반명사뿐이면 kind=common
- 띄어 쓴 두 덩어리가 이어지면 bigram도 센다 ("원 달러", "미국 국채", "S&P 500")
- 출력: data/lexicon/units.csv (unit, kind, n, df, 예시 문맥)

사용: python extract/lexicon_candidates.py          # 파일럿 713개 → units.csv
      python extract/lexicon_candidates.py --full   # 2년치 data/full/subs → units_full.csv (병렬, df 5 이상만 저장)
"""
import collections
import csv
import sys
from pathlib import Path

from kiwipiepy import Kiwi

sys.path.insert(0, str(Path(__file__).parent))
import preprocess  # noqa: E402
from preprocess import ROOT, clean  # noqa: E402
from multiprocessing import Pool  # noqa: E402

FULL = "--full" in sys.argv
if FULL:
    preprocess.SUBS = ROOT / "data" / "full" / "subs"
SUBS = preprocess.SUBS

OUT = ROOT / "data" / "lexicon"
NOUN = {"NNP", "NNG", "SL", "SH", "SN"}
PROPER = {"NNP", "SL", "SH"}
GLUE = {"&", "-", "."}  # S&P, A-, 2.0 같은 연결 기호 (SW/SO 등)


def units(kiwi, text):
    """문단 하나 → [(unit 문자열, kind)] 순서대로. 덩어리가 끊긴 곳에는 None."""
    out, cur, kinds, end = [], [], set(), -1
    def flush():
        nonlocal cur, kinds
        if cur:
            s = "".join(cur).strip("&-.")
            if s and not s.isdigit():
                out.append((s, "proper" if kinds & PROPER else "common"))
            else:
                out.append(None)
        cur, kinds = [], set()
    for t in kiwi.tokenize(text):
        ok = t.tag in NOUN or (t.form in GLUE and cur)
        if ok and cur and t.start == end:          # 띄어쓰기 없이 붙음 → 같은 덩어리
            cur.append(t.form); kinds.add(t.tag)
        elif ok:
            flush()
            if out and out[-1] is not None and t.start != end + 1:
                out.append(None)                    # 공백 1칸이 아니면 bigram 끊기
            cur, kinds = [t.form], {t.tag}
        else:
            flush()
            out.append(None)
        end = t.start + t.len
    flush()
    return out


_KIWI = None


def _video(v):
    """영상 하나 → {표기: [횟수, kind, 예시]}"""
    global _KIWI
    if _KIWI is None:
        _KIWI = Kiwi(num_workers=0)
    res = {}
    for para in clean(v).text.split("\n"):
        us = units(_KIWI, para)
        for j, u in enumerate(us):
            if u is None:
                continue
            keys = [u]
            if j + 1 < len(us) and us[j + 1] is not None:
                a, b = u, us[j + 1]
                keys.append((f"{a[0]} {b[0]}", "proper" if "proper" in (a[1], b[1]) else "common"))
            for s, k in keys:
                if len(s) < 2 and not s.isascii():
                    continue
                if s in res:
                    res[s][0] += 1
                else:
                    pos = para.find(s.split()[0])
                    res[s] = [1, k, para[max(0, pos - 25): pos + len(s) + 25].replace("\n", " ")]
    return res


def main():
    vids = sorted(p.name.split(".")[0] for p in SUBS.glob("*.json3"))
    n, df, kind, ex = collections.Counter(), collections.Counter(), {}, {}
    with Pool() as pool:
        for i, res in enumerate(pool.imap_unordered(_video, vids, chunksize=10), 1):
            for s, (c, k, e) in res.items():
                n[s] += c
                df[s] += 1
                kind.setdefault(s, k)
                ex.setdefault(s, e)
            if i % 1000 == 0:
                print(f"{i}/{len(vids)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name, min_df = ("units_full.csv", 5) if FULL else ("units.csv", 1)
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "kind", "ngram", "n", "df", "example"])
        for s, d in df.most_common():
            if d >= min_df:
                w.writerow([s, kind[s], len(s.split()), n[s], d, ex[s]])
    print("units", len(df))


if __name__ == "__main__":
    main()
