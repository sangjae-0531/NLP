"""2년치 자막(data/full/subs)에서 사전 대상이 몇 개 영상에 나오는지 센다 (2026-11-28).

- 자막은 preprocess.clean()으로 정리한 텍스트에서 찾는다 (v7 프롬프트 입력과 같은 텍스트)
- df: 그 대상이 한 번이라도 나온 영상 수. 문맥 확인(?) 표기만으로 잡힌 영상은 df_ctx에 따로 센다
- 연도별 df는 meta_main.tsv·meta_guest.tsv의 업로드일 기준 (파일럿 자막은 data/pilot 메타 사용)

사용: python3 extract/target_counts.py
출력: data/lexicon/target_df_full.csv, data/lexicon/target_df_by_class.csv
"""
import csv
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lexicon  # noqa: E402
import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "full"
OUT = ROOT / "data" / "lexicon"
preprocess.SUBS = FULL / "subs"

_PATS = None


def _one(vid):
    global _PATS
    if _PATS is None:
        _PATS = lexicon.load(include_context=True)
    try:
        text = preprocess.clean(vid).text
    except Exception as e:  # noqa: BLE001
        return vid, None, str(e)
    found = lexicon.find(text, _PATS)
    ctx = {(r["canonical"], r["surface"]) for _, r in _PATS if r["needs_context"] == "1"}
    res = {}
    for k, hits in found.items():
        strict = any((k, s) not in ctx for _, s in hits)
        res[k] = (len(hits), strict)
    return vid, res, None


def upload_dates():
    d = {}
    for name in ("meta_main.tsv", "meta_guest.tsv"):
        p = FULL / name
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = line.rstrip("\n").split("\t")
                if len(r) > 3:
                    d[r[0]] = r[3]
    for p in (ROOT / "data" / "pilot").glob("*.tsv"):
        for line in open(p, encoding="utf-8"):
            r = line.rstrip("\n").split("\t")
            if len(r) > 3 and r[0] not in d and r[3].isdigit():
                d[r[0]] = r[3]
    return d


def main():
    vids = sorted(p.name.split(".")[0] for p in preprocess.SUBS.glob("*.json3"))
    dates = upload_dates()
    rows = {r["canonical"]: r for _, r in lexicon.load(include_context=True)}
    df, df_ctx, mentions = Counter(), Counter(), Counter()
    by_year = defaultdict(Counter)
    failed = []
    with Pool() as pool:
        for i, (vid, res, err) in enumerate(pool.imap_unordered(_one, vids, chunksize=20), 1):
            if res is None:
                failed.append((vid, err))
                continue
            y = dates.get(vid, "")[:4] or "?"
            for k, (n, strict) in res.items():
                mentions[k] += n
                if strict:
                    df[k] += 1
                    by_year[k][y] += 1
                else:
                    df_ctx[k] += 1
            if i % 2000 == 0:
                print(f"{i}/{len(vids)}", flush=True)
    years = sorted({y for c in by_year.values() for y in c})
    out = []
    for k, r in rows.items():
        out.append({"canonical": k, "target_type": r["target_type"], "df": df[k], "df_ctx_only": df_ctx[k],
                    "mentions": mentions[k], **{f"df_{y}": by_year[k][y] for y in years}})
    out.sort(key=lambda r: -r["df"])
    with open(OUT / "target_df_full.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cls = defaultdict(lambda: Counter())
    for r in out:
        c = cls[r["target_type"]]
        c["targets"] += 1
        c["targets_df20"] += r["df"] >= 20
        c["mentions"] += r["mentions"]
    with open(OUT / "target_df_by_class.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target_type", "targets", "targets_df20", "mentions"])
        for t, c in sorted(cls.items(), key=lambda x: -x[1]["mentions"]):
            w.writerow([t, c["targets"], c["targets_df20"], c["mentions"]])
    print(f"영상 {len(vids)}개 (실패 {len(failed)}), 연도 {years}")
    for vid, err in failed[:5]:
        print("  실패", vid, err[:100])


if __name__ == "__main__":
    main()
