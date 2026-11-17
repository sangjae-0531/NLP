"""json3 자동 자막을 사람이 읽을 수 있는 txt로 바꾼다.

사용: python to_txt.py [N]   # pilot_videos.csv에서 업로드일 최신순 N개 (기본 20)
출력: txt/{업로드일}_{채널}_{video_id}.txt  — 헤더(채널·제목·날짜·URL) + [mm:ss] 줄 단위 자막
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "txt"


def lines(path: Path) -> list[str]:
    out = []
    for e in json.loads(path.read_text(encoding="utf-8"))["events"]:
        text = "".join(s.get("utf8", "") for s in e.get("segs", [])).replace("\n", " ").strip()
        if text:
            t = e["tStartMs"] // 1000
            out.append(f"[{t // 60:02d}:{t % 60:02d}] {text}")
    return out


def main(n: int) -> None:
    rows = [r for r in csv.DictReader(open(HERE / "pilot_videos.csv", encoding="utf-8-sig")) if r["has_subs"] == "1"]
    rows.sort(key=lambda r: r["upload_date"], reverse=True)
    OUT.mkdir(exist_ok=True)
    for r in rows[:n]:
        sub = HERE / "subs" / f"{r['video_id']}.ko-orig.json3"
        d = r["upload_date"]
        mins = int(float(r["duration"] or 0)) // 60
        header = [
            f"채널: {r['channel']} ({r['source']})",
            f"제목: {r['title']}",
            f"업로드: {d[:4]}-{d[4:6]}-{d[6:]}  |  길이: {mins}분",
            f"URL: https://www.youtube.com/watch?v={r['video_id']}",
            "※ YouTube 한국어 자동 자막(ko-orig) 원문, 수정 없음",
            "",
        ]
        chan = re.sub(r'[\\/:*?"<>|\s]+', "_", r["channel"])[:20]
        dest = OUT / f"{d}_{chan}_{r['video_id']}.txt"
        dest.write_text("\n".join(header + lines(sub)) + "\n", encoding="utf-8")
        print(dest.name)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
