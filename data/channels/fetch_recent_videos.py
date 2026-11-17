"""채널 후보 중 확인 대상(메인 후보·확인필요·보류)의 최근 영상 제목을 yt-dlp로 받는다.

1. youtube-rank 출신이라 channel_id가 없는 채널은 상세 페이지(wr_id)에서 ID를 찾는다.
2. 채널 /videos 탭에서 최근 영상 50개의 제목·ID를 flat-playlist로 받는다 (영상 페이지는 열지 않음).
3. 결과는 recent_videos/{channel_id}.json 에 저장하고, 이미 받은 채널은 건너뛴다.
"""
import csv
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "recent_videos"
N_VIDEOS = 50
UA = "Mozilla/5.0"


def sleep():
    time.sleep(random.uniform(3, 5))


def resolve_from_youtube_rank(wr_id: str) -> str:
    url = f"https://youtube-rank.com/board/bbs/board.php?bo_table=youtube&wr_id={wr_id}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore")
    m = re.search(r"channel_id=(UC[A-Za-z0-9_-]{22})", html)
    return m.group(1) if m else ""


def fetch_videos(channel_id: str) -> tuple[list[dict], str]:
    cmd = [
        "yt-dlp", "--flat-playlist", "--dump-single-json", "--no-warnings",
        "--playlist-end", str(N_VIDEOS),
        "--extractor-args", "youtube:lang=ko",  # 없으면 제목이 영어 자동 번역본으로 옴
        f"https://www.youtube.com/channel/{channel_id}/videos",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[-300:])
    data = json.loads(res.stdout)
    return [
        {"id": e.get("id"), "title": e.get("title"), "duration": e.get("duration"),
         "view_count": e.get("view_count")}
        for e in data.get("entries", [])
    ], data.get("channel") or data.get("title")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cand_path = HERE / "channel_candidates.csv"
    rows = list(csv.DictReader(open(cand_path, encoding="utf-8-sig")))

    wr_ids = {}
    with open(HERE / "raw/youtube_rank_finance_20261102.tsv", encoding="utf-8") as f:
        for _, wr_id, name, _ in csv.reader(f, delimiter="\t"):
            wr_ids[name] = wr_id

    targets = [r for r in rows if r["main_candidate"] in ("Y", "확인필요", "보류")]
    print(f"{len(targets)} channels to check", flush=True)

    ids_path = HERE / "resolved_ids.json"
    resolved = json.loads(ids_path.read_text()) if ids_path.exists() else {}

    for i, r in enumerate(targets, 1):
        name = r["name"]
        cid = r["channel_id"] or resolved.get(name, "")
        try:
            if not cid and name in wr_ids:
                cid = resolve_from_youtube_rank(wr_ids[name])
                resolved[name] = cid
                ids_path.write_text(json.dumps(resolved, ensure_ascii=False, indent=1))
                sleep()
            if not cid:
                print(f"[{i}] {name}: channel_id 없음, 건너뜀", flush=True)
                continue
            out = OUT / f"{cid}.json"
            if out.exists():
                print(f"[{i}] {name}: 이미 있음", flush=True)
                continue
            videos, yt_name = fetch_videos(cid)
            out.write_text(json.dumps(
                {"name": name, "youtube_name": yt_name, "channel_id": cid, "videos": videos},
                ensure_ascii=False, indent=1))
            print(f"[{i}] {name}: {len(videos)}개", flush=True)
        except Exception as e:  # 한 채널 실패가 전체를 멈추지 않게
            print(f"[{i}] {name}: 실패 {e}", file=sys.stderr, flush=True)
        sleep()


if __name__ == "__main__":
    main()
