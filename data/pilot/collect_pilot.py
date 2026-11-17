"""1개월 파일럿: 메인 후보 15개 채널 + 단독 세션 연 20회 이상 출연자 25명의 자동 자막을 받는다.

기간: 2026-10-01 ~ 2026-10-31 (업로드일 기준)
- 메인 채널: /videos 탭을 최신순으로 훑다가 기간보다 오래된 영상이 나오면 멈춘다.
- 라이브 다시보기는 받지 않는다 (잡담·채팅 응대가 많고 토큰의 40% 이상을 차지).
  업로드가 적은 채널은 수집 후 발언 수 기준으로 한 번에 뺀다.
- 출연자: ../channels/guests_by_video.csv 에서 기간 근처(보간 날짜 ±7일) 단독·시황 세션을 고르고,
  세션에 풀버전이 있으면 풀버전만, 없으면 1부·2부를 모두 받는다. 실제 업로드일로는 측정 단계에서 다시 거른다.

출력: subs/{video_id}.ko-orig.json3, meta_main.tsv, meta_guest.tsv, archive.txt, collect.log
"""
import csv
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
CHANNELS = HERE.parent / "channels"
START, END = "20261001", "20261031"
GUEST_MIN_SOLO = 20

META = "%(id)s\t%(channel_id)s\t%(channel)s\t%(upload_date)s\t%(duration)s\t%(live_status)s\t%(title)s"
BASE = [
    "yt-dlp", "--skip-download", "--no-simulate", "--no-warnings", "--ignore-errors",
    "--write-auto-subs", "--sub-langs", "ko-orig", "--sub-format", "json3",
    "--download-archive", str(HERE / "archive.txt"),
    "--sleep-requests", "1", "--sleep-subtitles", "2",
    "-o", str(HERE / "subs/%(id)s.%(ext)s"),
]


def run(args: list[str], meta: str) -> None:
    cmd = BASE + ["--print-to-file", META, str(HERE / meta)] + args
    with open(HERE / "collect.log", "a") as log:
        subprocess.run(cmd, stdout=log, stderr=log)


def main_channel_ids() -> list[tuple[str, str]]:
    rows = csv.DictReader(open(CHANNELS / "channel_candidates.csv", encoding="utf-8-sig"))
    return [(r["name"], r["channel_id"]) for r in rows if r["main_candidate"] == "Y"]


def guest_video_ids() -> list[str]:
    counts = csv.DictReader(open(CHANNELS / "guest_counts.csv", encoding="utf-8-sig"))
    guests = {r["guest"] for r in counts if int(r["solo_sessions"]) >= GUEST_MIN_SOLO}
    sessions = defaultdict(list)
    for r in csv.DictReader(open(CHANNELS / "guests_by_video.csv", encoding="utf-8-sig")):
        if (r["guests"] in guests and r["n_guests"] == "1" and r["market"] == "1"
                and "20260924" <= r["upload_date"] <= "20261107"):
            sessions[r["session"]].append(r)
    ids = []
    for videos in sessions.values():
        full = [r for r in videos if "풀" in r["part"] or "full" in r["part"].lower()]
        ids += [r["video_id"] for r in (full[:1] or videos)]
    return ids


def sync_archive() -> None:
    """--skip-download면 yt-dlp가 archive에 기록하지 않으므로, 받아 둔 자막 파일로 archive를 만든다."""
    ids = sorted(p.name.split(".")[0] for p in (HERE / "subs").glob("*.json3"))
    (HERE / "archive.txt").write_text("".join(f"youtube {i}\n" for i in ids))


def main() -> None:
    (HERE / "subs").mkdir(exist_ok=True)
    sync_archive()
    t0 = time.time()
    window = ["--match-filters", f"upload_date <= {END} & live_status != was_live",
              "--break-match-filters", f"upload_date >= {START}", "--playlist-end", "200"]
    for name, cid in main_channel_ids():
        print(f"[main] {name}", flush=True)
        run(window + [f"https://www.youtube.com/channel/{cid}/videos"], "meta_main.tsv")
    ids = guest_video_ids()
    print(f"[guest] {len(ids)} videos", flush=True)
    (HERE / "guest_urls.txt").write_text("\n".join(f"https://www.youtube.com/watch?v={i}" for i in ids))
    run(["--match-filters", "live_status != was_live", "-a", str(HERE / "guest_urls.txt")], "meta_guest.tsv")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
