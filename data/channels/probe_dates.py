"""flat-playlist에는 업로드 날짜가 없어서, 채널별로 500번째마다 영상 하나의 실제 날짜를 받아 둔다.
extract_guests.py가 이 표본 날짜 사이를 선형 보간해 영상별 날짜를 추정한다.

출력: interview_videos/date_probes.json {channel_id: {index: "YYYYMMDD"}}
"""
import json
import subprocess
import time
from pathlib import Path

SRC = Path(__file__).parent / "interview_videos"
STEP = 500
STOP_BEFORE = "20251001"  # 12개월 창보다 조금 더 과거까지 찍으면 멈춘다


def upload_date(video_id: str) -> str:
    res = subprocess.run(
        ["yt-dlp", "--skip-download", "--no-warnings", "--print", "upload_date",
         f"https://www.youtube.com/watch?v={video_id}"],
        capture_output=True, text=True, timeout=60)
    return res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""


def main() -> None:
    out = SRC / "date_probes.json"
    probes = json.loads(out.read_text()) if out.exists() else {}
    for path in sorted(SRC.glob("UC*.json")):
        cid = path.stem
        entries = json.load(open(path))["entries"]
        got = probes.setdefault(cid, {})
        idxs = list(range(0, len(entries), STEP)) + [len(entries) - 1]
        for i in idxs:
            if str(i) in got:
                continue
            got[str(i)] = upload_date(entries[i]["id"])
            out.write_text(json.dumps(probes, indent=1))
            print(cid, i, got[str(i)], flush=True)
            time.sleep(1.5)
            if got[str(i)] and got[str(i)] < STOP_BEFORE:
                break


if __name__ == "__main__":
    main()
