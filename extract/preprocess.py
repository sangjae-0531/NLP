"""json3 자동 자막 → LLM 입력용 깨끗한 텍스트 (타임스탬프 없음) + quote → 시각 역매칭.

전처리 규칙 (2026-11-17, 파일럿 713개 자막 전수 조사 기준)
- 소리 태그 삭제: [음악] [웃음] [콧방귀] [목을 가다듬음] [한숨] [박수] 등 대괄호 태그 전부
- `>>` (YouTube가 붙이는 화자 전환 표시, 파일럿에 44,121회): 기호는 지우고 문단을 나눔
- 말버릇 삭제: 단독으로 쓰인 "어", "음", "엄" (뒤에 붙은 , . 포함). "뭐/좀/이제/그/막/아"는 뜻이 있을 수 있어 남김
- 같은 문장이 연달아 반복된 자막 이벤트는 하나만 남김
- 문단 나누기: 말이 2초 이상 끊긴 곳, 화자 전환, 문장이 끝났고 문단이 250자를 넘은 곳 (최대 500자)
- 타임스탬프는 넣지 않는다. 시각은 quote를 원문 단어 시각에 다시 매칭해서 구한다 (locate)

사용: python extract/preprocess.py VIDEO_ID   # 정리된 텍스트와 토큰 절감량 출력
"""
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBS = ROOT / "data" / "pilot" / "subs"
FULL_SUBS = ROOT / "data" / "full" / "subs"

TAG = re.compile(r"\[[^\]]{1,20}\]")
FILLER = re.compile(r"^(어|음|엄)[,.]?$")
SENT_END = re.compile(r"[.?!]$|(요|다|죠|까)$")
GAP_MS = 2000
SOFT_MAX, HARD_MAX = 250, 500


@dataclass
class Clean:
    text: str                 # LLM에 넣을 텍스트 (문단은 \n)
    words: list[tuple[int, int, str]]  # (text 안 시작 위치, 시각 ms, 단어)
    raw_words: int
    kept_words: int


def _raw_words(video_id: str):
    """json3 → [(시각 ms, 단어, 화자전환 여부)]"""
    name = f"{video_id}.ko-orig.json3"
    path = SUBS / name
    if not path.exists():  # 파일럿에 없는 영상(정답지 60개 등)은 전체 수집본에서 찾는다
        path = FULL_SUBS / name
    d = json.loads(path.read_text(encoding="utf-8"))
    out, prev_event = [], None
    for e in d["events"]:
        segs = e.get("segs") or []
        event_text = "".join(s.get("utf8", "") for s in segs).strip()
        if not event_text or event_text == prev_event:
            continue
        prev_event = event_text
        for s in segs:
            t = e["tStartMs"] + s.get("tOffsetMs", 0)
            piece = s.get("utf8", "")
            turn = ">>" in piece
            piece = TAG.sub(" ", piece.replace(">>", " "))
            toks = piece.split()
            if turn:
                out.append((t, None, True))
            for w in toks:
                out.append((t, w, False))
    return out


def clean(video_id: str) -> Clean:
    raw = _raw_words(video_id)
    parts: list[str] = []
    words: list[tuple[int, int, str]] = []
    para_len, pos, last_t, raw_n = 0, 0, None, 0

    def newline():
        nonlocal para_len, pos
        if parts and parts[-1] != "\n":
            parts.append("\n")
            pos += 1
        para_len = 0

    for t, w, turn in raw:
        if turn:
            newline()
            continue
        raw_n += 1
        if FILLER.match(w):
            continue
        if last_t is not None and t - last_t >= GAP_MS:
            newline()
        elif para_len >= HARD_MAX or (para_len >= SOFT_MAX and words and SENT_END.search(words[-1][2])):
            newline()
        if parts and parts[-1] != "\n":
            parts.append(" ")
            pos += 1
        words.append((pos, t, w))
        parts.append(w)
        pos += len(w)
        para_len += len(w) + 1
        last_t = t
    return Clean("".join(parts).strip(), words, raw_n, len(words))


def _norm_with_map(s: str):
    keep, idx = [], []
    for i, ch in enumerate(s):
        if ch.isalnum():
            keep.append(ch)
            idx.append(i)
    return "".join(keep), idx


def locate(c: Clean, quote: str) -> tuple[int | None, str]:
    """quote의 시작 시각(초)과 매칭 종류(exact | fuzzy | missing)."""
    text_n, idx = _norm_with_map(c.text)
    q, _ = _norm_with_map(quote)
    if not q:
        return None, "missing"
    hit, kind = text_n.find(q), "exact"
    if hit < 0:
        # 앞부분 12자 → 안 되면 8자 조각들 중 가장 먼저 맞는 곳
        hit, kind = text_n.find(q[:12]), "fuzzy"
        if hit < 0:
            grams = [(i, q[i:i + 8]) for i in range(0, max(1, len(q) - 7), 4)]
            found = [(text_n.find(g), i) for i, g in grams]
            found = [(h - i, i) for h, i in found if h >= 0]
            if len(found) < max(1, len(grams) * 0.5):
                return None, "missing"
            hit = min(h for h, _ in found)
            hit = max(0, hit)
    char = idx[hit]
    t = max((wt for p, wt, _ in c.words if p <= char), default=c.words[0][1] if c.words else 0)
    return t // 1000, kind


def context(c: Clean, t_sec: int, before: int = 40, after: int = 60) -> str:
    """t_sec 앞뒤 구간의 정리된 텍스트 (v3식 2단계 분류용)."""
    lo, hi = (t_sec - before) * 1000, (t_sec + after) * 1000
    sel = [(p, w) for p, wt, w in c.words if lo <= wt <= hi]
    if not sel:
        return ""
    return c.text[sel[0][0]: sel[-1][0] + len(sel[-1][1])]


if __name__ == "__main__":
    import tiktoken
    sys.path.insert(0, str(Path(__file__).parent))
    from v3 import lines
    vid = sys.argv[1] if len(sys.argv) > 1 else "20CfUYvXQxM"
    enc = tiktoken.get_encoding("o200k_base")
    old = "\n".join(f"[{t // 60:02d}:{t % 60:02d}] {x}" for t, x in lines(vid))
    c = clean(vid)
    a, b = len(enc.encode(old)), len(enc.encode(c.text))
    print(f"기존 {a:,}토큰 → 정리 후 {b:,}토큰 ({1 - b / a:.0%} 감소), 단어 {c.raw_words:,} → {c.kept_words:,}, 문단 {c.text.count(chr(10)) + 1}개\n")
    print(c.text[:1500])
