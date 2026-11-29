"""v7 프롬프트 (2026-11-18): 사전으로 찾은 대상 목록을 주고, 대상마다 발언 목록을 받는다. 호출 1번.

흐름
1. 코드: lexicon.find()로 자막에서 사전 대상을 찾음 (문맥 확인(?) 표기 포함)
   → 영상에 처음 나온 순서로 나열. 횟수는 넣지 않는다 (모델이 횟수를 중요도로 읽고 드문 대상을 대충 볼 수 있어서)
   → 정식이름과 다른 자막 표기(오인식·줄임말)만 괄호로 붙인다
2. LLM: 목록의 대상마다 발언 목록. 기간이 다르면 따로, 같은 기간·같은 취지는 하나만.
   (대상, 기간) 단위 합치기는 코드가 한다 (2026-11-09 설계). 목록 밖 대상(extra_calls)은 받지 않는다.
3. 스키마는 모든 영상에서 같다 (target은 문자열). 영상마다 enum을 바꾸면 스키마 준비 시간 때문에
   80분 영상 한 개에 152초가 걸렸음 (v7 첫 시험). 목록에 없는 이름은 코드가 표시한다.

판정 칸(is_forward·is_own_view·is_price_view)은 v5 기준 그대로 유지 — 첫 시험에서 오탐 대부분을 이 칸들이 걸렀음.
confidence는 말로 받는다 (gpt-5-mini는 logprob을 주지 않음). 예시 숫자는 넣지 않는다 (v3에서 예시 숫자를 따라 했음).
flatten()이 v5 calls 형태로 펴서 compare.py·뷰어·is_call을 그대로 쓴다.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lexicon  # noqa: E402
import prompt_v5 as v5  # noqa: E402

PROMPT_VERSION = "v7"
TARGET_TYPES = v5.TARGET_TYPES

_PATS = None


def _lex():
    global _PATS
    if _PATS is None:
        _PATS = lexicon.load(include_context=True)
    return _PATS


# v5의 판정 칸 설명(quote ~ is_price_view, direction ~ condition)을 그대로 가져온다
_V5_RULES = v5.SYSTEM[v5.SYSTEM.index("1. quote:"):v5.SYSTEM.index("5. target:")]
_V5_TAIL = v5.SYSTEM[v5.SYSTEM.index("7. direction:"):v5.SYSTEM.index("발언이 없는 영상이면")]
for _old, _new in [("7. direction:", "5. direction:"), ("8. call_type:", "6. call_type:"),
                   ("9. horizon:", "7. horizon:"), ("10. condition:", "8. condition:")]:
    assert _old in _V5_TAIL
    _V5_TAIL = _V5_TAIL.replace(_old, _new)

SYSTEM = f"""너는 한국 경제 유튜브 영상의 자막을 읽고, 정해진 투자 대상 각각에 대해 영상 속 사람이 어떤 방향 발언을 했는지 표로 옮기는 연구 보조원이다.
이 표는 나중에 "말한 방향이 실제 가격과 맞았는가"를 채점하는 데 쓰인다. 채점은 연구자가 따로 하므로 너는 맞았는지 판단하지 않는다.

## 입력
- 영상의 채널, 제목, 업로드일
- 대상 목록: 사전으로 자막에서 찾은 투자 대상을 영상에 처음 나온 순서로 나열한 것.
  괄호 안은 자막에 실제로 적힌 표기(음성 인식 오류·줄임말 포함)다.
  "문맥 확인"이 붙은 대상은 일반 단어와 겹치는 표기(예: '금', '삼성', '메타', '금리')로 찾은 것이라 실제로는 그 대상이 아닐 수 있다.
- YouTube 한국어 자동 자막. 문장부호가 불완전하고 음성 인식 오류가 많다. 줄바꿈은 말이 끊겼거나 화자가 바뀐 곳이다.
  영상 맨 앞에는 하이라이트 구간이 있을 수 있다. 같은 말이 본문에도 나오면 본문 쪽을 쓴다.

## 할 일
targets에 대상 목록의 **모든 대상을 목록 순서대로 한 번씩** 쓴다. 하나도 건너뛰지 않는다.
target에는 목록 줄 맨 앞의 이름만 그대로 쓴다 (괄호·[문맥 확인]·— 뒤 메모는 쓰지 않는다).
- 자막에서 그 대상이 나온 곳을 영상 끝까지 모두 확인한다. 대상 이름 없이 "이 회사", "그 종목", "지수가"처럼 가리키는 말도 문맥상 그 대상이면 포함한다.
- calls: 그 대상에 대한 방향 발언 목록. 언급만 되고 방향 발언이 없으면 빈 목록.
  - 기간이 다르면 따로 쓴다. 예: "단기로는 조정, 길게 보면 오른다" → 두 개 (short down, long up)
  - 같은 기간에 같은 취지의 반복은 가장 분명한 구간 하나만 쓴다.
  - 화자가 다르면 따로 쓴다.
  - 애매해도 쓰고 판정 칸에 솔직하게 표시한다.
- 목록에 없는 대상은 쓰지 않는다.

## 발언 칸을 채우는 순서
각 발언은 아래 순서대로, 앞 칸을 먼저 확정한 뒤 다음 칸을 쓴다.

{_V5_RULES}{_V5_TAIL}9. confidence: 이 발언이 '화자 본인의, 이 대상 가격에 대한, 앞으로의 방향 발언'이고 방향과 기간을 맞게 읽었다고 얼마나 확신하는지 0과 1 사이 숫자.
   말이 분명하고 대상·방향이 명확하면 높게, 자막이 깨졌거나 대상이 문맥상 추정이거나 방향이 모호하면 낮게.
"""

USER_TMPL = """채널: {channel}
제목: {title}
업로드일: {upload_date}

대상 목록:
{target_list}

자막:
{transcript}"""

_ITEM = v5.SCHEMA["schema"]["properties"]["calls"]["items"]
_CALL_PROPS = {k: v for k, v in _ITEM["properties"].items() if k not in ("target", "target_type")}
_CALL_PROPS["confidence"] = {"type": "number"}
_CALL_REQ = [k for k in _ITEM["required"] if k not in ("target", "target_type")] + ["confidence"]

SCHEMA = {
    "name": "target_calls",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["targets"],
        "properties": {
            "targets": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["target", "calls"],
                "properties": {
                    "target": {"type": "string"},
                    "calls": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False,
                        "required": _CALL_REQ, "properties": _CALL_PROPS}},
                }}},
        },
    },
}


def prepare(text):
    """자막 → (USER_TMPL에 넣을 칸, flatten에 넘길 정보)."""
    pats = _lex()
    found = lexicon.find(text, pats)
    rows = {r["canonical"]: r for _, r in pats}
    ctx_surface = {(r["canonical"], r["surface"]) for _, r in pats if r["needs_context"] == "1"}
    order = sorted(found, key=lambda k: min(pos for pos, _ in found[k]))  # 처음 나온 순서
    lines, ctx_only = [], []
    for k in order:
        surfs = list(dict.fromkeys(s for _, s in sorted(found[k])))  # 나온 순서, 중복 없이
        alias = [s for s in surfs if s.replace(" ", "") != k.replace(" ", "")]
        line = f"- {k}"
        if alias:
            line += f" (자막 표기: {', '.join(alias)})"
        if all((k, s) in ctx_surface for s in surfs):
            line += " [문맥 확인]"
            ctx_only.append(k)
        if rows[k]["note"]:
            line += f" — {rows[k]['note']}"
        lines.append(line)
    info = {"targets": order, "types": {k: rows[k]["target_type"] for k in order}, "context_only": ctx_only}
    return {"target_list": "\n".join(lines) or "(사전에서 찾은 대상 없음)"}, info


_NAME_TAIL = re.compile(r"\s*(\(자막 표기:.*|\[문맥 확인\].*|—.*)$")


def flatten(out, info):
    """모델 출력 → (v5 calls 형태 목록, 목록에서 빠뜨린 대상, 목록에 없는 이름)."""
    calls, seen, unknown = [], set(), []
    for t in out["targets"]:
        name = _NAME_TAIL.sub("", t["target"]).strip().lstrip("-").strip()  # 모델이 목록 줄을 통째로 복사한 경우
        seen.add(name)
        if name not in info["types"]:
            unknown.append(name)
        for c in t["calls"]:
            calls.append({**c, "target": name, "target_type": info["types"].get(name, "other"),
                          "in_list": name in info["types"]})
    skipped = [k for k in info["targets"] if k not in seen]
    return calls, skipped, unknown


def is_call(c: dict) -> bool:
    """v5 기준 + 목록에 있는 대상만."""
    return v5.is_call(c) and c.get("in_list", True)
