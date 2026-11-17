"""v6b 프롬프트 (2026-11-18): 호출 2번 — ① 대상 목록(인벤토리) → ② 자막 원문 + 목록으로 v5 칸 채우기.

요약을 먼저 받는 대신 '대상 목록'을 받는 이유
- 요약은 quote·조건·누구 의견인지를 뭉개므로, 2단계는 어차피 자막 원문을 다시 봐야 한다.
- 목록은 2단계의 체크리스트 역할만 한다 → 긴 영상 뒷부분 대상 누락(recall)을 줄이는 게 목적.

1단계는 넓게(애매해도 올림), 2단계는 v5 판정 칸으로 거른다.
2단계 calls 칸은 v5와 똑같아서 compare.py·뷰어·is_call 그대로 쓴다.
"""
import prompt_v5 as v5

PROMPT_VERSION = "v6b"
TARGET_TYPES = v5.TARGET_TYPES
is_call = v5.is_call

_TYPE_LINES = "\n".join(f"   - {k}: {v}" for k, v in TARGET_TYPES.items())

# ── 1단계: 대상 목록 ─────────────────────────────────────────────
INV_SYSTEM = f"""너는 한국 경제 유튜브 영상의 자막을 읽고, 영상에서 **가격 방향이나 사고팔기가 언급된 투자 대상**의 목록을 만드는 연구 보조원이다.
이 목록은 다음 단계에서 발언을 하나씩 정확히 옮겨 적을 때 빠뜨린 것이 없는지 확인하는 체크리스트로 쓰인다.
그러니 정확성보다 **빠짐없음**이 중요하다. 애매하면 목록에 올린다.

## 입력
- 영상의 채널, 제목, 업로드일, 그리고 YouTube 한국어 자동 자막 (문장부호 불완전, 음성 인식 오류 많음).
- 영상 맨 앞에 하이라이트 구간이 있을 수 있다. 같은 말이 본문에도 나오면 본문 쪽 위치를 쓴다.

## 방법
자막을 **처음부터 끝까지** 읽는다. 긴 영상일수록 뒷부분에서 빠뜨리기 쉬우니 마지막까지 확인한다.
투자 대상(지수, 종목, 업종, 환율, 금리, 원자재, 암호화폐)이 오른다·내린다·사라·팔아라·비중·조심하라 같은 말과 함께 나오는 곳을 모두 찾는다.
방향의 이유가 되는 지표(물가, 실적, 점유율, 제품 가격)는 대상이 아니다. 그 이유로 오르거나 내린다고 한 투자 대상을 쓴다.
같은 대상이 영상 여러 곳에서 다른 취지(다른 방향·다른 기간·다른 사람)로 나오면 따로 올린다. 같은 취지의 반복은 한 번만.

## 칸
- target: 대상의 정식 이름 (예: "코스피", "SK하이닉스", "반도체", "원/달러 환율", "미국 10년 국채금리")
- target_type:
{_TYPE_LINES}
- anchor: 그 언급이 있는 자막을 글자 그대로 10~30자 복사 (위치 확인용, 고치지 말 것)
- position: early(앞 1/3) | middle(가운데 1/3) | late(뒤 1/3)
- whose: own(화자 본인 생각) | relayed(증권사·기관·언론·경영진 전망을 옮김) | unclear
- gist: 무슨 취지인지 한 줄 (예: "하반기 반등 기대", "단기 조정 주의, 분할 매수 권유")

언급이 없는 영상이면 빈 목록을 낸다."""

INV_USER_TMPL = v5.USER_TMPL

INV_SCHEMA = {
    "name": "inventory",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["target", "target_type", "anchor", "position", "whose", "gist"],
                    "properties": {
                        "target": {"type": "string"},
                        "target_type": {"type": "string", "enum": list(TARGET_TYPES)},
                        "anchor": {"type": "string"},
                        "position": {"type": "string", "enum": ["early", "middle", "late"]},
                        "whose": {"type": "string", "enum": ["own", "relayed", "unclear"]},
                        "gist": {"type": "string"},
                    },
                },
            }
        },
    },
}

# ── 2단계: 목록을 체크리스트로 v5 칸 채우기 ─────────────────────────
_CHECK = """## 대상 목록 (체크리스트)
입력에는 앞 단계에서 만든 '대상 목록'이 함께 온다. 목록은 빠짐없이 넓게 뽑은 것이라 틀린 항목도 있다.
- 목록의 항목마다 anchor 근처 자막을 직접 읽고, 발언이 있으면 calls에 옮긴다.
- 목록의 target 이름·종류·whose를 그대로 믿지 말고 자막을 보고 다시 판단한다. 판정 칸(is_forward, is_own_view, is_price_view)은 평소처럼 솔직하게 채운다.
- 목록에 있지만 자막을 보니 투자 대상의 방향 발언이 아니면, 그래도 calls에 넣고 판정 칸을 false로 둔다.
- 목록에 없는 발언을 자막에서 찾으면 그것도 넣는다.

"""

_END = "발언이 없는 영상이면 빈 목록을 낸다."
assert _END in v5.SYSTEM
SYSTEM = v5.SYSTEM.replace(_END, _CHECK + _END)

USER_TMPL = """채널: {channel}
제목: {title}
업로드일: {upload_date}

대상 목록 (앞 단계 결과):
{inventory}

자막:
{transcript}"""

SCHEMA = v5.SCHEMA


def format_inventory(items: list[dict]) -> str:
    """2단계 입력에 넣을 목록 문자열. 비어 있으면 그렇게 알린다."""
    if not items:
        return "(앞 단계에서 찾은 대상 없음 — 자막을 직접 확인)"
    return "\n".join(
        f"{i}. {x['target']} [{x['target_type']}] / {x['position']} / {x['whose']} / {x['gist']} / anchor: \"{x['anchor']}\""
        for i, x in enumerate(items, 1))
