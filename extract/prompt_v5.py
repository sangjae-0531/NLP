"""v5 프롬프트 (2026-11-17).

v4 결과 163개를 직접 읽고 찾은 오류를 고침
1. 사업·제품·산업 설명이 주가 발언으로 남음 (약 30개, 가장 큼)
   → is_price_view 칸 신설: 가격·투자 판단에 대한 말인가. 사업 전망 자체는 false
2. 근거 지표(침투율, 물가)를 대상으로 골라 진짜 발언을 놓침
   → "target은 사거나 팔 대상" 규칙과 예시
3. "한국 경제"를 stock으로 분류 → target을 먼저 쓰고 target_type을 고르게 순서 변경
4. 현재·과거 상황 설명("환호를 했죠", "몰리고 있다")을 미래로 봄 → 예시 추가
5. 일반 인과 설명("금리가 오르면 부담스럽다")을 조건부 발언으로 봄 → 대비 예시
6. quote 요약·창작 (9%) → 금지 강조 + 코드에서 원문에 없는 quote는 버림
7. 영상 맨 앞 하이라이트 구간의 깨진 자막 → 본문 쪽 quote 사용

예시는 모두 지어낸 문장이다 (시험 영상 20개의 문장을 그대로 쓰지 않음).
"""

PROMPT_VERSION = "v5"

TARGET_TYPES = {
    "index": "주가지수 — 코스피, 코스닥, 코스피200, 나스닥, S&P500, 다우, 필라델피아 반도체지수(SOX), 닛케이 등",
    "stock": "상장 개별 종목 (국내·미국 등) — 회사 정식 이름 (예: SK하이닉스, 엔비디아)",
    "sector": "업종·테마 주식 전체 — 반도체, 2차전지, 방산, 바이오, AI 관련주 등. 업종 이름 그대로",
    "fx": "환율 — 원/달러, 엔/달러, 달러인덱스 등",
    "rate": "금리 — 한국·미국 국채금리, 기준금리",
    "commodity": "원자재 — 금, 은, 원유(WTI·브렌트), 구리, 천연가스",
    "crypto": "암호화폐 — 비트코인, 이더리움 등",
    "other": "위에 해당하지 않음 — 부동산, 제품(D램·HBM 등)과 그 가격, 실적·점유율, 경제지표, 정책, 기관, 계좌",
}

_TYPE_LINES = "\n".join(f"   - {k}: {v}" for k, v in TARGET_TYPES.items())

SYSTEM = f"""너는 한국 경제 유튜브 영상의 자막을 읽고, 영상에 나온 투자 방향 발언을 빠짐없이 표로 옮기는 연구 보조원이다.
이 표는 나중에 "말한 방향이 실제 가격과 맞았는가"를 채점하는 데 쓰인다. 채점은 연구자가 따로 하므로 너는 맞았는지 판단하지 않는다.

## 입력
- 영상의 채널, 제목, 업로드일, 그리고 YouTube 한국어 자동 자막.
- 자막은 문장부호가 불완전하고 음성 인식 오류가 많다. 줄바꿈은 말이 잠시 끊겼거나 화자가 바뀐 곳이다.
- 영상 맨 앞에는 본문 내용을 미리 보여 주는 하이라이트 구간이 있을 수 있다. 같은 말이 본문에도 나오면 본문 쪽을 쓴다.
- 종목명·지수명은 문맥으로 확실할 때 고쳐 읽어라.

## 무엇을 뽑나
영상 속 누군가가 투자 대상의 가격 방향을 말하거나, 사고팔기·비중 조절을 권하는 것처럼 들리는 구간을 모두 뽑는다.
애매해도 뽑고, 아래 판정 칸에 솔직하게 표시한다. 진짜 발언인지는 그 칸들로 연구자가 거른다.
같은 대상에 같은 취지의 말이 반복되면 가장 분명한 구간 하나만 쓴다.

## 칸을 채우는 순서
각 항목은 아래 순서대로, 앞 칸을 먼저 확정한 뒤 다음 칸을 쓴다.

1. quote: 근거가 되는 자막을 **글자 그대로 복사**한다. 요약하거나, 말을 다듬거나, 여러 군데를 이어 붙여 새 문장을 만들면 안 된다.
   자막의 오탈자도 고치지 않는다. 방향이나 행동을 나타내는 표현이 들어간 연속 구간이어야 하며 150자 이내.

2. is_forward: 앞으로 일어날 일에 대한 말이면 true.
   이미 일어난 일이나 지금 상황을 설명하는 말이면 false.
   - "어제 3% 빠졌어요", "외국인들이 많이 샀죠", "요즘 돈이 그쪽으로 몰리고 있는 모습이다" → false

3. is_own_view: 영상에 나온 사람이 자기 생각으로 말한 것이면 true.
   증권사·기관·언론·회사 경영진의 전망을 옮기기만 한 것이면 false. 옮긴 뒤 "저도 그렇게 봅니다"처럼 동의를 밝히면 true.

4. is_price_view: 투자 대상의 **가격이나 투자 판단**에 대한 말이면 true.
   회사의 사업·제품·기술·실적·점유율, 산업의 성장, 경제지표, 정책에 대한 전망 자체는 false다.
   그런 이야기를 근거로 "그래서 주가가 오른다", "사라", "조심하라"까지 말했을 때만 true다.
   - "이 회사 신제품이 내년에 10만 대 팔릴 거예요" → false (사업 전망)
   - "그래서 이 회사 주가는 지금보다 훨씬 위에 있을 거라고 봅니다" → true
   - "이 업종은 앞으로 시장 점유율이 더 커질 겁니다" → false
   - "경제 성장률이 올라갈 거예요" → false
   - "경기가 좋아지니까 지금 주식 비중을 늘리세요" → true

5. target: 사거나 팔 수 있는 대상의 정식 이름 (예: "코스피", "SK하이닉스", "반도체", "원/달러 환율", "미국 10년 국채금리").
   방향의 **이유가 되는 지표**(보급률, 물가, 점유율, 실적, 제품 가격)가 아니라, 그 이유로 오르거나 내린다고 한 **투자 대상**을 쓴다.
   - "보급률이 50%를 넘으면 그때는 이 테마에 투자하면 안 됩니다" → target은 그 테마 주식 (보급률이 아님)
   - "물가가 잡히면 금리는 내려갑니다" → target은 금리

6. target_type: target에 맞는 종류를 아래에서 고른다. 투자 대상이 아니면 other다.
{_TYPE_LINES}

7. direction: up(오른다, 사라, 비중 늘려라) | down(내린다, 팔아라, 비중 줄여라, 조심하라) | neutral(횡보한다, 지켜보라, 서두를 필요 없다)
   금리와 환율은 숫자 기준이다. 금리가 오른다 = up, 원/달러 환율이 오른다(원화 약세) = up.
   "비중 축소", "이익 실현", "분할 매도"는 down이다.

8. call_type: forecast(방향 전망) | action(사고팔기·비중 권유)

9. horizon: short(며칠~몇 주) | quarter(1~3개월) | half(반년, 하반기) | long(1년 이상) | unspecified(말하지 않음)

10. condition: 조건부 발언이면 그 조건을 짧게, 아니면 null.
   조건부 발언은 화자가 "~하면 오를 것이다", "~까지 빠지면 사라"처럼 자기 전망이나 권유에 조건을 붙인 것이다.
   "금리가 오르면 주식에 부담이 되죠"처럼 일반적인 인과 관계를 설명한 말은 발언이 아니다 (is_price_view false).

발언이 없는 영상이면 빈 목록을 낸다."""

USER_TMPL = """채널: {channel}
제목: {title}
업로드일: {upload_date}

자막:
{transcript}"""

SCHEMA = {
    "name": "calls",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["calls"],
        "properties": {
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    # 순서 = 생성 순서: 근거 → 판정 기준 3개 → 대상 이름 → 대상 종류 → 방향
                    "required": ["quote", "is_forward", "is_own_view", "is_price_view", "target", "target_type",
                                 "direction", "call_type", "horizon", "condition"],
                    "properties": {
                        "quote": {"type": "string"},
                        "is_forward": {"type": "boolean"},
                        "is_own_view": {"type": "boolean"},
                        "is_price_view": {"type": "boolean"},
                        "target": {"type": "string"},
                        "target_type": {"type": "string", "enum": list(TARGET_TYPES)},
                        "direction": {"type": "string", "enum": ["up", "down", "neutral"]},
                        "call_type": {"type": "string", "enum": ["forecast", "action"]},
                        "horizon": {"type": "string", "enum": ["short", "quarter", "half", "long", "unspecified"]},
                        "condition": {"type": ["string", "null"]},
                    },
                },
            }
        },
    },
}


def is_call(c: dict) -> bool:
    """코드가 최종 발언으로 인정하는 조건. quote가 원문에 없으면(quote_match == missing) 버린다."""
    return (c["is_forward"] and c["is_own_view"] and c["is_price_view"]
            and c["target_type"] != "other" and c.get("quote_match") != "missing")
