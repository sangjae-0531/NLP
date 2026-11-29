# 2단계 발언 분류기 실험 사전 등록 메모 (2026-11-29)

`dev` 30영상(370쌍, 정답 방향 콜 63건)에 대한 반복 튜닝·과적합을 막기 위해, 마지막 `dev` 실험(`stage2_medium_qfirst`) 실행 **이전에** 모델 선택·임계값 결정·`test` 최종 평가 규칙을 아래 5가지로 고정한다.

## 1. 실험 대상 (마지막 `dev` 비교 1회)
- **기존 후보 (`stage2_medium`)**: 발췌 창 `앞 2문단 + 뒤 3문단 (최대 5,000자)`, 스키마 순서 `[is_forward, is_own_view, is_price_view, direction, horizon, quote]` (3게이트).
- **신규 후보 (`stage2_medium_qfirst`)**: 동일 발췌 창, 스키마 순서 `[quote, is_target_match, is_forward, is_own_view, is_price_view, direction, horizon]` (`quote` 선행 + 대상 일치 `is_target_match` 게이트 추가, 총 4게이트).
- **동일 기반 모델**: `gpt-4.1-mini-2025-04-14`, `temperature=0`, `logprobs=True, top_logprobs=20`.
- **폐기 확정 규칙**: `quote` 내 `matched_surfaces` 문자열 포함 여부 필터는 `dev` 검증 결과 정밀도 개선이 미미(+1.8%p)하고 재현율 손실(-9.5%p)이 커 채택하지 않는다.

## 2. 확신도 지표 고정 (1개)
- 모델·임계값 선택에 사용하는 확신도 지표는 **`min_all_margin`** 단일 지표로 고정한다.
  - `stage2_medium`: $\min(\text{margin\_forward}, \text{margin\_own}, \text{margin\_price}, \text{dir\_margin})$
  - `stage2_medium_qfirst`: $\min(\text{margin\_target}, \text{margin\_forward}, \text{margin\_own}, \text{margin\_price}, \text{dir\_margin})$
  - 각 margin은 공백/접두사 변형을 배제한 의미상 경쟁 토큰(`true`↔`false`, `{up,down,neutral,none}` 중 차순위)과의 logprob 차이로 계산한다.
- 보조 지표(`dir_margin`, `gate_min_margin`, `joint_logprob`)는 진단용으로 CSV에 기록하고 ROC/PR-AUC만 참고 보고하되, 선택 자유도를 늘리지 않기 위해 CV·채택에는 사용하지 않는다.

## 3. 임계값 결정 규칙 (영상 단위 5-fold CV)
- 두 설정 간 margin 스케일 차이를 통제하기 위해, 임계값 후보는 예측 콜 중 **상위 유지 비율 `keep_ratio` ∈ `{1.0, 0.8, 0.6, 0.4}`**로 고정한다.
- `dev` 30영상을 `stratum` 층화 **영상 단위 5-fold (fold당 6영상, 고정 시드 `20261129`)**로 분할한다.
  - 각 fold의 훈련 24영상에서 주 지표(아래 #4)를 최대화하는 `keep_ratio`와 대응 `min_all_margin` 분위수 컷오프를 결정해 검증 6영상에 적용한다(out-of-fold, OOF).
  - fold별 선택 `keep_ratio`, 컷오프 값, 검증 성능을 모두 기록한다.
- 최종 `test` 적용 시에는 5-fold CV에서 가장 많이 선택된 `keep_ratio`(동률 시 더 높은 Precision 쪽)를 `dev` 전체 30영상 예측에 적용해 얻은 **고정 스칼라 컷오프 $c^*$**를 `test`에 1회 적용한다.

## 4. 주 지표 및 모델 채택 조건
- **주 지표**: **Strict F1** (상위 70개 자산 그룹 기준, `up`/`down` 방향까지 일치), **제약 조건: Flip% < 5.0%**.
- **채택 조건**: `dev` 5-fold OOF CV 기준 주 지표(Strict F1)에서 **`qfirst - medium` 쌍대 영상 부트스트랩 95% 신뢰구간 하한이 0보다 크면(`lo > 0`) `qfirst` 채택**, 그렇지 않으면 더 단순한 기존 **`medium` 채택**.
- 보조 비교로 `raw`(컷오프 없음) Strict F1의 쌍대 95% CI, 전체 오탐의 `none_reason`별 전후 비교(`P/M/B/Q/G/neutral/conflict/FLIP`), `min_all_margin` ROC-AUC/PR-AUC도 함께 기록한다.

## 5. 봉인된 `test` 30영상 최종 1회 평가 원칙
- `dev`에서 채택된 최종 2단계 설정(고정 컷오프 $c^*$ 및 참고용 raw)과 고정 기준선 **`v5`**, **`v7b`**(모두 `gpt-4.1-mini_t0`)를 `test` 30영상에 **각 1회씩만** 실행·채점한다.
- `test` 결과가 `dev`보다 낮게 나오더라도 프롬프트·임계값·규칙을 다시 수정하지 않고 있는 그대로 보고한다.
