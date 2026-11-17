#!/usr/bin/env bash
# OpenAI API 키를 프로젝트 .env에 저장하고 연결을 확인한다.
# 키는 화면에 표시되지 않고, .env는 git에 올라가지 않는다.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1) openai 패키지 설치
python3 -m pip install --quiet --upgrade openai

# 2) 키 입력 (입력 내용이 화면에 안 보임)
read -rsp "OpenAI API key (sk-...): " KEY; echo
if [[ -z "$KEY" ]]; then echo "키가 비어 있어요. 중단합니다."; exit 1; fi

# 3) .env에 저장 (기존 OPENAI_API_KEY 줄은 교체), 본인만 읽을 수 있게
touch .env
grep -v '^OPENAI_API_KEY=' .env > .env.tmp || true
printf 'OPENAI_API_KEY=%s\n' "$KEY" >> .env.tmp
mv .env.tmp .env
chmod 600 .env
unset KEY

# 4) .gitignore에 .env 추가
touch .gitignore
grep -qxF '.env' .gitignore || echo '.env' >> .gitignore

# 5) 연결 확인 (키 값은 출력하지 않음)
python3 - <<'PY'
import os
for line in open(".env"):
    if line.startswith("OPENAI_API_KEY="):
        os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()
from openai import OpenAI
ids = sorted(m.id for m in OpenAI().models.list())
print(f"연결 성공. 사용 가능한 모델 {len(ids)}개")
for m in ids:
    if m.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "o3", "o4")):
        print("  ", m)
PY
