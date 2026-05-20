#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 --prompt <prompt words...> (--result-text <result words...> | --result-file path) --score <1-5> [--namespace namespace]" >&2
  exit 2
fi

# 모든 인자를 그대로 넘겨 CLI가 prompt 결합, LLM summary 생성, 점수 검증, namespace 자동 선택을 처리합니다.
exec feedback-memory:remember "$@"
