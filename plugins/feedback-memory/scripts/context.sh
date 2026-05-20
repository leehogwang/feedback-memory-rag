#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <prompt words...> [--namespace namespace] [--top-k 5] [--min-score 4] [--framework label]" >&2
  exit 2
fi

# 모든 인자를 그대로 넘겨 CLI의 따옴표 없는 prompt 결합과 namespace 자동 선택을 그대로 사용합니다.
exec feedback-memory:context "$@"
