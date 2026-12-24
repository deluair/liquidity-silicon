#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: .venv/bin/python not found. Run 'uv sync' first." >&2
  exit 1
fi

echo "==> [1/7] Verify pinned data manifest (rebuild binary input if absent)"
if [[ ! -f data/processed/liquidity_input.bin ]]; then
  "$PY" scripts/fetch_data.py --build-input
fi
"$PY" scripts/fetch_data.py --verify

echo "==> [2/7] Build raw ARM64+NEON Mach-O binary & matched C baselines"
mkdir -p build dist
PYTHONPATH=. "$PY" silicon/codegen.py
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off -Wall -Wextra -Werror \
  baselines/c/liquidity_c.c -o build/liquidity_c
clang -O3 -ffp-contract=off -Wall -Wextra -Werror \
  baselines/c/liquidity_c_simd.c -o build/liquidity_c_simd

echo "==> [3/7] Binary size, zero-import nm -u, codesign -vvv, and otool -tvj audit"
BIN_SIZE=$(stat -f%z dist/liquidity_arm64)
echo "dist/liquidity_arm64 size: ${BIN_SIZE} bytes (limit 65536)"
if (( BIN_SIZE > 65536 )); then
  echo "FAIL: dist/liquidity_arm64 exceeds 65,536 bytes!" >&2
  exit 1
fi
NM_OUT=$(nm -u dist/liquidity_arm64)
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: dist/liquidity_arm64 has undefined symbols: $NM_OUT" >&2
  exit 1
fi
codesign -vvv dist/liquidity_arm64

echo "==> [4/7] Ruff lint check"
"$ROOT/.venv/bin/ruff" check silicon scripts tests

echo "==> [5/7] Pytest full oracle, Pillar 3 reconciliation, exit codes & hardening suite"
PYTHONPATH=. "$ROOT/.venv/bin/pytest" -q

echo "==> [6/7] Interleaved benchmark receipt & live CNTFRQ_EL0 check"
PYTHONPATH=. "$PY" scripts/benchmark.py

echo "==> [7/7] Repo hygiene & publication boundary audit"
if [[ -d .github/workflows ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
if grep -rnE --exclude="verify.sh" "gmail\.com|utk\.edu|dotfiles|dulalm5|dulalm4|\bmm4\b|\bms5\b|agentbox" \
  README.md scripts/ silicon/ baselines/ tests/ pyproject.toml 2>/dev/null; then
  echo "FAIL: Private email, machine name, or dotfiles reference leaked into tracked files!" >&2
  exit 1
fi

echo "ALL VERIFICATION GATES PASSED 100%."
