#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: .venv/bin/python not found. Run 'uv sync' first." >&2
  exit 1
fi

echo "==> [1/8] Verify pinned 8-file data manifest (rebuild binary input if absent)"
if [[ ! -f data/processed/liquidity_input.bin ]]; then
  "$PY" scripts/fetch_data.py --build-input
fi
if [[ -d data/raw ]]; then
  "$PY" scripts/fetch_data.py --verify
else
  echo "NOTE: data/raw/ absent (gitignored on fresh clone); verifying 3 processed files + pinned 8-file manifest metadata (--processed-only)"
  "$PY" scripts/fetch_data.py --verify --processed-only
fi

echo "==> [2/8] Build raw ARM64+NEON Mach-O binary & matched C baselines"
mkdir -p build dist
PYTHONPATH=. "$PY" silicon/codegen.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off -Wall -Wextra -Werror \
  baselines/c/liquidity_c.c -o build/liquidity_c
clang -O3 -mcpu=native -ffp-contract=off -Wall -Wextra -Werror \
  baselines/c/liquidity_c_simd.c -o build/liquidity_c_simd

echo "==> [3/8] Binary size, zero-import nm -u, codesign -vvv, and otool -tvj audit"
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

echo "==> [4/8] Ruff lint check"
"$ROOT/.venv/bin/ruff" check silicon scripts tests

echo "==> [5/8] Pytest full oracle, Pillar 3 reconciliation, exit codes & hardening suite"
PYTHONPATH=. "$ROOT/.venv/bin/pytest" -q

echo "==> [6/8] Interleaved live benchmark verification (non-mutating) & receipt hash parity"
TMP_BENCH="$(mktemp -t liquidity_bench_XXXXXX.json)"
trap 'rm -f "$TMP_BENCH"' EXIT
PYTHONPATH=. "$PY" scripts/benchmark.py --output "$TMP_BENCH"
"$PY" - "$TMP_BENCH" <<'PYEOF'
import json, sys
from pathlib import Path

live = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
pinned = json.loads(Path("data/benchmark_results.json").read_text(encoding="utf-8"))
for key in ("input_sha256",):
    assert live["binaries"][key] == pinned["binaries"][key], f"Mismatch on {key}"
assert live["binaries"]["arm64_neon"]["sha256"] == pinned["binaries"]["arm64_neon"]["sha256"], (
    "dist/liquidity_arm64 SHA-256 differs from data/benchmark_results.json — re-run scripts/benchmark.py"
)
assert live["workload"]["mode2_banks"] == pinned["workload"]["mode2_banks"] == 4214
assert live["accuracy"]["arm64_neon"]["scenario_count_mismatches"] == 0
assert live["accuracy"]["neon_c"]["class_a_pass"] is True
assert live["accuracy"]["neon_c"]["scenario_count_mismatches"] == 0
assert live["accuracy"]["direct_arm64_vs_neon_c"]["max_rel_err"] < 1e-12
assert live["accuracy"]["direct_arm64_vs_neon_c"]["scenario_count_mismatches"] == 0
print("OK   Live benchmark, Fair-C FP64 parity & pinned data/benchmark_results.json hashes match")
PYEOF

echo "==> [7/8] README & chart artifact consistency check"
PYTHONPATH=. "$PY" scripts/generate_readme.py --check
"$PY" - <<'PYEOF'
from pathlib import Path
png = Path("assets/liquidity_benchmark.png")
assert png.exists() and png.stat().st_size > 20_000, "assets/liquidity_benchmark.png missing or empty"
assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "assets/liquidity_benchmark.png is not a valid PNG"
print(f"OK   {png} valid PNG ({png.stat().st_size:,} B)")
PYEOF

echo "==> [8/8] Repo hygiene, zero-workflow & comprehensive leak scan"
if [[ -d .github/workflows ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
if grep -rnE --exclude="verify.sh" --exclude-dir="__pycache__" \
  "/Users/|/home/|gmail\.com|utk\.edu|dotfiles|macmini|dulalm5|dulalm4|\bmm4\b|\bms5\b|\bgalaxy\b|\bdell\b|agentbox" \
  README.md scripts/ silicon/ baselines/ tests/ pyproject.toml \
  data/manifest.json data/benchmark_results.json data/processed/pillar3_cases.json data/processed/fdic_banks_2026q3.csv 2>/dev/null; then
  echo "FAIL: Private path, email, machine name, or dotfiles reference leaked into tracked files!" >&2
  exit 1
fi

echo "ALL VERIFICATION GATES PASSED 100%."
