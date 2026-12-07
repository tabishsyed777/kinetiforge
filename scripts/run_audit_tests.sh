#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:?Usage: run_audit_tests.sh <phase_dir_name> [pytest_args...]}"
shift || true

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

AUDIT_DIR="$ROOT_DIR/audit/$PHASE"
mkdir -p "$AUDIT_DIR"

PYTHON=".venv/bin/python"
PYTEST=".venv/bin/pytest"
RUFF=".venv/bin/ruff"
MYPY=".venv/bin/mypy"

# 1. Capture pre-run SHA256 snapshot of tests/ BEFORE executing any tests
find tests -type f -name "*.py" | sort | xargs shasum -a 256 > "$AUDIT_DIR/tests_sha256.txt"

# 2. Capture git hash and pip freeze
git rev-parse HEAD > "$AUDIT_DIR/git_hash.txt"
uv pip freeze --python "$PYTHON" > "$AUDIT_DIR/pip_freeze.txt"

# 3. Record exact commands
{
  echo "timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "ruff check src tests"
  echo "mypy src"
  echo "pytest -p no:randomly $* --junitxml=$AUDIT_DIR/pytest_junit.xml --cov=kinetiforge --cov-report=xml:$AUDIT_DIR/coverage.xml"
} > "$AUDIT_DIR/commands.log"

# 4. Run lint and type checks
"$RUFF" check src tests | tee "$AUDIT_DIR/ruff.log"
"$MYPY" src | tee "$AUDIT_DIR/mypy.log"

# 5. Run pytest with JUnit XML and coverage XML
"$PYTEST" "$@" \
  --junitxml="$AUDIT_DIR/pytest_junit.xml" \
  --cov=kinetiforge \
  --cov-report="xml:$AUDIT_DIR/coverage.xml" \
  --cov-report=term-missing \
  | tee "$AUDIT_DIR/raw_test.log"

# 6. Verify tests/ SHA256 was not modified during run
find tests -type f -name "*.py" | sort | xargs shasum -a 256 > "$AUDIT_DIR/tests_sha256_after.txt"
diff -u "$AUDIT_DIR/tests_sha256.txt" "$AUDIT_DIR/tests_sha256_after.txt"
