#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Vision Transfer — Run Script
# Domain-Agnostic Visual Search & Retrieval Service
# ──────────────────────────────────────────────────────────────
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ── Defaults ─────────────────────────────────────────────────
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
RELOAD="${RELOAD:-false}"
WORKERS="${WORKERS:-1}"
LOG_LEVEL="${LOG_LEVEL:-info}"
MODE="${1:-api}"          # api | mcp | test | eval | gate | benchmark

# ── Colors ───────────────────────────────────────────────────
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }

# ── Activate venv if present ─────────────────────────────────
activate_venv() {
    if [[ -z "${VIRTUAL_ENV:-}" ]]; then
        if [[ -f "$PROJECT_DIR/venv/bin/activate" ]]; then
            # shellcheck disable=SC1091
            source "$PROJECT_DIR/venv/bin/activate"
            ok "Activated virtualenv: $VIRTUAL_ENV"
        elif [[ -f "$PROJECT_DIR/.venv/bin/activate" ]]; then
            # shellcheck disable=SC1091
            source "$PROJECT_DIR/.venv/bin/activate"
            ok "Activated virtualenv: $VIRTUAL_ENV"
        else
            warn "No virtualenv found. Using system Python."
        fi
    else
        ok "Virtualenv already active: $VIRTUAL_ENV"
    fi
}

# ── Install dependencies ─────────────────────────────────────
install_deps() {
    if [[ "${INSTALL_DEPS:-false}" == "true" ]]; then
        if [[ -f "$PROJECT_DIR/requirements.txt" ]]; then
            info "Installing dependencies …"
            pip install -q -r "$PROJECT_DIR/requirements.txt"
            ok "Dependencies installed."
        fi
        return
    fi

    if [[ -f "$PROJECT_DIR/requirements.txt" ]] && ! python -c "import fastapi, faiss, torch, transformers, mcp, pytest" >/dev/null 2>&1; then
        info "Missing dependencies detected; installing …"
        pip install -q -r "$PROJECT_DIR/requirements.txt"
        ok "Dependencies installed."
    fi
}

# ── Run modes ────────────────────────────────────────────────
run_api() {
    info "Starting REST API server on ${HOST}:${PORT} (log_level=${LOG_LEVEL})"
    UVICORN_ARGS=(
        "main:app"
        "--host" "$HOST"
        "--port" "$PORT"
        "--log-level" "$LOG_LEVEL"
    )

    if [[ "$RELOAD" == "true" ]]; then
        UVICORN_ARGS+=("--reload")
        info "Hot-reload enabled."
    fi

    if [[ "$WORKERS" -gt 1 ]]; then
        UVICORN_ARGS+=("--workers" "$WORKERS")
        info "Workers: $WORKERS"
    fi

    cd "$PROJECT_DIR"
    exec python -m uvicorn "${UVICORN_ARGS[@]}"
}

run_mcp() {
    info "Starting MCP server (stdio transport) …"
    cd "$PROJECT_DIR"
    exec python mcp_server.py
}

run_tests() {
    info "Running test suite …"
    cd "$PROJECT_DIR"
    exec python -m pytest tests/ -v --tb=short "$@"
}

run_eval() {
    info "Running offline retrieval evaluator …"
    cd "$PROJECT_DIR"
    exec python -m service.evaluator "$@"
}

run_gate() {
    info "Running fast fixture retrieval evaluator and quality gate …"
    cd "$PROJECT_DIR"
    exec python -m service.quality_gate \
        --manifest ci/fixtures/smoke-manifest.json \
        --expected ci/fixtures/fast-evaluation.json \
        --output artifacts/quality-gate.json \
        --evaluation-output artifacts/smoke-evaluation.json \
        "$@"
}

run_benchmark() {
    info "Running representative benchmark evaluator …"
    cd "$PROJECT_DIR"
    exec python -m service.benchmark \
        --benchmark benchmarks/representative-v1/benchmark.json \
        --split test \
        --ci-safe \
        --history-file artifacts/benchmark-history.jsonl \
        --output artifacts/benchmark-run.json \
        "$@"
}

# ── Usage ────────────────────────────────────────────────────
usage() {
    cat <<EOF

${CYAN}Vision Transfer — Run Script${NC}

Usage:
  ./run.sh [MODE]

Modes:
  ${GREEN}api${NC}    Start the FastAPI REST server       (default)
  ${GREEN}mcp${NC}    Start the MCP stdio server
  ${GREEN}test${NC}   Run the test suite with pytest
  ${GREEN}eval${NC}       Run the offline retrieval evaluator
  ${GREEN}gate${NC}       Run the CI fast fixture evaluator and quality gate
  ${GREEN}benchmark${NC}  Run the representative retrieval benchmark and track history

Environment variables:
  HOST        Bind address         (default: 0.0.0.0)
  PORT        Bind port            (default: 8000)
  RELOAD      Enable hot-reload    (default: false)
  WORKERS     Uvicorn workers      (default: 1)
  LOG_LEVEL   Log verbosity        (default: info)

Examples:
  ./run.sh                          # Start API server
  ./run.sh api                      # Same as above
  RELOAD=true PORT=3000 ./run.sh    # Dev mode on port 3000
  ./run.sh mcp                      # Start MCP server
  ./run.sh test                     # Run tests

EOF
}

# ── Main ─────────────────────────────────────────────────────
main() {
    case "$MODE" in
        api)
            activate_venv
            install_deps
            run_api
            ;;
        mcp)
            activate_venv
            install_deps
            run_mcp
            ;;
        test)
            activate_venv
            install_deps
            shift 2>/dev/null || true
            run_tests "$@"
            ;;
        eval)
            activate_venv
            install_deps
            shift 2>/dev/null || true
            run_eval "$@"
            ;;
        gate)
            activate_venv
            install_deps
            shift 2>/dev/null || true
            run_gate "$@"
            ;;
        benchmark)
            activate_venv
            install_deps
            shift 2>/dev/null || true
            run_benchmark "$@"
            ;;
        -h|--help|help)
            usage
            exit 0
            ;;
        *)
            error "Unknown mode: $MODE"
            usage
            exit 1
            ;;
    esac
}

main "$@"
