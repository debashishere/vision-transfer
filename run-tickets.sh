#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Vision Transfer — Sequential Ticket Runner
# Executes each issue ticket in a fresh agent context window.
# ──────────────────────────────────────────────────────────────
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# ── Configuration (override via env vars or flags) ───────────
AGENT_CLI="${AGENT_CLI:-agy}"               # agy | claude | gemini
MODEL="${MODEL:-}"                          # optional model name
EFFORT="${EFFORT:-}"                        # optional for agy/claude (e.g. high)
SKIP_PERMISSIONS="${SKIP_PERMISSIONS:-true}" # auto-approve tool calls in headless mode
AUTO_ACCEPT_TDD="${AUTO_ACCEPT_TDD:-false}"   # auto-accept Phase 1 /tdd plan without prompting
DRY_RUN="${DRY_RUN:-false}"
SKIP_IMPLEMENTED="${SKIP_IMPLEMENTED:-false}"
START_FROM=""
ONLY_MATCH=""

CUSTOM_TICKETS=()

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/.scratch/ticket-runner-logs/$TIMESTAMP}"

# ── Colors ───────────────────────────────────────────────────
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }

# ── Ordered Ticket List ──────────────────────────────────────
TICKETS=(
  "$PROJECT_DIR/.scratch/domain-agnostic-visual-search/issues/07-retrieval-evaluation-vertical-slice.md"
  "$PROJECT_DIR/.scratch/domain-agnostic-visual-search/issues/08-adapter-baseline-comparison.md"
  "$PROJECT_DIR/.scratch/domain-agnostic-visual-search/issues/09-ci-quality-gate-and-artifacts.md"
  "$PROJECT_DIR/.scratch/domain-agnostic-visual-search/issues/10-structured-service-observability.md"
  "$PROJECT_DIR/.scratch/domain-agnostic-visual-search/issues/11-representative-benchmark-dataset.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/01-model-registry-default-clip-provider.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/02-per-collection-embedding-binding.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/03-hf-provider-families-modality-guards.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/04-vision-enricher-ingestion-seam.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/05-mirage-vision-enricher-plugin.md"
  "$PROJECT_DIR/.scratch/pluggable-models/issues/06-multi-model-evaluator-and-mcp-parity.md"
)

usage() {
  cat <<EOF
Usage: ./run-tickets.sh [OPTIONS]

Runs each ticket sequentially in a fresh context window using the /tdd skill:
  Phase 1: Generate a /tdd plan (public interfaces, seams under test, vertical slices)
  Verify : Pause for manual verification/acceptance of the TDD plan (unless --auto-accept-tdd)
  Phase 2: Resume the session and implement red -> green slices + tests + status update

Options:
  --cli <name>          Agent CLI to invoke: agy (default), claude, gemini
  --model <name>        Optional model override passed to the CLI
  --effort <level>      Optional reasoning effort (agy/claude)
  --ticket <path>       Run specific ticket path(s) instead of the default list (repeatable)
  --from <substring>    Start from the first ticket path matching <substring>
  --only <substring>    Run only ticket paths matching <substring>
  --skip-implemented    Skip tickets whose Status line is implemented/completed/done
  --auto-accept-tdd     Accept the /tdd plan automatically without interactive confirmation
  --no-skip-permissions Do not pass auto-approve permission flags
  --dry-run             Print each phase command/prompt without running the agent
  -h, --help            Show this help message

Environment variables:
  AGENT_CLI, MODEL, EFFORT, SKIP_PERMISSIONS, AUTO_ACCEPT_TDD, DRY_RUN, SKIP_IMPLEMENTED, LOG_DIR

Examples:
  ./run-tickets.sh
  ./run-tickets.sh --dry-run
  ./run-tickets.sh --from 10-structured-service-observability
  ./run-tickets.sh --cli claude --only pluggable-models --auto-accept-tdd
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --cli)
        AGENT_CLI="${2:?Missing value for --cli}"
        shift 2
        ;;
      --model)
        MODEL="${2:?Missing value for --model}"
        shift 2
        ;;
      --effort)
        EFFORT="${2:?Missing value for --effort}"
        shift 2
        ;;
      --ticket)
        CUSTOM_TICKETS+=("${2:?Missing value for --ticket}")
        shift 2
        ;;
      --from)
        START_FROM="${2:?Missing value for --from}"
        shift 2
        ;;
      --only)
        ONLY_MATCH="${2:?Missing value for --only}"
        shift 2
        ;;
      --skip-implemented)
        SKIP_IMPLEMENTED="true"
        shift
        ;;
      --auto-accept-tdd)
        AUTO_ACCEPT_TDD="true"
        shift
        ;;
      --no-skip-permissions)
        SKIP_PERMISSIONS="false"
        shift
        ;;
      --dry-run)
        DRY_RUN="true"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        error "Unknown argument: $1"
        usage
        exit 1
        ;;
    esac
  done
}

build_tdd_plan_prompt() {
  local ticket_path="$1"
  local rel_ticket="${ticket_path#"$PROJECT_DIR"/}"
  cat <<EOF
/tdd

You are working in repository: $PROJECT_DIR
Ticket: $rel_ticket

Phase 1 — TDD Plan & Seam Confirmation ONLY (do NOT edit or create any files yet):
1. Follow the /tdd skill strictly. Read $rel_ticket thoroughly, along with CONTEXT.md and relevant docs/adr/* files so test names and vocabulary match the project's domain language.
2. Inspect the current codebase to see what parts of this ticket are already implemented, partially implemented, or missing.
3. Produce a clear, concrete TDD Plan for manual verification before any test or production code is written:
   - **Public Interfaces & Seams Under Test**: Exact public boundaries/entry points to test (no private internals or implementation-coupled mocks).
   - **Vertical Slices (Red -> Green Order)**: Ordered list of small vertical slices (one seam, one failing test -> minimal implementation -> next slice) covering all remaining acceptance criteria.
   - **Verification Commands**: Exact commands (e.g., ./venv/bin/python -m pytest ...) that will verify each slice and final acceptance.
4. STOP after presenting the TDD Plan and ask for confirmation of the seams and plan. Do NOT write tests, modify code, or update $rel_ticket in this phase.
EOF
}

build_tdd_revise_prompt() {
  local feedback="$1"
  cat <<EOF
Please revise the /tdd plan based on this manual verification feedback (still do NOT modify any repository files or write tests/code yet):

$feedback

Output the updated TDD Plan (Public Interfaces & Seams Under Test, Vertical Slices, Verification Commands) and pause for confirmation.
EOF
}

build_tdd_implement_prompt() {
  local ticket_path="$1"
  local extra_note="${2:-}"
  local rel_ticket="${ticket_path#"$PROJECT_DIR"/}"
  cat <<EOF
The /tdd plan and seams under test are APPROVED. Proceed with Phase 2 — TDD Implementation.
EOF
  if [[ -n "$extra_note" ]]; then
    cat <<EOF

Additional guidance from manual verification:
$extra_note
EOF
  fi
  cat <<EOF

Instructions:
1. Strictly follow the /tdd skill loop on the agreed seams:
   - Work one vertical slice at a time (one seam, one failing test first -> observe red -> minimal implementation -> observe green -> repeat).
   - Do NOT write all tests upfront (no horizontal slicing), and avoid tautological or implementation-coupled tests.
2. Run the relevant verification commands (e.g., ./venv/bin/python -m pytest for code tickets, or the ticket's acceptance checks) and ensure all tests for $rel_ticket pass.
3. Update the checkboxes and **Status:** in $rel_ticket (e.g., done (TDD)) to accurately reflect completion once tests pass.
4. Provide a concise final summary of the verified seams, vertical slices tested, files changed, and exact test results observed.
EOF
}

CLI_CMD=()

build_cli_cmd() {
  local prompt="$1"
  local output_mode="$2"   # json | stream
  local do_resume="${3:-false}"
  local session_id="${4:-}"

  CLI_CMD=()
  case "$AGENT_CLI" in
    agy|claude)
      CLI_CMD=("$AGENT_CLI" -p "$prompt")
      [[ "$output_mode" == "json" ]] && CLI_CMD+=(--output-format json)
      if [[ "$do_resume" == "true" ]]; then
        if [[ -n "$session_id" ]]; then
          CLI_CMD+=(--resume "$session_id")
        else
          CLI_CMD+=(--continue)
        fi
      fi
      [[ "$SKIP_PERMISSIONS" == "true" ]] && CLI_CMD+=(--dangerously-skip-permissions)
      [[ -n "$MODEL" ]] && CLI_CMD+=(--model "$MODEL")
      [[ -n "$EFFORT" ]] && CLI_CMD+=(--effort "$EFFORT")
      ;;
    gemini)
      CLI_CMD=(gemini -p "$prompt")
      [[ "$output_mode" == "json" ]] && CLI_CMD+=(-o json)
      [[ "$do_resume" == "true" ]] && CLI_CMD+=(--resume latest)
      [[ "$SKIP_PERMISSIONS" == "true" ]] && CLI_CMD+=(--yolo)
      [[ -n "$MODEL" ]] && CLI_CMD+=(--model "$MODEL")
      ;;
    *)
      error "Unsupported AGENT_CLI '$AGENT_CLI'. Expected: agy, claude, or gemini."
      return 1
      ;;
  esac
}

parse_agent_json_output() {
  local json_file="$1"
  local plan_file="$2"
  local sid_file="$3"
  python3 - "$json_file" "$plan_file" "$sid_file" <<'PY'
import json
import sys
from pathlib import Path

json_path, plan_path, sid_path = map(Path, sys.argv[1:4])
raw = json_path.read_text(encoding="utf-8", errors="replace").strip()
session_id = ""
text = raw

if raw:
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            for item in reversed(data):
                if isinstance(item, dict):
                    session_id = item.get("conversation_id") or item.get("session_id") or session_id
                    if "result" in item or "response" in item:
                        text = item.get("response") or item.get("result") or text
                        break
        elif isinstance(data, dict):
            session_id = data.get("conversation_id") or data.get("session_id") or ""
            text = data.get("response") or data.get("result") or data.get("text") or raw
    except json.JSONDecodeError:
        # Fall back to raw text if CLI emitted plain text instead of JSON
        pass

plan_path.write_text((text or "").rstrip() + "\n", encoding="utf-8")
sid_path.write_text(str(session_id or "").strip(), encoding="utf-8")
PY
}

run_agent_json_turn() {
  local prompt="$1"
  local json_file="$2"
  local plan_file="$3"
  local sid_file="$4"
  local stderr_log="$5"
  local do_resume="${6:-false}"
  local resume_sid="${7:-}"

  build_cli_cmd "$prompt" "json" "$do_resume" "$resume_sid" || return 1

  local rc=0
  "${CLI_CMD[@]}" >"$json_file" 2>"$stderr_log" || rc=$?

  parse_agent_json_output "$json_file" "$plan_file" "$sid_file"
  if [[ $rc -ne 0 ]]; then
    if [[ -s "$stderr_log" ]]; then
      cat "$stderr_log" >&2
    fi
    return "$rc"
  fi
  return 0
}

run_agent_resume_turn() {
  local prompt="$1"
  local session_id="$2"
  local log_file="$3"

  build_cli_cmd "$prompt" "stream" "true" "$session_id" || return 1

  "${CLI_CMD[@]}" 2>&1 | tee "$log_file"
  return "${PIPESTATUS[0]}"
}

verify_tdd_plan_interactively() {
  local rel_ticket="$1"
  local plan_file="$2"

  TDD_ACTION=""
  TDD_FEEDBACK=""
  TDD_EXTRA_NOTE=""

  echo ""
  echo "==================== /tdd PLAN: $rel_ticket ===================="
  cat "$plan_file"
  echo "================================================================="
  info "Saved TDD plan to: $plan_file"

  if [[ "$AUTO_ACCEPT_TDD" == "true" ]]; then
    info "Auto-accepting /tdd plan (--auto-accept-tdd)."
    TDD_ACTION="accept"
    return 0
  fi

  local input_fd="/dev/stdin"
  if [[ -r /dev/tty ]]; then
    input_fd="/dev/tty"
  elif [[ ! -t 0 ]]; then
    error "Interactive TDD plan verification requires a TTY. Re-run in a terminal or pass --auto-accept-tdd."
    return 1
  fi

  while true; do
    echo ""
    echo "Manual TDD Plan Verification ($rel_ticket):"
    echo "  [a] Accept plan and proceed with /tdd implementation (Enter)"
    echo "  [e] Accept with extra implementation notes"
    echo "  [f] Request changes / give feedback to revise the TDD plan"
    echo "  [s] Skip this ticket"
    echo "  [q] Quit runner"
    printf "Choice [a/e/f/s/q] (default: a): "
    local choice=""
    IFS= read -r choice <"$input_fd" || choice="q"

    case "$choice" in
      ""|a|A|y|Y|yes|YES)
        TDD_ACTION="accept"
        return 0
        ;;
      e|E)
        printf "Extra guidance for implementation: "
        IFS= read -r TDD_EXTRA_NOTE <"$input_fd" || TDD_EXTRA_NOTE=""
        TDD_ACTION="accept"
        return 0
        ;;
      f|F)
        printf "Feedback to revise the /tdd plan: "
        IFS= read -r TDD_FEEDBACK <"$input_fd" || TDD_FEEDBACK=""
        if [[ -z "$TDD_FEEDBACK" ]]; then
          warn "Feedback was empty; please choose again."
          continue
        fi
        TDD_ACTION="revise"
        return 0
        ;;
      s|S)
        TDD_ACTION="skip"
        return 0
        ;;
      q|Q)
        TDD_ACTION="quit"
        return 0
        ;;
      *)
        warn "Invalid choice '$choice'. Please enter a, e, f, s, or q."
        ;;
    esac
  done
}

main() {
  parse_args "$@"

  if [[ ${#CUSTOM_TICKETS[@]} -gt 0 ]]; then
    TICKETS=()
    for raw_ticket in "${CUSTOM_TICKETS[@]}"; do
      if [[ "$raw_ticket" = /* ]]; then
        TICKETS+=("$raw_ticket")
      else
        TICKETS+=("$PROJECT_DIR/$raw_ticket")
      fi
    done
  fi

  if [[ "$DRY_RUN" != "true" ]] && ! command -v "$AGENT_CLI" >/dev/null 2>&1; then
    error "CLI '$AGENT_CLI' not found in PATH."
    exit 1
  fi

  if ! command -v python3 >/dev/null 2>&1; then
    error "python3 is required to parse CLI JSON output."
    exit 1
  fi

  # Verify all ticket files exist before starting
  for ticket in "${TICKETS[@]}"; do
    if [[ ! -f "$ticket" ]]; then
      error "Ticket file not found: $ticket"
      exit 1
    fi
  done

  if [[ "$DRY_RUN" != "true" ]]; then
    mkdir -p "$LOG_DIR"
    info "Logs will be saved to: $LOG_DIR"
  fi

  local started="false"
  [[ -z "$START_FROM" ]] && started="true"

  local total="${#TICKETS[@]}"
  local idx=0

  for ticket in "${TICKETS[@]}"; do
    idx=$((idx + 1))
    local rel_ticket="${ticket#"$PROJECT_DIR"/}"
    local slug
    slug="$(basename "$ticket" .md)"
    local group_name
    group_name="$(basename "$(dirname "$(dirname "$ticket")")")"

    if [[ "$started" != "true" ]]; then
      if [[ "$ticket" == *"$START_FROM"* ]]; then
        started="true"
      else
        warn "[$idx/$total] Skipping (--from filter): $rel_ticket"
        continue
      fi
    fi

    if [[ -n "$ONLY_MATCH" && "$ticket" != *"$ONLY_MATCH"* ]]; then
      warn "[$idx/$total] Skipping (--only filter): $rel_ticket"
      continue
    fi

    if [[ "$SKIP_IMPLEMENTED" == "true" ]] && grep -qiE '^\*\*Status:\*\*.*(implemented|completed|done)' "$ticket"; then
      warn "[$idx/$total] Skipping (already completed): $rel_ticket"
      continue
    fi

    local prefix
    prefix="$(printf '%02d' "$idx")-${group_name}-${slug}"
    local plan_prompt
    plan_prompt="$(build_tdd_plan_prompt "$ticket")"

    if [[ "$DRY_RUN" == "true" ]]; then
      info "[$idx/$total] [DRY RUN] Ticket: $rel_ticket"
      echo "Phase 1 ($AGENT_CLI --output-format json): generate /tdd plan"
      echo "--- Phase 1 Prompt ---"
      echo "$plan_prompt"
      echo "----------------------"
      if [[ "$AUTO_ACCEPT_TDD" == "true" ]]; then
        echo "Verification: auto-accept (--auto-accept-tdd)"
      else
        echo "Verification: interactive manual approval [a/e/f/s/q]"
      fi
      echo "Phase 2 ($AGENT_CLI --resume <session_id>): implement /tdd slices"
      echo "--- Phase 2 Prompt ---"
      build_tdd_implement_prompt "$ticket"
      echo "----------------------"
      continue
    fi

    local json_file="$LOG_DIR/${prefix}-plan.json"
    local plan_file="$LOG_DIR/${prefix}-tdd-plan.md"
    local sid_file="$LOG_DIR/${prefix}-session.id"
    local plan_stderr="$LOG_DIR/${prefix}-plan.stderr.log"
    local impl_log="$LOG_DIR/${prefix}-impl.log"

    info "[$idx/$total] Phase 1 (/tdd plan) in fresh $AGENT_CLI context: $rel_ticket"
    if ! run_agent_json_turn "$plan_prompt" "$json_file" "$plan_file" "$sid_file" "$plan_stderr"; then
      error "[$idx/$total] Failed during Phase 1 (/tdd plan) on ticket: $rel_ticket"
      error "Resume from this ticket with: ./run-tickets.sh --from $slug"
      exit 1
    fi

    local session_id
    session_id="$(cat "$sid_file")"

    local approved="false"
    local skip_ticket="false"
    local round=1
    while [[ "$approved" != "true" ]]; do
      if ! verify_tdd_plan_interactively "$rel_ticket" "$plan_file"; then
        error "[$idx/$total] Manual TDD plan verification aborted on: $rel_ticket"
        exit 1
      fi

      case "$TDD_ACTION" in
        accept)
          approved="true"
          ;;
        revise)
          round=$((round + 1))
          info "[$idx/$total] Revising /tdd plan (round $round)..."
          local revise_prompt
          revise_prompt="$(build_tdd_revise_prompt "$TDD_FEEDBACK")"
          if ! run_agent_json_turn "$revise_prompt" "$json_file" "$plan_file" "$sid_file" "$plan_stderr" "true" "$session_id"; then
            error "[$idx/$total] Failed revising /tdd plan on: $rel_ticket"
            exit 1
          fi
          local updated_sid
          updated_sid="$(cat "$sid_file")"
          [[ -n "$updated_sid" ]] && session_id="$updated_sid"
          ;;
        skip)
          skip_ticket="true"
          break
          ;;
        quit)
          warn "Stopped by user before Phase 2 on: $rel_ticket"
          exit 0
          ;;
      esac
    done

    if [[ "$skip_ticket" == "true" ]]; then
      warn "[$idx/$total] Skipped by user after TDD plan review: $rel_ticket"
      continue
    fi

    info "[$idx/$total] Phase 2 (/tdd implementation) resuming session${session_id:+ ($session_id)}: $rel_ticket"
    local impl_prompt
    impl_prompt="$(build_tdd_implement_prompt "$ticket" "$TDD_EXTRA_NOTE")"
    if ! run_agent_resume_turn "$impl_prompt" "$session_id" "$impl_log"; then
      error "[$idx/$total] Failed during Phase 2 (/tdd implementation) on ticket: $rel_ticket"
      error "Resume from this ticket with: ./run-tickets.sh --from $slug"
      exit 1
    fi

    ok "[$idx/$total] Completed (/tdd): $rel_ticket"
  done

  ok "All selected tickets finished."
}

main "$@"
