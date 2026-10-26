# 01: Mock Greeting Artifact

**What to build:** Mock smoke-test ticket #1 for `run-tickets.sh`. Create a JSON artifact in `.scratch/mock-tickets/output-01.json` without modifying any repository source code or running pytest.

**Status:** done

- [x] Write `.scratch/mock-tickets/output-01.json` with exact JSON `{"status": "ok", "ticket": "01-mock-greeting"}`
- [x] Verify the JSON is valid using `python3 -m json.tool .scratch/mock-tickets/output-01.json`
- [x] Do not modify any files outside `.scratch/mock-tickets/`

**Acceptance criteria:**
- [x] `.scratch/mock-tickets/output-01.json` exists and parses cleanly as JSON
