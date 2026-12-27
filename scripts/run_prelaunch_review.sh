#!/usr/bin/env bash
set -euo pipefail

# Sanitize bytecode and inherited temp/cache environment BEFORE any python3 invocation.
export PYTHONDONTWRITEBYTECODE=1
for _early_var in TMPDIR TEMP TMP XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME \
    XDG_RUNTIME_DIR HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TRANSFORMERS_CACHE TRITON_CACHE_DIR \
    TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT VLLM_RPC_BASE_PATH CUDA_CACHE_PATH \
    PYTORCH_KERNEL_CACHE_PATH PYTHONPYCACHEPREFIX TORCH_HOME MPLCONFIGDIR; do
  _early_val="${!_early_var:-}"
  if [[ "${_early_val}" == "/dev/shm" || "${_early_val}" == /dev/shm/* || "${_early_val}" == "/run/shm" || "${_early_val}" == /run/shm/* ]]; then
    echo "[prelaunch-review] ERROR: ${_early_var} points inside shared memory (${_early_val})" >&2
    exit 1
  fi
done
_EARLY_TMP="/tmp"
if [[ -d /var/tmp ]]; then
  _EARLY_TMP="/var/tmp"
fi
export TMPDIR="${TMPDIR:-${_EARLY_TMP}}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${_EARLY_TMP}/flashcua_review_pycache}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"
VPS_HOST="${FLASHCUA_VPS_HOST:-ambition-vps}"
VPS_REPO="${FLASHCUA_VPS_REPO:-/home/linuxuser/flashcua_rua}"
KLINK_URL="${ANTIGRAVITY_KLINK_URL:-http://127.0.0.1:18764/v1/chat/completions}"
CODEX_BIN="${CODEX_BIN:-/home/linuxuser/.local/bin/codex}"
PYTEST_BIN="${PYTEST_BIN:-/home/linuxuser/.local/bin/pytest}"
RECORD_ONLY=0
FORWARD_ARGS=()

for _arg in "$@"; do
  case "${_arg}" in
    --record-only)
      RECORD_ONLY=1
      FORWARD_ARGS+=("${_arg}")
      ;;
    --help|-h)
      echo "Usage: bash scripts/run_prelaunch_review.sh [--record-only]"
      exit 0
      ;;
    *)
      echo "[prelaunch-review] ERROR: unknown argument: ${_arg}" >&2
      exit 2
      ;;
  esac
done

# R4 explicitly mandates this external Astra/Gemini pre-launch review gate.
# Invocations run strictly read-only (-B + kernel RO-/dev/shm isolation) against a
# read-only filesystem snapshot and never perform general T3 Code subtask delegation
# or KML SSH operations.

resolve_realpath() {
  local raw="$1"
  local resolved=""
  if command -v realpath >/dev/null 2>&1; then
    resolved="$(realpath "${raw}" 2>/dev/null || true)"
  elif command -v readlink >/dev/null 2>&1; then
    resolved="$(readlink -f "${raw}" 2>/dev/null || true)"
  fi
  if [[ -z "${resolved}" ]]; then
    resolved="$(python3 -B -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' "${raw}" 2>/dev/null || true)"
  fi
  if [[ -z "${resolved}" ]]; then
    echo "[prelaunch-review] ERROR: failed to resolve canonical realpath for ${raw}" >&2
    return 1
  fi
  printf '%s\n' "${resolved}"
}

assert_not_dev_shm() {
  local label="$1"
  local target="$2"
  local real
  if ! real="$(resolve_realpath "${target}")"; then
    echo "[prelaunch-review] ERROR: unable to resolve ${label} (${target})" >&2
    exit 1
  fi
  local shm_real="/dev/shm"
  if resolved_shm="$(resolve_realpath "/dev/shm" 2>/dev/null)"; then
    shm_real="${resolved_shm}"
  fi
  if [[ "${real}" == "/dev/shm" || "${real}" == /dev/shm/* || "${real}" == "/run/shm" || "${real}" == /run/shm/* || "${real}" == "${shm_real}" || "${real}" == "${shm_real}"/* ]]; then
    echo "[prelaunch-review] ERROR: ${label} resolves inside shared memory (${real})" >&2
    exit 1
  fi
}

assert_not_dev_shm "LOCAL_REPO" "${LOCAL_REPO}"
for _env_var in TMPDIR TEMP TMP XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_RUNTIME_DIR \
    HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
    VLLM_CACHE_ROOT VLLM_RPC_BASE_PATH CUDA_CACHE_PATH PYTORCH_KERNEL_CACHE_PATH \
    PYTHONPYCACHEPREFIX TORCH_HOME MPLCONFIGDIR; do
  _env_val="${!_env_var:-}"
  if [[ -n "${_env_val}" ]]; then
    assert_not_dev_shm "${_env_var}" "${_env_val}"
  fi
done

# If invoked on macOS (local workstation), validate remote repo path first, then mirror cleanly to ambition-vps.
if [[ "$(uname -s)" == "Darwin" ]]; then
  assert_not_dev_shm "LOCAL_REVIEW_DOCS" "${LOCAL_REPO}/docs"
  assert_not_dev_shm "LOCAL_REVIEW_DIR" "${LOCAL_REPO}/docs/reviews"
  remote_real="$(ssh -n "${VPS_HOST}" "python3 -B -c 'import os, sys; print(os.path.realpath(os.path.expanduser(sys.argv[1])))' '${VPS_REPO}'" < /dev/null)"
  if [[ -z "${remote_real}" || "${remote_real}" == "/dev/shm" || "${remote_real}" == /dev/shm/* || "${remote_real}" == "/run/shm" || "${remote_real}" == /run/shm/* ]]; then
    echo "[prelaunch-review] ERROR: remote VPS_REPO resolves inside shared memory or invalid (${remote_real})" >&2
    exit 1
  fi
  echo "[prelaunch-review] Syncing ${LOCAL_REPO}/ -> ${VPS_HOST}:${VPS_REPO}/ (--delete)"
  rsync -az --delete \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '*.pyc' \
    --exclude '*.pyo' \
    --exclude 'docs/reviews/' \
    "${LOCAL_REPO}/" "${VPS_HOST}:${VPS_REPO}/"

  _fwd_str=""
  if [[ ${#FORWARD_ARGS[@]} -gt 0 ]]; then
    _fwd_str="$(printf ' %q' "${FORWARD_ARGS[@]}")"
  fi
  ssh -n "${VPS_HOST}" "cd '${VPS_REPO}' && bash scripts/run_prelaunch_review.sh${_fwd_str}" < /dev/null
  mkdir -p "${LOCAL_REPO}/docs/reviews"
  rsync -az "${VPS_HOST}:${VPS_REPO}/docs/reviews/" "${LOCAL_REPO}/docs/reviews/"
  exit 0
fi

assert_not_dev_shm "VPS_REPO" "${VPS_REPO}"
cd "${LOCAL_REPO}"

DEFAULT_TMP="/tmp"
if [[ -d /var/tmp ]]; then
  DEFAULT_TMP="/var/tmp"
fi
SAFE_TMP="$(resolve_realpath "${TMPDIR:-${DEFAULT_TMP}}")"
assert_not_dev_shm "SAFE_TMP" "${SAFE_TMP}"
if [[ ! -d "${SAFE_TMP}" ]]; then
  echo "[prelaunch-review] ERROR: SAFE_TMP does not exist (${SAFE_TMP})" >&2
  exit 1
fi
export TMPDIR="${SAFE_TMP}"

TMP_DIR="$(mktemp -d "${SAFE_TMP}/flashcua_review.XXXXXX")"
cleanup_tmp() {
  if [[ -d "${TMP_DIR}/snapshot" ]]; then
    chmod -R u+w "${TMP_DIR}/snapshot" 2>/dev/null || true
  fi
  rm -rf "${TMP_DIR}"
}
trap cleanup_tmp EXIT

mkdir -p "${TMP_DIR}/cache/xdg_cache" "${TMP_DIR}/cache/xdg_config" "${TMP_DIR}/cache/xdg_data" \
  "${TMP_DIR}/cache/hf" "${TMP_DIR}/cache/triton" "${TMP_DIR}/cache/inductor" \
  "${TMP_DIR}/cache/vllm" "${TMP_DIR}/cache/cuda" "${TMP_DIR}/cache/torch_kernels" \
  "${TMP_DIR}/cache/pycache" "${TMP_DIR}/cache/torch" "${TMP_DIR}/cache/mpl" "${TMP_DIR}/shm_iso"
export TEMP="${TMP_DIR}"
export TMP="${TMP_DIR}"
export XDG_CACHE_HOME="${TMP_DIR}/cache/xdg_cache"
export XDG_CONFIG_HOME="${TMP_DIR}/cache/xdg_config"
export XDG_DATA_HOME="${TMP_DIR}/cache/xdg_data"
export HF_HOME="${TMP_DIR}/cache/hf"
export HF_HUB_CACHE="${TMP_DIR}/cache/hf"
export HF_DATASETS_CACHE="${TMP_DIR}/cache/hf"
export TRITON_CACHE_DIR="${TMP_DIR}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${TMP_DIR}/cache/inductor"
export VLLM_CACHE_ROOT="${TMP_DIR}/cache/vllm"
export VLLM_RPC_BASE_PATH="${TMP_DIR}/cache/vllm"
export CUDA_CACHE_PATH="${TMP_DIR}/cache/cuda"
export PYTORCH_KERNEL_CACHE_PATH="${TMP_DIR}/cache/torch_kernels"
export PYTHONPYCACHEPREFIX="${TMP_DIR}/cache/pycache"
export TORCH_HOME="${TMP_DIR}/cache/torch"
export MPLCONFIGDIR="${TMP_DIR}/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1

SUPERVISOR_SCRIPT="${TMP_DIR}/supervisor_inner.sh"
cat > "${SUPERVISOR_SCRIPT}" <<'INNER_EOF'
#!/usr/bin/env bash
set -euo pipefail

LOCAL_REPO="$1"
TMP_DIR="$2"
RECORD_ONLY="$3"
CODEX_BIN="$4"
PYTEST_BIN="$5"
KLINK_URL="$6"

TIMESTAMP="$(date -u +%Y%m%d_%H%M%S)"
REVIEW_OUT="${LOCAL_REPO}/docs/reviews/prelaunch_review_${TIMESTAMP}.md"
SNAPSHOT_DIR="${TMP_DIR}/snapshot"

# Create immutable read-only workspace snapshot BEFORE any inspection, pytest, or bundle generation.
mkdir -p "${SNAPSHOT_DIR}"
if command -v rsync >/dev/null 2>&1; then
  rsync -a \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '*.pyc' \
    --exclude '*.pyo' \
    --exclude 'docs/reviews/' \
    "${LOCAL_REPO}/" "${SNAPSHOT_DIR}/"
else
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "${LOCAL_REPO}" "${SNAPSHOT_DIR}" <<'PYEOF'
import shutil, sys
from pathlib import Path
src = Path(sys.argv[1])
dst = Path(sys.argv[2])
for p in src.rglob("*"):
    rel = p.relative_to(src)
    parts = rel.parts
    if ".git" in parts or "__pycache__" in parts or ".pytest_cache" in parts:
        continue
    if len(parts) >= 2 and parts[0] == "docs" and parts[1] == "reviews":
        continue
    if p.suffix in (".pyc", ".pyo"):
        continue
    target = dst / rel
    if p.is_dir():
        target.mkdir(parents=True, exist_ok=True)
    elif p.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
PYEOF
fi
chmod -R a-w "${SNAPSHOT_DIR}"
cd "${SNAPSHOT_DIR}"

SNAPSHOT_DIGEST="$(PYTHONDONTWRITEBYTECODE=1 python3 -B - "${SNAPSHOT_DIR}" <<'PYEOF'
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
h = hashlib.sha256()
for p in sorted(root.rglob("*")):
    if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
        continue
    rel = p.relative_to(root).as_posix()
    fh = hashlib.sha256(p.read_bytes()).hexdigest()
    h.update(f"{rel}:{fh}\n".encode("utf-8"))
print(h.hexdigest())
PYEOF
)"

get_snapshot_inventory() {
  PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PYEOF'
from pathlib import Path
for root_name in ("README.md", "pyproject.toml", "docs", "flashcua_rua", "scripts", "tests"):
    rp = Path(root_name)
    if rp.is_file():
        print(f"F  {rp.as_posix()}")
    elif rp.is_dir():
        for p in sorted(rp.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            if "docs/reviews" in p.as_posix():
                continue
            print(f"F  {p.as_posix()}")
PYEOF
}

REVIEW_PROMPT="Perform a strict pre-launch code review of flashcua_rua (snapshot_sha256=${SNAPSHOT_DIGEST}) against these hard constraints (note: scripts/run_prelaunch_review.sh is the R4-mandated external pre-launch review gate, not T3 Code subtask delegation):
1. Pure-harness, ZERO model training (no SFT/RL/LoRA/FSQ/drafter training).
2. ZERO v3_async, Decision2, CAG, K=5 Best-of-K, MC, S1, or JEV paths.
3. ZERO /dev/shm writes anywhere (only in-memory or persistent disk/var/tmp).
4. STRICT NO A800 GPU usage (only RTX 5000 Pro / Yinhe H200).
5. Code conciseness, uniqueness, and correctness across config, action_dsl, context_compressor, stream_pipeline, motion_transport, vision_cache, serving_profile, hexashell_hook, eval_runner, and summarize.
List all P0/P1/P2 defects with exact file paths and concise fixes, and conclude with this exact machine-readable terminal block (no extra text after P2_COUNT):
FINAL_VERDICT: PASS|FAIL
P0_COUNT: <int>
P1_COUNT: <int>
P2_COUNT: <int>"

ASTRA_LOG="${TMP_DIR}/astra.log"
ASTRA_LAST="${TMP_DIR}/astra_last.md"
PYTEST_LOG="${TMP_DIR}/pytest.log"
REVIEW_BUNDLE="${TMP_DIR}/review_bundle.md"
BACKEND_USED="astra"
REVIEW_BODY=""
PYTEST_EXIT_CODE=0

build_review_bundle() {
  local pytest_rc=0
  local changed_status
  changed_status="$(get_snapshot_inventory || true)"

  local pytest_runner=()
  if [[ -x "${PYTEST_BIN}" ]]; then
    pytest_runner=("${PYTEST_BIN}")
  elif command -v pytest >/dev/null 2>&1; then
    pytest_runner=("$(command -v pytest)")
  else
    pytest_runner=(python3 -m pytest)
  fi

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${SNAPSHOT_DIR}" "${pytest_runner[@]}" -v "${SNAPSHOT_DIR}/tests/" --tb=short > "${PYTEST_LOG}" 2>&1 || pytest_rc=$?
  PYTEST_EXIT_CODE="${pytest_rc}"

  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${SNAPSHOT_DIR}" python3 -B - \
    "${REVIEW_BUNDLE}" "${REVIEW_PROMPT}" "${changed_status}" "${pytest_rc}" "${PYTEST_LOG}" "${SNAPSHOT_DIGEST}" <<'PYEOF'
import ast
import sys
from pathlib import Path

bundle_path, prompt, changed_status, pytest_rc, pytest_log, snap_digest = sys.argv[1:7]
pytest_out = Path(pytest_log).read_text(encoding="utf-8", errors="replace") if Path(pytest_log).is_file() else ""

sections = [
    prompt,
    "",
    f"## Immutable Snapshot Digest\n`{snap_digest}`",
    "",
    "## Snapshot Files Inventory",
    "```text",
    changed_status or "(empty)",
    "```",
    "",
    f"## Pytest Output (exit={pytest_rc})",
    "```text",
    pytest_out.rstrip(),
    "```",
    "",
    "## Complete Production Source (`flashcua_rua/`, `scripts/`, `pyproject.toml`)",
]

source_files = []
if Path("pyproject.toml").is_file():
    source_files.append(Path("pyproject.toml"))
source_files.extend(sorted(Path("flashcua_rua").rglob("*.py")))
source_files.extend(sorted(Path("scripts").glob("*")))
for p in source_files:
    if not p.is_file() or "__pycache__" in p.parts:
        continue
    if p.suffix == ".py":
        lang = "python"
    elif p.suffix == ".toml":
        lang = "toml"
    else:
        lang = "bash"
    sections.append(f"### `{p.as_posix()}`")
    sections.append(f"```{lang}")
    sections.append(p.read_text(encoding="utf-8", errors="replace").rstrip("\n"))
    sections.append("```")
    sections.append("")

sections.extend([
    "## Test Suite Inventory (Untruncated File & Test List; full pytest output above)",
    "",
])
test_files = [p for p in sorted(Path("tests").glob("*.py")) if p.is_file() and "__pycache__" not in p.parts]
for p in test_files:
    txt = p.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(txt)
        test_names = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        ]
    except SyntaxError:
        test_names = [
            ln.split("(")[0].split()[-1]
            for ln in txt.splitlines()
            if ln.startswith(("def test_", "async def test_"))
        ]
    sections.append(f"- `{p.as_posix()}` ({len(txt)} chars, {len(test_names)} tests): " + ", ".join(test_names))

final_bundle = "\n".join(sections) + "\n"
if len(final_bundle) >= 980_000:
    raise RuntimeError(f"Review bundle exceeds 980KB Astra input limit ({len(final_bundle)} chars)")
Path(bundle_path).write_text(final_bundle, encoding="utf-8")
PYEOF
}

build_review_bundle

is_quota_or_auth_error() {
  local log_file="$1"
  tail -n 40 "${log_file}" | grep -qiE "quota|rate[_ -]?limit|429|401|403|insufficient|credit|exhausted|unauthorized|authentication|billing|usage limit"
}

is_blocked_or_empty_review() {
  local text="$1"
  local trimmed
  trimmed="$(printf '%s' "${text}" | tr -d '[:space:]')"
  if [[ ${#trimmed} -lt 80 ]]; then
    return 0
  fi
  if printf '%s' "${text}" | grep -qiE "Review blocked|bwrap:|Operation not permitted|could not inspect|sandbox failed|sandbox initialization|unable to inspect|cannot inspect|Rejected\(\"approval"; then
    return 0
  fi
  return 1
}

run_astra_review() {
  if [[ "${FORCE_GEMINI_FALLBACK:-0}" == "1" ]]; then
    echo "forced gemini fallback" > "${ASTRA_LOG}"
    return 1
  fi
  if [[ ! -x "${CODEX_BIN}" ]] && ! command -v codex >/dev/null 2>&1; then
    echo "codex binary not found" > "${ASTRA_LOG}"
    return 1
  fi
  local bin="${CODEX_BIN}"
  [[ -x "${bin}" ]] || bin="$(command -v codex)"

  local timeout_s="${ASTRA_TIMEOUT_S:-300}"
  local cand=""
  rm -f "${ASTRA_LAST}"
  if PYTHONDONTWRITEBYTECODE=1 timeout "${timeout_s}" \
      "${bin}" exec \
      --skip-git-repo-check \
      -m gpt-6.3-astra \
      --sandbox read-only \
      -c approval_policy="never" \
      --disable shell_tool \
      --disable unified_exec \
      -o "${ASTRA_LAST}" - < "${REVIEW_BUNDLE}" > "${ASTRA_LOG}" 2>&1; then
    cand="$(cat "${ASTRA_LAST}" 2>/dev/null || cat "${ASTRA_LOG}" 2>/dev/null || true)"
    if ! is_blocked_or_empty_review "${cand}"; then
      REVIEW_BODY="${cand}"
      return 0
    fi
  fi
  return 1
}

run_gemini_fallback_review() {
  local gem_log="${TMP_DIR}/gemini.log"

  local klink_key="${ANTIGRAVITY_KLINK_API_KEY:-${OPENAI_API_KEY:-}}"
  if [[ -z "${klink_key}" && -f "${HOME}/.config/hexashell/api-key" ]]; then
    klink_key="$(tr -d '[:space:]' < "${HOME}/.config/hexashell/api-key")"
  fi
  if [[ -n "${klink_key}" ]] && curl -fsS --max-time 3 "${KLINK_URL%/chat/completions}/models" \
      -H "Authorization: Bearer ${klink_key}" >/dev/null 2>&1; then
    if FLASHCUA_REVIEW_KLINK_KEY="${klink_key}" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${SNAPSHOT_DIR}" \
        python3 -B - "${KLINK_URL}" "${REVIEW_BUNDLE}" > "${gem_log}" 2>&1 <<'PYEOF'
import json, os, sys, urllib.request
from pathlib import Path

url, bundle_path = sys.argv[1:3]
key = os.environ.pop("FLASHCUA_REVIEW_KLINK_KEY", "").strip()
if not key:
    raise RuntimeError("Missing FLASHCUA_REVIEW_KLINK_KEY")
full_prompt = Path(bundle_path).read_text(encoding="utf-8", errors="replace")
payload = json.dumps({
    "model": "gemini-2.5-pro",
    "messages": [{"role": "user", "content": full_prompt}],
    "temperature": 0.2,
}).encode("utf-8")
req = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
)
with urllib.request.urlopen(req, timeout=180) as resp:
    data = json.loads(resp.read().decode("utf-8"))
print(data["choices"][0]["message"]["content"])
PYEOF
    then
      local cand
      cand="$(cat "${gem_log}")"
      if ! is_blocked_or_empty_review "${cand}"; then
        BACKEND_USED="gemini_antigravity_klink"
        REVIEW_BODY="${cand}"
        return 0
      fi
    fi
  else
    echo "local antigravity-klink unavailable (${KLINK_URL})" >> "${gem_log}"
  fi

  echo "[prelaunch-review] ERROR: Both Astra and local antigravity-klink Gemini fallback failed or returned blocked output." >&2
  cat "${ASTRA_LOG}" >&2 || true
  cat "${gem_log}" >&2 || true
  return 1
}

if ! run_astra_review; then
  if is_quota_or_auth_error "${ASTRA_LOG}"; then
    echo "[prelaunch-review] Astra quota/rate-limit/auth detected; falling back to Gemini review..."
  else
    echo "[prelaunch-review] Astra review blocked or failed; falling back to Gemini review..."
  fi
  run_gemini_fallback_review
fi

if is_blocked_or_empty_review "${REVIEW_BODY}"; then
  echo "[prelaunch-review] ERROR: Final review body failed validation (blocked or empty)." >&2
  exit 1
fi

mkdir -p "${LOCAL_REPO}/docs/reviews"
{
  echo "# Pre-Launch Review Transcript"
  echo ""
  echo "- **Timestamp (UTC)**: \`${TIMESTAMP}\`"
  echo "- **Backend**: \`${BACKEND_USED}\`"
  echo "- **Host**: \`$(hostname)\`"
  echo "- **Repository**: \`${LOCAL_REPO}\`"
  echo "- **Snapshot SHA-256**: \`${SNAPSHOT_DIGEST}\`"
  echo "- **Pytest Exit**: \`${PYTEST_EXIT_CODE}\`"
  echo ""
  echo "## Tracked / Changed Files Snapshot"
  echo ""
  echo '```text'
  get_snapshot_inventory || true
  echo '```'
  echo ""
  echo "## Review Output"
  echo ""
  echo "${REVIEW_BODY}"
} > "${REVIEW_OUT}"

echo "[prelaunch-review] Saved review transcript to ${REVIEW_OUT} (backend=${BACKEND_USED}, snapshot_sha256=${SNAPSHOT_DIGEST}, pytest_rc=${PYTEST_EXIT_CODE})"
if [[ "${PYTEST_EXIT_CODE}" -ne 0 ]]; then
  echo "[prelaunch-review] ERROR: pytest exited non-zero (${PYTEST_EXIT_CODE}); propagating failure." >&2
  exit "${PYTEST_EXIT_CODE}"
fi

if [[ "${RECORD_ONLY}" -eq 0 ]]; then
  if ! PYTHONDONTWRITEBYTECODE=1 python3 -B - "${REVIEW_BODY}" <<'PYEOF'
import re
import sys

body = sys.argv[1]

neg_re = re.compile(
    r"(?im)(?:^#+\s*Pre-launch review\s*[—:-]\s*(?:FAIL|NO-GO|BLOCKED|UNDETERMINED)\b|"
    r"^[*_]{0,2}(?:Final\s+)?(?:Verdict|Release\s+gate|Gate|Launch recommendation)[*_]{0,2}\s*(?::|—|-)\s*[*_]{0,2}(?:NO-GO|FAIL|BLOCKED|UNDETERMINED)\b|"
    r"^FINAL_VERDICT\s*:\s*(?:FAIL|NO-GO|BLOCKED|UNDETERMINED)\b|"
    r"^[*_]{2}(?:NO-GO|FAIL|BLOCKED)\.[*_]{2})"
)
if neg_re.search(body):
    print("[prelaunch-review] Review gate FAILED/NO-GO/BLOCKED.", file=sys.stderr)
    raise SystemExit(2)

# Parse terminal summary block in one anchored check (FINAL_VERDICT, P0_COUNT, P1_COUNT, P2_COUNT).
fv_matches = re.findall(r"(?im)^FINAL_VERDICT\s*:", body)
p0_matches = re.findall(r"(?im)^P0_COUNT\s*:", body)
p1_matches = re.findall(r"(?im)^P1_COUNT\s*:", body)
p2_matches = re.findall(r"(?im)^P2_COUNT\s*:", body)
if not (len(fv_matches) == len(p0_matches) == len(p1_matches) == len(p2_matches) == 1):
    print(
        f"[prelaunch-review] Review gate FAILED: duplicate or missing terminal fields "
        f"(fv={len(fv_matches)}, p0={len(p0_matches)}, p1={len(p1_matches)}, p2={len(p2_matches)})",
        file=sys.stderr,
    )
    raise SystemExit(2)

term_m = re.search(
    r"(?ims)^FINAL_VERDICT\s*:\s*PASS\s*\r?\nP0_COUNT\s*:\s*0\s*\r?\nP1_COUNT\s*:\s*0\s*\r?\nP2_COUNT\s*:\s*(\d+)\s*\Z",
    body.strip(),
)
if not term_m:
    print("[prelaunch-review] Review gate FAILED: malformed or non-PASS terminal verdict block.", file=sys.stderr)
    raise SystemExit(2)

# Also reject ANY P0/P1 defect headings, table counts > 0, or bullet/bold severity tags anywhere in body.
if re.search(r"(?im)^#+\s*P[01]-\d+\b", body) or re.search(r"(?im)^\|\s*P[01]-\d+\s*\|", body):
    print("[prelaunch-review] Review gate FAILED: P0/P1 findings present.", file=sys.stderr)
    raise SystemExit(2)
if re.search(r"(?im)^\s*[-*•]\s*(?:\*{1,2}|\[)?P[01](?:\b|-\d+\b)", body):
    print("[prelaunch-review] Review gate FAILED: bulleted P0/P1 finding present.", file=sys.stderr)
    raise SystemExit(2)
if re.search(r"(?im)\*{2}\s*P[01](?:\s*-\s*\d+|\s+finding|\s*[:\]])", body):
    print("[prelaunch-review] Review gate FAILED: bold P0/P1 severity marker present.", file=sys.stderr)
    raise SystemExit(2)
for m in re.finditer(r"(?im)^\|\s*P([01])\s*\|\s*(\d+)\s*\|", body):
    if int(m.group(2)) > 0:
        print(f"[prelaunch-review] Review gate FAILED: P{m.group(1)} count={m.group(2)}.", file=sys.stderr)
        raise SystemExit(2)
PYEOF
  then
    exit 2
  fi
fi
INNER_EOF
chmod 0700 "${SUPERVISOR_SCRIPT}"

exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${LOCAL_REPO}" python3 -B -m flashcua_rua.shm_isolation wrap \
  --cache-root "${TMP_DIR}/shm_iso" -- \
  bash "${SUPERVISOR_SCRIPT}" "${LOCAL_REPO}" "${TMP_DIR}" "${RECORD_ONLY}" "${CODEX_BIN}" "${PYTEST_BIN}" "${KLINK_URL}"
