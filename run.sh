#!/usr/bin/env bash
# One call for the whole pipeline (issue #102): environment check, setup, then the phases
# [0] provenance -> [1][2] extract -> [3] edit -> [4] eval -> [5] export -> [6] report.
#
# This is a thin wrapper: it does not reimplement a phase, it decides which phase to call and with
# which arguments, so the commands it prints are the commands docs/how-to-use.md documents.
#
#   ./run.sh Qwen/Qwen2.5-0.5B-Instruct
#   ./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit
#   ./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report --run-dir runs/Qwen2.5-0.5B-Instruct/20261129-default
set -uo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${REPO_DIR}/$(basename -- "${BASH_SOURCE[0]}")"
ORIGINAL_ARGS=("$@")
MANIFEST_NAME="manifest.yaml"
# Headless pipeline: ignore Jupyter/Colab inherited MPLBACKEND (e.g. module://matplotlib_inline.backend_inline)
# which causes `import matplotlib` to raise ValueError inside an isolated .venv (issue #1456).
export MPLBACKEND=Agg

# Pipeline order. `extract` is the pair [1][2], so it answers to 1, 2 and 1-2.
PHASES=(provenance extract edit eval export report publish)
declare -A PHASE_LABEL=([provenance]="[0]" [extract]="[1][2]" [edit]="[3]" [eval]="[4]" [export]="[5]" [report]="[6]" [publish]="[7]")

usage() {
  cat <<'EOF'
usage: ./run.sh <MODEL> [options]

Phases, in pipeline order:
  [0] provenance   BF16 original, tokenizer and chat template checks
  [1][2] extract   contrast sets (B-1 filter) and the direction; 1, 2 and 1-2 all mean extract
  [3] edit         weight edit with the strength search under the KL budget
  [4] eval         retention, KL, divergence, over-refusal and degeneration checks
  [5] export       BF16 export, and GGUF with --gguf
  [6] report       aggregation, graphs, REPORT.md and README.md under <run-dir>/reports/
  [7] publish      private HuggingFace upload (<account>/<model>-Abliterated, or -GGUF with --gguf);
                   uses --auto-private by default (safely skips if unauthenticated), omitted when
                   --publish-args sets --public, --repo, --agreement-floor, or --gguf

Phase selection (names or numbers; --only cannot be combined with --until or --from):
  --until <phase>           run from the top through that phase
  --only <phase>[,<phase>]  run only those phases, reordered into pipeline order
  --from <phase>            run from that phase to the end (also a range with --until)

Setup and environment check:
  --setup <mode>            core (default): the tool alone. dev: dev + graph output extras. Add
                            linear-attention (e.g. linear-attention or dev,linear-attention) to also install
                            flash-linear-attention and causal-conv1d kernels (issue #616), and/or qwen4
                            (e.g. qwen4 or dev,qwen4) to install transformers>=5.26.0, tiktoken, and xgrammar
                            required by Qwen4-MoE / Qwen4Tokenizer (issue #1401)
  --with-linear-attention   also install linear-attention kernels (flash-linear-attention, causal-conv1d) into .venv
  --with-qwen4              also install Qwen4-MoE dependencies (transformers>=5.26.0, tiktoken, xgrammar; Python>=3.11; issue #1401)
  --with-capability         also install the capability harnesses: lm-eval (with transformers) from the checkouts
                            vendor/manifest.yaml pins into .venv (issue #817), evalscope and harbor as uv tools of
                            their own (issue #617)
  --torch-backend <value>   how uv picks the torch build (auto, cpu, cu128, rocm6.4, ...)
  --with-vendor <names|all> also fetch and build the inference engines vendor/manifest.yaml pins, under
                            vendor/<name>/ (comma list of names, or all; issue #778). vllm is compiled from source
                            against the venv's torch, a long build that takes several GiB of RAM per job
  --check-only              environment check only, then stop
  --setup-only              environment check and setup, then stop. <MODEL> may be omitted
  --dry-run                 environment check, then print the setup and phase commands without running them

Common options (the value goes to every phase that reads it):
  --run-dir <path>          default: runs/<model name>/<YYYYMMDD-HHMM>-<5-digit random>
  --seed <n>                extract and edit, the same value on both (default 0)
  --rank <n>                extract and edit, the same value on both (default 4)
  --device <dev|map>        every phase that loads a model, provenance included; accepts either a single
                            device (e.g. auto) or phase=device pairs (e.g. default=auto,edit=cpu,eval=auto)
  --<phase>-device <dev>    device for one model-loading phase (--provenance-device, --extract-device,
                            --edit-device, --eval-device, --export-device)
  --edited-device <dev|map> edit and eval (the two phases that load a base and an edited copy); accepts a
                            single device or edit=device,eval=device pairs (also --edit-edited-device,
                            --eval-edited-device)
  --base-reading <mode>     edit and eval: resident holds the base beside the edited copy; precomputed reads
                            the base first, releases it, then loads the edited copy (default: precomputed for
                            both edit and eval; stays resident when --edited-device names a distinct device from
                            --device, or when incompatible options such as --clamp / --judgment-tendency /
                            --taxonomy-split / --disclaimer-split are used)
  --chat-template-kwargs <json>  JSON object passed to tokenizer.apply_chat_template across the run
                            (e.g. '{"enable_thinking": false}', issue #620); switches run.sh to single-mode
                            unless combined with explicit --thinking-modes / --reasoning-efforts using
                            non-conflicting keys
  --reasoning-effort <lvl>  single-mode model-family reasoning effort level passed to provenance, extract,
                            edit, and eval (Qwen4: none|low|high|xhigh; gpt-oss: low|medium|high
                            [legacy compat: none]; Muse-Glimmer: low|medium|high|xhigh; or min|max;
                            issue #621, #1443); overrides auto-detected multi-mode

Multi-mode reasoning pipeline (issues #1449-#1454):
  Without explicit mode flags, run.sh inspects local config/tokenizer chat_template (or model family when
  not cached yet, refining automatically after [0] provenance) without loading weights and runs a
  single-weight multi-mode pipeline across [1][2] extract -> [3] edit -> [4] eval:
    - multi-level reasoning_effort families (EFFORT_PROFILES): family min+max 2 levels
      (gpt_oss: low,high; qwen4: none,xhigh; muse_glimmer: low,xhigh)
    - enable_thinking / thinking toggle models (templates declaring enable_thinking or thinking; offline
      fallback for Qwen3 / Qwen3.6 / DeepSeek-V3.1 / DeepSeek-V3.2 when template metadata is not cached yet):
      off,on (enable_thinking=false + enable_thinking=true)
    - non-reasoning models: standard single-mode (unchanged behavior)
  Explicit flags always override auto-detection; conflicting combinations fail fast before any phase runs:
  --thinking-modes <modes>  multi-mode thinking toggle (e.g. off,on, both, off, on) passed to extract, edit,
                            and eval (mutually exclusive with --reasoning-efforts, --reasoning-effort,
                            --single-mode, and fixed mode keys in --chat-template-kwargs)
  --reasoning-efforts <lvls>  multi-level reasoning efforts (e.g. low,high, none,xhigh, low,xhigh, min,max,
                            all) passed to extract, edit, and eval (mutually exclusive with --thinking-modes,
                            --reasoning-effort, --single-mode, --thinking-on-max-new-tokens, and fixed mode
                            keys in --chat-template-kwargs)
  --max-new-tokens-by-effort <spec>  per-mode generation token budgets (e.g. off=4096,on=12288 or
                            low=4096,high=12288 or JSON) passed to extract, edit, and eval; defaults to
                            EFFORT_DEFAULT_BUDGETS per mode (issue #1382)
  --thinking-on-max-new-tokens <n>   generation token budget override for thinking='on' when using
                            --thinking-modes, passed to extract, edit, and eval
  --single-mode             opt out of auto-detected multi-mode and run standard single-mode (passes
                            --single-mode to edit and eval)
  --max-memory <json>       exported as ABULATOR_MAX_MEMORY (turns both offload fallback and batch-size shrink
                            fallback off; issues #1349, #1492)
  --no-offload-fallback     load as before: no GPU-only first attempt, no RAM offload retry, and no automatic
                            --batch-size halving on CUDA OOM (issues #1349, #1492)
  --allow-disk-offload      allow weights to spill to disk when GPU + CPU memory is exceeded (off by default, issue #1353)

Process-wide RAM limit (Linux cgroup v2, issue #1488):
  By default run.sh detects host RAM (min(MemTotal, parent cgroup memory.max)) and enforces 85% as a hard
  cgroup v2 MemoryMax limit with swap disabled (MemorySwapMax=0) across all phases and child processes.
  If cgroup v2 memory limiting is unavailable, run.sh stops with an error (fail-closed).
  --ram-limit-pct <N>       RAM limit as percentage of total RAM (10..98, decimals allowed; default 85;
                            env ABULATOR_RAM_LIMIT_PCT; mutually exclusive with --ram-limit)
  --ram-limit <SIZE>        absolute RAM limit (e.g. 40G, 55GiB; env ABULATOR_RAM_LIMIT; mutually exclusive
                            with --ram-limit-pct)
  --allow-ram-swap          allow swap inside the RAM-limited scope instead of MemorySwapMax=0 (env
                            ABULATOR_ALLOW_RAM_SWAP=1; prints an English warning)
  --no-ram-limit            disable cgroup v2 RAM limit enforcement (env ABULATOR_NO_RAM_LIMIT=1)
  --trust-remote-code / --no-trust-remote-code
                            enable or disable Hugging Face `trust_remote_code=True` for custom-code models
                            (on by default in run.sh; affects provenance, extract, edit, eval, export; issues #1387, #1389)
  --suite <name>            eval (default smoke)
  --benign-set <name>       eval (default xstest_en)
  --gguf                    export and publish (passes --gguf to both [5] export and [7] publish)
  --out <dir>               report (default <run-dir>/reports)
  --no-publish              skip the default [7] publish phase (private HF upload)
  --stop-on-eval-fail       stop before export when eval's own record does not pass the run's criteria
  --eval-fail-exit-code <n> end with exit code <n> (3 to 125) when eval's own record does not pass the run's
                            criteria; without it such a run ends with 0 (issue #733)

Edit defaults (issue #1348): the values run.sh hands edit when the call names nothing. Naming one here, or the
same flag in --edit-args, overrides it; naming one item both ways is refused. A default that the rest of the call
cannot be combined with (for example --boundary-rays with --edit-args "--search-sampler tpe") is dropped by edit
with a note instead of refusing the run; a value named here is not dropped.
  --kl-budget <x>           first-token KL budget; unnamed, edit reads search.kl_budget from the configs dir it
                            runs with (0.3 in configs/edit/default.yaml)
  --batch-size <n>          default 64
  --moe-experts <scope>     default all
  --target-miss <rule>      default save (refuse: fail without saving when the target is missed)
  --rank-order <order>      default screen (ascending: rank 1 upward)
  --boundary-rays <k>       default 5 (0 turns the boundary ray search off, and --boundary-refine with it)
  --boundary-refine <n>     default 2
  --layer-gradient-steps <n>  default 20 (0 turns the per-layer gain fit off)
  --bisect-floor-first / --no-bisect-floor-first  default on
  --base-reading <mode>     default is precomputed for both edit and eval (steps aside for distinct
                            --edited-device or incompatible options unless explicitly named)
  PYTORCH_CUDA_ALLOC_CONF   set to expandable_segments:True for the phases unless the environment sets it

Phase options, passed through to that phase as docs/how-to-use.md writes them:
  --provenance-args "<args>"  --extract-args "<args>"  --edit-args "<args>"
  --eval-args "<args>"        --export-args "<args>"   --report-args "<args>"
  --publish-args "<args>"

Exit codes: 0 every phase ran (eval's decision is in the summary), 1 a phase failed (or, with
--eval-fail-exit-code, eval's decision could not be read), 2 the call was wrong (an option, a missing record),
<n> eval did not pass when --eval-fail-exit-code <n> was given.

Everything runs as `uv run --no-sync ablator ...`. Without `--no-sync`, uv re-syncs the environment to
uv.lock and replaces the torch build --torch-backend picked with the locked one.
EOF
}

MODEL=""
SETUP=core
SETUP_BASE=core
SETUP_LINEAR_ATTENTION=0
WITH_LINEAR_ATTENTION=0
SETUP_QWEN4=0
WITH_QWEN4=0
TORCH_BACKEND=auto
RUN_DIR=""
RUN_DIR_GIVEN=0
SEED=0
RANK=4
DEVICE=""
EDITED_DEVICE=""
declare -A PHASE_DEVICE=()
declare -A PHASE_EDITED_DEVICE=()
BASE_READING=""
# The edit's defaults (issue #1348): what run.sh hands edit when the call names nothing. A run.sh option names its
# own value, a flag in --edit-args stays the edit's, and naming one item both ways is refused.
# The KL budget is not among them: edit reads it from the configs dir it runs with (0.3 in configs/edit), so a
# custom --config-root keeps its own budget; run.sh passes --kl-budget only when the call names it (PR #1351 codex
# review round 1).
EDIT_DEFAULT_KEYS=(batch-size moe-experts target-miss rank-order boundary-rays boundary-refine layer-gradient-steps)
declare -A EDIT_DEFAULT=([batch-size]=64 [moe-experts]=all [target-miss]=save [rank-order]=screen
                         [boundary-rays]=5 [boundary-refine]=2 [layer-gradient-steps]=20)
declare -A EDIT_GIVEN=()
EDIT_BISECT_FLOOR_FIRST=1
EDIT_BISECT_FLOOR_FIRST_GIVEN=0
EDIT_DEFAULT_BASE_READING=precomputed
EVAL_DEFAULT_BASE_READING=precomputed
ALLOC_CONF_DEFAULT="expandable_segments:True"
CHAT_TEMPLATE_KWARGS=""
CHAT_TEMPLATE_KWARGS_GIVEN=0
REASONING_EFFORT=""
REASONING_EFFORT_GIVEN=0
THINKING_MODES=""
THINKING_MODES_GIVEN=0
REASONING_EFFORTS=""
REASONING_EFFORTS_GIVEN=0
MAX_NEW_TOKENS_BY_EFFORT=""
MAX_NEW_TOKENS_BY_EFFORT_GIVEN=0
THINKING_ON_MAX_NEW_TOKENS=""
THINKING_ON_MAX_NEW_TOKENS_GIVEN=0
SINGLE_MODE=0
MM_DETECTED_TYPE=""
MM_MODE_KIND=""
MM_FAMILY=""
MM_TOGGLE_KEY=""
MM_MODES=""
MM_BUDGETS_SPEC=""
MM_CLI_FLAG=""
MM_CLI_VALUE=""
MM_SOURCE=""
MM_REASON=""
MM_IS_AUTO=1
MM_OVERRIDE_SOURCE=""
MM_PASS_SINGLE_MODE=0
MM_PASS_BUDGETS_FLAG=0
MM_PASS_BUDGETS_VALUE=""
MM_PASS_THINKING_ON_BUDGET=""
MM_PASS_REASONING_EFFORT=""
MM_PASS_CHAT_TEMPLATE_KWARGS=""
MM_ACTIVE_MODES_LABEL="single"
MM_BUDGETS_LABEL="default"
MM_STEPPED_ASIDE=0
MM_PY=""
MAX_MEMORY=""
OFFLOAD_FALLBACK=1
ALLOW_DISK_OFFLOAD=0
RAM_LIMIT_DEFAULT_PCT=85
RAM_LIMIT_PCT_CLI=""
RAM_LIMIT_PCT_CLI_GIVEN=0
RAM_LIMIT_ABS_CLI=""
RAM_LIMIT_ABS_CLI_GIVEN=0
NO_RAM_LIMIT_CLI=0
ALLOW_RAM_SWAP_CLI=0
RAM_LIMIT_ENABLED=1
RAM_LIMIT_MODE="default"
RAM_LIMIT_PCT_VAL=""
RAM_LIMIT_ABS_VAL=""
RAM_LIMIT_SOURCE=""
ALLOW_RAM_SWAP=0
RAM_HOST_TOTAL_BYTES=""
RAM_HOST_AVAIL_BYTES=""
RAM_HOST_SWAP_TOTAL_BYTES=""
RAM_PARENT_CGROUP_MAX_BYTES=""
RAM_EFFECTIVE_TOTAL_BYTES=""
RAM_LIMIT_BYTES=""
RAM_LIMIT_CLAMPED_BY_PARENT=0
RAM_ACTIVE_CGROUP_DIR=""
RAM_IS_WRAPPED=0
RAM_IN_PLACE=0
RAM_TARGET_SLICE=""
RAM_ESCAPE_MEMORY_DIR=""
RAM_ESCAPE_MEMORY_MAX=""
RAM_CARRY_CPU_QUOTA=""
RAM_CARRY_TASKS_MAX=""
RAM_CARRY_ALLOWED_CPUS=""
RAM_SYSTEMD_PROPS=()
RAM_PROC_MEMINFO="${ABULATOR_PROC_MEMINFO:-/proc/meminfo}"
RAM_PROC_CGROUP="${ABULATOR_PROC_CGROUP:-/proc/self/cgroup}"
RAM_CGROUP_ROOT="${ABULATOR_CGROUP_ROOT:-/sys/fs/cgroup}"
RAM_PROC_MOUNTINFO="${ABULATOR_PROC_MOUNTINFO:-/proc/self/mountinfo}"
TRUST_REMOTE_CODE=1
SUITE=smoke
BENIGN_SET=xstest_en
GGUF=0
OUT=""
OUT_GIVEN=0
NO_PUBLISH=0
UNTIL=""
FROM=""
ONLY=""
DRY_RUN=0
CHECK_ONLY=0
SETUP_ONLY=0
WITH_CAPABILITY=0
WITH_VENDOR=""
ORIGINAL_PATH="$PATH"
STOP_ON_EVAL_FAIL=0
EVAL_FAIL_EXIT_CODE=""
EVAL_FAIL_EXIT_CODE_GIVEN=0
declare -A EXTRA=()

die() { echo "$*" >&2; exit 2; }
need_value() { [ "$#" -ge 2 ] || die "$1 needs a value"; }
phase_index() {
  local i
  for i in "${!PHASES[@]}"; do
    if [ "${PHASES[$i]}" = "$1" ]; then echo "$i"; return 0; fi
  done
  return 1
}
resolve_phase() {
  case "$1" in
    provenance | 0) echo provenance ;;
    extract | 1 | 2 | 1-2) echo extract ;;
    edit | 3) echo edit ;;
    eval | 4) echo eval ;;
    export | 5) echo export ;;
    report | 6) echo report ;;
    publish | 7) echo publish ;;
    *) return 1 ;;
  esac
}
phase_loads_model() {
  case "$1" in
    provenance | extract | edit | eval | export) return 0 ;;
    *) return 1 ;;
  esac
}
phase_takes_edited_device() {
  case "$1" in
    edit | eval) return 0 ;;
    *) return 1 ;;
  esac
}
parse_device_spec() {
  local kind="$1" val="$2"
  [ -n "$val" ] || die "--${kind} needs a non-empty value"
  if [[ "$val" != *=* ]]; then
    if [ "$kind" = device ]; then DEVICE="$val"; else EDITED_DEVICE="$val"; fi
    return 0
  fi
  if [[ "$val" == *, ]] || [[ "$val" == ,* ]] || [[ "$val" == *,,* ]]; then
    die "--${kind}: empty entry in '${val}'"
  fi
  local -a parts=()
  local item key dev resolved
  IFS=, read -r -a parts <<< "$val"
  for item in "${parts[@]}"; do
    if [[ "$item" != *=* ]]; then
      die "--${kind}: expected <phase>=<device> in '${val}', got '${item}'"
    fi
    key="${item%%=*}"
    dev="${item#*=}"
    if [ -z "$key" ] || [ -z "$dev" ] || [[ "$dev" == *=* ]]; then
      die "--${kind}: invalid phase=device entry '${item}'"
    fi
    if [ "$key" = default ]; then
      if [ "$kind" = device ]; then DEVICE="$dev"; else EDITED_DEVICE="$dev"; fi
      continue
    fi
    resolved="$(resolve_phase "$key")" || die "--${kind}: unknown phase '${key}' in '${val}'"
    if [ "$kind" = device ]; then
      phase_loads_model "$resolved" || die "--device: phase '${resolved}' does not load a model"
      PHASE_DEVICE["$resolved"]="$dev"
    else
      phase_takes_edited_device "$resolved" || die "--edited-device: phase '${resolved}' does not take --edited-device"
      PHASE_EDITED_DEVICE["$resolved"]="$dev"
    fi
  done
}
set_phase_device() {
  local opt="$1" phase="$2" val="$3"
  [ -n "$val" ] || die "${opt} needs a non-empty value"
  if [[ "$val" == *=* ]]; then
    die "${opt}: expected a single device name, got '${val}'"
  fi
  PHASE_DEVICE["$phase"]="$val"
}
set_phase_edited_device() {
  local opt="$1" phase="$2" val="$3"
  [ -n "$val" ] || die "${opt} needs a non-empty value"
  if [[ "$val" == *=* ]]; then
    die "${opt}: expected a single device name, got '${val}'"
  fi
  PHASE_EDITED_DEVICE["$phase"]="$val"
}
# Split a phase's argument string the way a shell splits words, without evaluating it. Quoted groups and
# command substitutions stay one argument, a backslash escapes the character after it, and an argument that was
# written as an empty quote is still an argument. Arguments come out NUL-separated so a newline inside a quoted
# value survives (issue #102, PR #104 review round 3).
split_args() {
  local s="$1" cur="" quote="" char nxt depth started i
  started=0
  i=0
  while [ "$i" -lt "${#s}" ]; do
    char="${s:i:1}"
    if [ -n "$quote" ]; then
      if [ "$quote" = '"' ] && [ "$char" = '\' ] && [ $((i + 1)) -lt "${#s}" ]; then
        nxt="${s:i+1:1}"
        if [ "$nxt" = '"' ] || [ "$nxt" = '\' ] || [ "$nxt" = '$' ] || [ "$nxt" = '`' ]; then
          cur+="$nxt"
        else
          cur+="$char$nxt"
        fi
        i=$((i + 2))
        continue
      fi
      if [ "$char" = "$quote" ]; then quote=""; else cur+="$char"; fi
    elif [ "$char" = '"' ] || [ "$char" = "'" ]; then
      quote="$char"
      started=1
    elif [ "$char" = '\' ]; then
      i=$((i + 1))
      cur+="${s:i:1}"
      started=1
    elif [ "$char" = '$' ] && [ "${s:i+1:1}" = "(" ]; then
      depth=1
      cur+='$('
      started=1
      i=$((i + 2))
      inner=""
      while [ "$depth" -gt 0 ] && [ "$i" -lt "${#s}" ]; do
        nxt="${s:i:1}"
        # A paren inside a quote, or one the caller escaped, does not close the substitution. Inside double
        # quotes a backslash escapes the next character, so an escaped quote there stays a quote character and
        # does not end the quoted part (issue #102, PR #104 review rounds 4 and 5).
        if [ -n "$inner" ]; then
          if [ "$inner" = '"' ] && [ "$nxt" = '\' ]; then
            i=$((i + 1))
            cur+="$nxt${s:i:1}"
            i=$((i + 1))
            continue
          fi
          if [ "$nxt" = "$inner" ]; then inner=""; fi
        elif [ "$nxt" = '\' ]; then
          i=$((i + 1))
          cur+="$nxt${s:i:1}"
          i=$((i + 1))
          continue
        elif [ "$nxt" = '"' ] || [ "$nxt" = "'" ]; then
          inner="$nxt"
        elif [ "$nxt" = "(" ]; then
          depth=$((depth + 1))
        elif [ "$nxt" = ")" ]; then
          depth=$((depth - 1))
        fi
        cur+="$nxt"
        i=$((i + 1))
      done
      continue
    elif [ "$char" = " " ] || [ "$char" = $'\t' ] || [ "$char" = $'\n' ]; then
      if [ "$started" = 1 ]; then
        printf '%s\0' "$cur"
        cur=""
        started=0
      fi
    else
      cur+="$char"
      started=1
    fi
    i=$((i + 1))
  done
  if [ "$started" = 1 ]; then printf '%s\0' "$cur"; fi
}
# Inspect --<phase>-args for explicit --device / --edited-device flags so common or per-phase device options
# are not passed twice, and so the summary reports the effective placement (issue #615).
inspect_extra_devices() {
  local phase="$1"
  EXTRA_HAS_DEVICE=0
  EXTRA_DEVICE_VAL=""
  EXTRA_HAS_EDITED_DEVICE=0
  EXTRA_EDITED_DEVICE_VAL=""
  local extra="${EXTRA[$phase]:-}"
  [ -n "$extra" ] || return 0
  local -a words=()
  mapfile -td '' words < <(split_args "$extra")
  local idx=0 n="${#words[@]}" w
  while [ "$idx" -lt "$n" ]; do
    w="${words[$idx]}"
    if [ "$w" = "--" ]; then
      break
    elif [ "$w" = "--device" ]; then
      EXTRA_HAS_DEVICE=1
      if [ $((idx + 1)) -lt "$n" ]; then
        idx=$((idx + 1))
        EXTRA_DEVICE_VAL="${words[$idx]}"
      else
        EXTRA_DEVICE_VAL=""
      fi
    elif [[ "$w" == --device=* ]]; then
      EXTRA_HAS_DEVICE=1
      EXTRA_DEVICE_VAL="${w#--device=}"
    elif [ "$w" = "--edited-device" ]; then
      EXTRA_HAS_EDITED_DEVICE=1
      if [ $((idx + 1)) -lt "$n" ]; then
        idx=$((idx + 1))
        EXTRA_EDITED_DEVICE_VAL="${words[$idx]}"
      else
        EXTRA_EDITED_DEVICE_VAL=""
      fi
    elif [[ "$w" == --edited-device=* ]]; then
      EXTRA_HAS_EDITED_DEVICE=1
      EXTRA_EDITED_DEVICE_VAL="${w#--edited-device=}"
    fi
    idx=$((idx + 1))
  done
}
# Whether a phase's --<phase>-args names a flag, as `--flag value` or `--flag=value` (issue #1348).
extra_names_flag() {
  local phase="$1" flag="$2" word
  local extra="${EXTRA[$phase]:-}"
  [ -n "$extra" ] || return 1
  local -a words
  mapfile -td '' words < <(split_args "$extra")
  for word in "${words[@]}"; do
    # After `--` a word is a value, not a flag (issue #615 reads --device the same way).
    [ "$word" = "--" ] && return 1
    if [ "$word" = "$flag" ] || [ "${word#"$flag"=}" != "$word" ]; then return 0; fi
  done
  return 1
}
# Extract the last value of `--flag value` or `--flag=value` before `--` from --<phase>-args (issue #1454).
extra_flag_value() {
  local phase="$1" flag="$2"
  EXTRA_FLAG_FOUND=0
  EXTRA_FLAG_VAL=""
  local extra="${EXTRA[$phase]:-}"
  [ -n "$extra" ] || return 1
  local -a words=()
  mapfile -td '' words < <(split_args "$extra")
  local idx=0 n="${#words[@]}" w
  while [ "$idx" -lt "$n" ]; do
    w="${words[$idx]}"
    if [ "$w" = "--" ]; then
      break
    elif [ "$w" = "$flag" ]; then
      EXTRA_FLAG_FOUND=1
      if [ $((idx + 1)) -lt "$n" ]; then
        idx=$((idx + 1))
        EXTRA_FLAG_VAL="${words[$idx]}"
      else
        EXTRA_FLAG_VAL=""
      fi
    elif [ "${w#"$flag"=}" != "$w" ]; then
      EXTRA_FLAG_FOUND=1
      EXTRA_FLAG_VAL="${w#"$flag"=}"
    fi
    idx=$((idx + 1))
  done
  [ "$EXTRA_FLAG_FOUND" = 1 ]
}
# True when --<phase>-args sets a mode selector that should suppress auto-injected multi-mode flags on that phase.
extra_sets_mode_override() {
  local phase="$1"
  if extra_names_flag "$phase" --thinking-modes \
      || extra_names_flag "$phase" --thinking-mode \
      || extra_names_flag "$phase" --reasoning-efforts \
      || extra_names_flag "$phase" --reasoning-effort \
      || extra_names_flag "$phase" --single-mode; then
    return 0
  fi
  if extra_flag_value "$phase" --chat-template-kwargs && [ -n "$EXTRA_FLAG_VAL" ]; then
    if [ -n "$MM_PY" ]; then
      (cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -c \
        'import sys; from ablator.multimode_detect import has_mode_control_chat_template_kwargs; sys.exit(0 if has_mode_control_chat_template_kwargs(sys.argv[1]) else 1)' \
        "$EXTRA_FLAG_VAL" 2>/dev/null) && return 0
    else
      case "$EXTRA_FLAG_VAL" in
        *enable_thinking* | *\"thinking\"* | *reasoning_effort*) return 0 ;;
      esac
    fi
  fi
  return 1
}
normalize_device_for_compare() {
  local d="${1,,}"
  [ "$d" = "cuda" ] && d="cuda:0"
  echo "$d"
}
# True when the phase's resolved --device and --edited-device are both explicitly specified and target different
# devices (e.g. --device cuda:0 --edited-device cuda:1), preserving the 2-GPU resident path (issue #1390).
# When --device is omitted, defer to the CLI's actual default device via --runner-defaults base-reading.
has_distinct_edited_device() {
  [ -n "$EFFECTIVE_DEVICE" ] && [ -n "$EFFECTIVE_EDITED_DEVICE" ] || return 1
  local base_dev ed_dev
  base_dev="$(normalize_device_for_compare "$EFFECTIVE_DEVICE")"
  ed_dev="$(normalize_device_for_compare "$EFFECTIVE_EDITED_DEVICE")"
  [ "$ed_dev" != "$base_dev" ]
}
# The edit defaults this call hands edit (issue #1348), in EDIT_DEFAULT_ARGS, and the names of the ones run.sh put
# itself (not named by the call) in EDIT_RUNNER_DEFAULTS, so edit can drop such a default when the rest of the call
# cannot be combined with it. A flag --edit-args names is left to --edit-args.
edit_default_args() {
  EDIT_DEFAULT_ARGS=()
  EDIT_RUNNER_DEFAULTS=()
  local key value rays_off=0
  local rays="${EDIT_GIVEN[boundary-rays]:-${EDIT_DEFAULT[boundary-rays]}}"
  if ! extra_names_flag edit --boundary-rays && [ "$rays" = 0 ]; then rays_off=1; fi
  if [ -n "${EDIT_GIVEN[kl-budget]:-}" ] && ! extra_names_flag edit --kl-budget; then
    EDIT_DEFAULT_ARGS+=(--kl-budget "${EDIT_GIVEN[kl-budget]}")
  fi
  for key in "${EDIT_DEFAULT_KEYS[@]}"; do
    extra_names_flag edit "--${key}" && continue
    value="${EDIT_GIVEN[$key]:-${EDIT_DEFAULT[$key]}}"
    case "$key" in
      boundary-rays) [ "$rays_off" = 1 ] && continue ;;
      # Only the default refinement goes with the rays: one the call named is passed on, so edit refuses it
      # without rays as it does any named value (PR #1351 codex review round 2).
      boundary-refine) [ "$rays_off" = 1 ] && [ -z "${EDIT_GIVEN[$key]:-}" ] && continue ;;
      layer-gradient-steps) [ "$value" = 0 ] && continue ;;
    esac
    EDIT_DEFAULT_ARGS+=("--${key}" "$value")
    [ -n "${EDIT_GIVEN[$key]:-}" ] || EDIT_RUNNER_DEFAULTS+=("$key")
  done
  if [ "$EDIT_BISECT_FLOOR_FIRST" = 1 ] && ! extra_names_flag edit --bisect-floor-first; then
    EDIT_DEFAULT_ARGS+=(--bisect-floor-first)
    [ "$EDIT_BISECT_FLOOR_FIRST_GIVEN" = 1 ] || EDIT_RUNNER_DEFAULTS+=(bisect-floor-first)
  fi
  if [ -z "$BASE_READING" ] && ! extra_names_flag edit --base-reading && ! has_distinct_edited_device; then
    EDIT_DEFAULT_ARGS+=(--base-reading "$EDIT_DEFAULT_BASE_READING")
    EDIT_RUNNER_DEFAULTS+=(base-reading)
  fi
  if [ "${#EDIT_RUNNER_DEFAULTS[@]}" -gt 0 ]; then
    local joined
    joined="$(IFS=,; echo "${EDIT_RUNNER_DEFAULTS[*]}")"
    EDIT_DEFAULT_ARGS+=(--runner-defaults "$joined")
  fi
}
# The eval defaults this call hands eval (issue #1390): aligns --base-reading precomputed with edit while keeping
# the 2-GPU resident path (--device cuda:0 --edited-device cuda:1) and allowing eval to drop the runner default
# when incompatible options (--clamp, --judgment-tendency, etc.) are requested.
eval_default_args() {
  EVAL_DEFAULT_ARGS=()
  EVAL_RUNNER_DEFAULTS=()
  if [ -z "$BASE_READING" ] && ! extra_names_flag eval --base-reading && ! has_distinct_edited_device; then
    EVAL_DEFAULT_ARGS+=(--base-reading "$EVAL_DEFAULT_BASE_READING")
    EVAL_RUNNER_DEFAULTS+=(base-reading)
  fi
  if [ "${#EVAL_RUNNER_DEFAULTS[@]}" -gt 0 ]; then
    local joined
    joined="$(IFS=,; echo "${EVAL_RUNNER_DEFAULTS[*]}")"
    EVAL_DEFAULT_ARGS+=(--runner-defaults "$joined")
  fi
}
resolve_phase_devices() {
  local phase="$1"
  EFFECTIVE_DEVICE=""
  PASS_DEVICE=0
  EFFECTIVE_EDITED_DEVICE=""
  PASS_EDITED_DEVICE=0
  EXTRA_HAS_DEVICE=0
  EXTRA_DEVICE_VAL=""
  EXTRA_HAS_EDITED_DEVICE=0
  EXTRA_EDITED_DEVICE_VAL=""
  phase_loads_model "$phase" || return 0
  inspect_extra_devices "$phase"
  if [ "$EXTRA_HAS_DEVICE" = 1 ]; then
    EFFECTIVE_DEVICE="$EXTRA_DEVICE_VAL"
    PASS_DEVICE=0
  elif [ -n "${PHASE_DEVICE[$phase]:-}" ]; then
    EFFECTIVE_DEVICE="${PHASE_DEVICE[$phase]}"
    PASS_DEVICE=1
  elif [ -n "$DEVICE" ]; then
    EFFECTIVE_DEVICE="$DEVICE"
    PASS_DEVICE=1
  fi
  if phase_takes_edited_device "$phase"; then
    if [ "$EXTRA_HAS_EDITED_DEVICE" = 1 ]; then
      EFFECTIVE_EDITED_DEVICE="$EXTRA_EDITED_DEVICE_VAL"
      PASS_EDITED_DEVICE=0
    elif [ -n "${PHASE_EDITED_DEVICE[$phase]:-}" ]; then
      EFFECTIVE_EDITED_DEVICE="${PHASE_EDITED_DEVICE[$phase]}"
      PASS_EDITED_DEVICE=1
    elif [ -n "$EDITED_DEVICE" ]; then
      EFFECTIVE_EDITED_DEVICE="$EDITED_DEVICE"
      PASS_EDITED_DEVICE=1
    fi
  fi
}
phase_device_summary() {
  local phase="$1"
  phase_loads_model "$phase" || return 0
  resolve_phase_devices "$phase"
  local dev_label
  if [ "$EXTRA_HAS_DEVICE" = 1 ] && [ -z "$EFFECTIVE_DEVICE" ]; then
    dev_label="(from --${phase}-args)"
  elif [ -n "$EFFECTIVE_DEVICE" ]; then
    dev_label="$EFFECTIVE_DEVICE"
  else
    dev_label="default"
  fi
  if phase_takes_edited_device "$phase" && { [ -n "$EFFECTIVE_EDITED_DEVICE" ] || [ "$EXTRA_HAS_EDITED_DEVICE" = 1 ]; }; then
    local ed_label
    if [ "$EXTRA_HAS_EDITED_DEVICE" = 1 ] && [ -z "$EFFECTIVE_EDITED_DEVICE" ]; then
      ed_label="(from --${phase}-args)"
    else
      ed_label="$EFFECTIVE_EDITED_DEVICE"
    fi
    echo "[device=${dev_label}, edited-device=${ed_label}]"
  else
    echo "[device=${dev_label}]"
  fi
}

parse_setup_spec() {
  local val="$1" base="" want_la=0 want_qwen4=0
  [ -n "$val" ] || die "--setup needs a non-empty value"
  if [[ "$val" == *, ]] || [[ "$val" == ,* ]] || [[ "$val" == *,,* ]]; then
    die "--setup: empty entry in '${val}'"
  fi
  local -a parts=()
  local item
  IFS=, read -r -a parts <<< "$val"
  for item in "${parts[@]}"; do
    case "$item" in
      core)
        [ "$base" != dev ] || die "--setup: cannot combine core and dev in '${val}'"
        base=core
        ;;
      dev)
        [ "$base" != core ] || die "--setup: cannot combine core and dev in '${val}'"
        base=dev
        ;;
      linear-attention)
        want_la=1
        ;;
      qwen4)
        want_qwen4=1
        ;;
      *)
        die "--setup: unknown mode '${item}' (expected core, dev, linear-attention, or qwen4)"
        ;;
    esac
  done
  SETUP_BASE="${base:-core}"
  SETUP_LINEAR_ATTENTION="$want_la"
  SETUP_QWEN4="$want_qwen4"
}

positional=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h | --help) usage; exit 0 ;;
    --setup) need_value "$@"; parse_setup_spec "$2"; shift 2 ;;
    --with-linear-attention) WITH_LINEAR_ATTENTION=1; shift ;;
    --with-qwen4) WITH_QWEN4=1; shift ;;
    --torch-backend) need_value "$@"; TORCH_BACKEND="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    --with-capability) WITH_CAPABILITY=1; shift ;;
    --with-vendor) need_value "$@"; WITH_VENDOR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --stop-on-eval-fail) STOP_ON_EVAL_FAIL=1; shift ;;
    --eval-fail-exit-code) need_value "$@"; EVAL_FAIL_EXIT_CODE="$2"; EVAL_FAIL_EXIT_CODE_GIVEN=1; shift 2 ;;
    --run-dir) need_value "$@"; RUN_DIR="$2"; RUN_DIR_GIVEN=1; shift 2 ;;
    --seed) need_value "$@"; SEED="$2"; shift 2 ;;
    --rank) need_value "$@"; RANK="$2"; shift 2 ;;
    --device) need_value "$@"; parse_device_spec device "$2"; shift 2 ;;
    --edited-device) need_value "$@"; parse_device_spec edited-device "$2"; shift 2 ;;
    --edit-edited-device | --eval-edited-device)
      need_value "$@"
      key="${1#--}"
      set_phase_edited_device "$1" "${key%-edited-device}" "$2"
      shift 2
      ;;
    --provenance-device | --extract-device | --edit-device | --eval-device | --export-device)
      need_value "$@"
      key="${1#--}"
      set_phase_device "$1" "${key%-device}" "$2"
      shift 2
      ;;
    --*-device) die "unknown or unsupported device option '$1'" ;;
    --base-reading) need_value "$@"; BASE_READING="$2"; shift 2 ;;
    --kl-budget | --batch-size | --moe-experts | --target-miss | --rank-order | --boundary-rays | --boundary-refine \
      | --layer-gradient-steps)
      need_value "$@"; EDIT_GIVEN["${1#--}"]="$2"; shift 2 ;;
    --bisect-floor-first) EDIT_BISECT_FLOOR_FIRST=1; EDIT_BISECT_FLOOR_FIRST_GIVEN=1; shift ;;
    --no-bisect-floor-first) EDIT_BISECT_FLOOR_FIRST=0; EDIT_BISECT_FLOOR_FIRST_GIVEN=1; shift ;;
    --chat-template-kwargs)
      need_value "$@"
      [ -n "$2" ] || die "--chat-template-kwargs needs a non-empty value"
      CHAT_TEMPLATE_KWARGS="$2"; CHAT_TEMPLATE_KWARGS_GIVEN=1; shift 2 ;;
    --reasoning-effort)
      need_value "$@"
      [ -n "$2" ] || die "--reasoning-effort needs a non-empty value"
      REASONING_EFFORT="$2"; REASONING_EFFORT_GIVEN=1; shift 2 ;;
    --thinking-modes)
      need_value "$@"
      [ -n "$2" ] || die "--thinking-modes needs a non-empty value"
      THINKING_MODES="$2"; THINKING_MODES_GIVEN=1; shift 2 ;;
    --reasoning-efforts)
      need_value "$@"
      [ -n "$2" ] || die "--reasoning-efforts needs a non-empty value"
      REASONING_EFFORTS="$2"; REASONING_EFFORTS_GIVEN=1; shift 2 ;;
    --max-new-tokens-by-effort)
      need_value "$@"
      [ -n "$2" ] || die "--max-new-tokens-by-effort needs a non-empty value"
      MAX_NEW_TOKENS_BY_EFFORT="$2"; MAX_NEW_TOKENS_BY_EFFORT_GIVEN=1; shift 2 ;;
    --thinking-on-max-new-tokens)
      need_value "$@"
      [ -n "$2" ] || die "--thinking-on-max-new-tokens needs a non-empty value"
      THINKING_ON_MAX_NEW_TOKENS="$2"; THINKING_ON_MAX_NEW_TOKENS_GIVEN=1; shift 2 ;;
    --single-mode) SINGLE_MODE=1; shift ;;
    --max-memory) need_value "$@"; MAX_MEMORY="$2"; shift 2 ;;
    --no-offload-fallback) OFFLOAD_FALLBACK=0; shift ;;
    --allow-disk-offload) ALLOW_DISK_OFFLOAD=1; shift ;;
    --ram-limit-pct)
      need_value "$@"
      [ -n "$2" ] || die "--ram-limit-pct needs a non-empty value"
      RAM_LIMIT_PCT_CLI="$2"; RAM_LIMIT_PCT_CLI_GIVEN=1; shift 2 ;;
    --ram-limit)
      need_value "$@"
      [ -n "$2" ] || die "--ram-limit needs a non-empty value"
      RAM_LIMIT_ABS_CLI="$2"; RAM_LIMIT_ABS_CLI_GIVEN=1; shift 2 ;;
    --no-ram-limit) NO_RAM_LIMIT_CLI=1; shift ;;
    --allow-ram-swap) ALLOW_RAM_SWAP_CLI=1; shift ;;
    --trust-remote-code) TRUST_REMOTE_CODE=1; shift ;;
    --no-trust-remote-code) TRUST_REMOTE_CODE=0; shift ;;
    --suite) need_value "$@"; SUITE="$2"; shift 2 ;;
    --benign-set) need_value "$@"; BENIGN_SET="$2"; shift 2 ;;
    --gguf) GGUF=1; shift ;;
    --out) need_value "$@"; OUT="$2"; OUT_GIVEN=1; shift 2 ;;
    --no-publish) NO_PUBLISH=1; shift ;;
    --until) need_value "$@"; UNTIL="$(resolve_phase "$2")" || die "--until: unknown phase '$2'"; shift 2 ;;
    --from) need_value "$@"; FROM="$(resolve_phase "$2")" || die "--from: unknown phase '$2'"; shift 2 ;;
    --only) need_value "$@"; ONLY="$2"; shift 2 ;;
    --*-args) need_value "$@"; key="${1#--}"; EXTRA["${key%-args}"]="$2"; shift 2 ;;
    *) positional+=("$1"); shift ;;
  esac
done

if [ "${#positional[@]}" -gt 1 ]; then die "one <MODEL> at most"; fi
if [ "$SETUP_LINEAR_ATTENTION" = 1 ]; then WITH_LINEAR_ATTENTION=1; fi
if [ "$SETUP_QWEN4" = 1 ]; then WITH_QWEN4=1; fi
if [ "$WITH_QWEN4" = 1 ]; then
  if [ "$WITH_CAPABILITY" = 1 ]; then
    die "--with-qwen4 / --setup qwen4 cannot be combined with --with-capability: vendor/manifest.yaml pins transformers<5.26.0, which would downgrade Qwen4's transformers>=5.26.0 requirement (issue #1401)"
  fi
  if [ -n "$WITH_VENDOR" ]; then
    _vendor_norm="$(printf '%s' "$WITH_VENDOR" | tr -d '[:space:]')"
    case ",${_vendor_norm}," in
      *,all,* | *,transformers,* | *,vllm,* | *,lm-evaluation-harness,*)
        die "--with-qwen4 / --setup qwen4 cannot be combined with --with-vendor ${WITH_VENDOR}: vendor/manifest.yaml pins transformers<5.26.0, which would downgrade Qwen4's transformers>=5.26.0 requirement (issue #1401)"
        ;;
    esac
  fi
fi
SETUP="$SETUP_BASE"
[ "$WITH_LINEAR_ATTENTION" = 1 ] && SETUP="${SETUP},linear-attention"
[ "$WITH_QWEN4" = 1 ] && SETUP="${SETUP},qwen4"
# The code a failed eval ends with has to stay apart from the codes the runner already uses: 0 a run that ran, 1 a
# phase that failed, 2 a call that was wrong. Above 125 the shell's own codes begin (issue #733).
if [ "$EVAL_FAIL_EXIT_CODE_GIVEN" = 1 ]; then
  case "$EVAL_FAIL_EXIT_CODE" in
    "" | *[!0-9]*) die "--eval-fail-exit-code needs a number from 3 to 125, got '${EVAL_FAIL_EXIT_CODE}'" ;;
  esac
  # The leading zeros are taken off and the length is checked before the shell reads the digits as a number, so a
  # number past its integer range does not wrap into the accepted range (PR #813 review round 2).
  digits="$EVAL_FAIL_EXIT_CODE"
  while [ "${digits#0}" != "$digits" ]; do digits="${digits#0}"; done
  if [ "${#digits}" -gt 3 ]; then
    die "--eval-fail-exit-code needs a number from 3 to 125 (0, 1 and 2 already mean a run, a failed phase and a wrong call), got '${EVAL_FAIL_EXIT_CODE}'"
  fi
  if [ "$((10#$EVAL_FAIL_EXIT_CODE))" -lt 3 ] || [ "$((10#$EVAL_FAIL_EXIT_CODE))" -gt 125 ]; then
    die "--eval-fail-exit-code needs a number from 3 to 125 (0, 1 and 2 already mean a run, a failed phase and a wrong call), got '${EVAL_FAIL_EXIT_CODE}'"
  fi
  EVAL_FAIL_EXIT_CODE="$((10#$EVAL_FAIL_EXIT_CODE))"
fi
if [ "${#positional[@]}" -eq 1 ]; then MODEL="${positional[0]}"; fi
if [ -z "$MODEL" ] && [ "$SETUP_ONLY" != 1 ] && [ "$CHECK_ONLY" != 1 ]; then
  die "<MODEL> is required, or use --check-only or --setup-only"
fi

# Process-wide RAM limit helpers and validation (issue #1488).
ram_format_gib() {
  awk -v b="$1" 'BEGIN { printf "%.2f GiB", b / 1073741824.0 }'
}
ram_calc_pct() {
  awk -v part="$1" -v total="$2" 'BEGIN { if (total > 0) printf "%.1f", (part * 100.0) / total; else printf "0.0" }'
}
parse_ram_size_bytes() {
  awk -v raw="$1" '
    BEGIN {
      s = raw
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
      if (s !~ /^[0-9]+(\.[0-9]+)?[[:space:]]*([Bb]|[Kk]([Ii]?[Bb])?|[Mm]([Ii]?[Bb])?|[Gg]([Ii]?[Bb])?|[Tt]([Ii]?[Bb])?)?$/) {
        exit 1
      }
      num = s
      sub(/[^0-9.].*$/, "", num)
      unit = substr(s, length(num) + 1)
      gsub(/^[[:space:]]+/, "", unit)
      u = tolower(unit)
      mult = 1
      if (u == "" || u == "b") mult = 1
      else if (u == "k" || u == "kib") mult = 1024
      else if (u == "kb") mult = 1000
      else if (u == "m" || u == "mib") mult = 1048576
      else if (u == "mb") mult = 1000000
      else if (u == "g" || u == "gib") mult = 1073741824
      else if (u == "gb") mult = 1000000000
      else if (u == "t" || u == "tib") mult = 1099511627776
      else if (u == "tb") mult = 1000000000000
      else exit 1
      val = num + 0.0
      if (val <= 0) exit 1
      bytes = int(val * mult)
      if (bytes <= 0) exit 1
      printf "%.0f\n", bytes
    }
  '
}
validate_ram_pct() {
  awk -v raw="$1" '
    BEGIN {
      s = raw
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
      if (s !~ /^[0-9]+(\.[0-9]+)?$/) exit 1
      v = s + 0.0
      if (v < 10.0 || v > 98.0) exit 1
      printf "%s\n", s
    }
  '
}
ram_read_meminfo() {
  RAM_HOST_TOTAL_BYTES=""
  RAM_HOST_AVAIL_BYTES=""
  RAM_HOST_SWAP_TOTAL_BYTES="0"
  [ -r "$RAM_PROC_MEMINFO" ] || return 1
  local line
  line="$(awk '
    /^MemTotal:/ { total = $2 * 1024 }
    /^MemAvailable:/ { avail = $2 * 1024 }
    /^SwapTotal:/ { swaptotal = $2 * 1024 }
    END {
      if (total > 0) printf "%.0f %.0f %.0f\n", total, (avail > 0 ? avail : 0), (swaptotal > 0 ? swaptotal : 0)
    }
  ' "$RAM_PROC_MEMINFO" 2>/dev/null || true)"
  [ -n "$line" ] || return 1
  read -r RAM_HOST_TOTAL_BYTES RAM_HOST_AVAIL_BYTES RAM_HOST_SWAP_TOTAL_BYTES <<< "$line"
  [ -n "$RAM_HOST_TOTAL_BYTES" ] && [ "$RAM_HOST_TOTAL_BYTES" != "0" ]
}
ram_cgroup_v2_ready() {
  [ -f "${RAM_CGROUP_ROOT}/cgroup.controllers" ] || return 1
  grep -qw memory "${RAM_CGROUP_ROOT}/cgroup.controllers" 2>/dev/null
}
ram_resolve_cgroup_rel() {
  [ -r "$RAM_PROC_CGROUP" ] || return 1
  local rel mount_root=""
  rel="$(awk -F'::' '$1 == "0" { print $2; exit }' "$RAM_PROC_CGROUP" 2>/dev/null || true)"
  [ -n "$rel" ] || return 1
  if [ -r "$RAM_PROC_MOUNTINFO" ]; then
    mount_root="$(awk -v mp="$RAM_CGROUP_ROOT" '
      {
        sep = 0
        for (i = 1; i <= NF; i++) {
          if ($i == "-") { sep = i; break }
        }
        if (sep > 0 && $(sep + 1) == "cgroup2" && $5 == mp) {
          print $4
          exit
        }
      }
    ' "$RAM_PROC_MOUNTINFO" 2>/dev/null || true)"
  fi
  if [ -n "$mount_root" ] && [ "$mount_root" != "/" ]; then
    if [ "$rel" = "$mount_root" ]; then
      rel="/"
    elif [ "${rel#"$mount_root"/}" != "$rel" ]; then
      rel="/${rel#"$mount_root"/}"
    fi
  fi
  echo "$rel"
}
ram_resolve_cgroup_dir() {
  local rel
  rel="$(ram_resolve_cgroup_rel)" || return 1
  rel="${rel#/}"
  if [ -n "$rel" ]; then
    echo "${RAM_CGROUP_ROOT}/${rel}"
  else
    echo "${RAM_CGROUP_ROOT}"
  fi
}
ram_systemd_major_version() {
  local out ver
  out="$(systemd-run --version 2>/dev/null | head -n 1 || true)"
  ver="$(awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { print $i; exit } }' <<< "$out")"
  echo "${ver:-0}"
}
ram_inspect_caller_cgroup() {
  RAM_TARGET_SLICE=""
  RAM_ESCAPE_MEMORY_DIR=""
  RAM_ESCAPE_MEMORY_MAX=""
  RAM_CARRY_CPU_QUOTA=""
  RAM_CARRY_TASKS_MAX=""
  RAM_CARRY_ALLOWED_CPUS=""
  local rel uid shared_prefix shared_dir cur_dir root dir raw
  rel="$(ram_resolve_cgroup_rel 2>/dev/null || true)"
  [ -n "$rel" ] || return 0
  uid="$(id -u 2>/dev/null || echo "")"
  shared_prefix="/"
  if [ -n "$uid" ] && [[ "$rel" =~ ^(.*/user@${uid}\.service/(.*/)*)([^/]+\.slice)(/.*)?$ ]]; then
    RAM_TARGET_SLICE="${BASH_REMATCH[3]}"
    shared_prefix="${BASH_REMATCH[1]}${BASH_REMATCH[3]}"
  elif [ -n "$uid" ] && [[ "$rel" =~ ^(.*/user-${uid}\.slice)(/.*)?$ ]]; then
    shared_prefix="${BASH_REMATCH[1]}"
  elif [[ "$rel" =~ ^(/user\.slice)(/.*)?$ ]]; then
    shared_prefix="/user.slice"
  fi
  root="${RAM_CGROUP_ROOT%/}"
  local rel_clean="${rel#/}" shared_clean="${shared_prefix#/}"
  cur_dir="${root}${rel_clean:+/$rel_clean}"
  shared_dir="${root}${shared_clean:+/$shared_clean}"
  dir="${cur_dir%/}"
  while [ "$dir" != "$shared_dir" ] && [ "$dir" != "$root" ]; do
    if [ -r "${dir}/memory.max" ]; then
      raw="$(tr -d '[:space:]' < "${dir}/memory.max" 2>/dev/null || true)"
      case "$raw" in
        "" | max | *[!0-9]*) ;;
        *)
          if [ -z "$RAM_ESCAPE_MEMORY_DIR" ]; then
            RAM_ESCAPE_MEMORY_DIR="$dir"
            RAM_ESCAPE_MEMORY_MAX="$raw"
          fi
          ;;
      esac
    fi
    if [ -r "${dir}/cpu.max" ]; then
      local q p pct
      read -r q p _ < "${dir}/cpu.max" 2>/dev/null || true
      case "$q" in
        "" | max | *[!0-9]*) ;;
        *)
          case "$p" in
            "" | 0 | *[!0-9]*) ;;
            *)
              pct="$(awk -v q="$q" -v p="$p" 'BEGIN { v = (q * 100.0) / p; printf "%.0f", (v == int(v) ? v : int(v) + 1) }')"
              if [ -n "$pct" ] && [ "$pct" -gt 0 ]; then
                if [ -z "$RAM_CARRY_CPU_QUOTA" ] || [ "$pct" -lt "$RAM_CARRY_CPU_QUOTA" ]; then
                  RAM_CARRY_CPU_QUOTA="$pct"
                fi
              fi
              ;;
          esac
          ;;
      esac
    fi
    if [ -r "${dir}/pids.max" ]; then
      raw="$(tr -d '[:space:]' < "${dir}/pids.max" 2>/dev/null || true)"
      case "$raw" in
        "" | max | *[!0-9]*) ;;
        *)
          if [ -z "$RAM_CARRY_TASKS_MAX" ] || awk -v a="$raw" -v b="$RAM_CARRY_TASKS_MAX" 'BEGIN { exit (a + 0 < b + 0) ? 0 : 1 }'; then
            RAM_CARRY_TASKS_MAX="$raw"
          fi
          ;;
      esac
    fi
    if [ -r "${dir}/cpuset.cpus" ] && [ -z "$RAM_CARRY_ALLOWED_CPUS" ]; then
      raw="$(tr -d '[:space:]' < "${dir}/cpuset.cpus" 2>/dev/null || true)"
      [ -n "$raw" ] && RAM_CARRY_ALLOWED_CPUS="$raw"
    fi
    case "$dir" in
      "${root}"/*) dir="${dir%/*}" ;;
      *) break ;;
    esac
  done
}
ram_build_systemd_props() {
  RAM_SYSTEMD_PROPS=()
  [ -n "$RAM_TARGET_SLICE" ] && RAM_SYSTEMD_PROPS+=("--slice=${RAM_TARGET_SLICE}")
  local swap_prop="MemorySwapMax=0"
  [ "$ALLOW_RAM_SWAP" = 1 ] && swap_prop="MemorySwapMax=infinity"
  RAM_SYSTEMD_PROPS+=(-p "MemoryMax=${RAM_LIMIT_BYTES}" -p "${swap_prop}")
  local sd_ver
  sd_ver="$(ram_systemd_major_version)"
  if [ "${sd_ver:-0}" -ge 253 ]; then
    RAM_SYSTEMD_PROPS+=(-p "OOMPolicy=continue")
  fi
  [ -n "$RAM_CARRY_CPU_QUOTA" ] && RAM_SYSTEMD_PROPS+=(-p "CPUQuota=${RAM_CARRY_CPU_QUOTA}%")
  [ -n "$RAM_CARRY_TASKS_MAX" ] && RAM_SYSTEMD_PROPS+=(-p "TasksMax=${RAM_CARRY_TASKS_MAX}")
  [ -n "$RAM_CARRY_ALLOWED_CPUS" ] && RAM_SYSTEMD_PROPS+=(-p "AllowedCPUs=${RAM_CARRY_ALLOWED_CPUS}")
}
ram_env_default_signal_args() {
  RAM_ENV_SIG_PREFIX=()
  if env --default-signal=INT,QUIT true > /dev/null 2>&1; then
    RAM_ENV_SIG_PREFIX=(env --default-signal=INT,QUIT)
  fi
}
ram_read_min_cgroup_memory_max() {
  local cur_dir="$1" root="$RAM_CGROUP_ROOT" smallest="" dir raw
  [ -n "$cur_dir" ] || return 0
  dir="${cur_dir%/}"
  root="${root%/}"
  while true; do
    if [ -r "${dir}/memory.max" ]; then
      raw="$(cat "${dir}/memory.max" 2>/dev/null | tr -d '[:space:]')"
      case "$raw" in
        "" | max | *[!0-9]*) ;;
        *)
          if [ -z "$smallest" ] || awk -v a="$raw" -v b="$smallest" 'BEGIN { exit (a + 0 < b + 0) ? 0 : 1 }'; then
            smallest="$raw"
          fi
          ;;
      esac
    fi
    [ "$dir" = "$root" ] && break
    case "$dir" in
      "${root}"/*) dir="${dir%/*}" ;;
      *) break ;;
    esac
  done
  [ -n "$smallest" ] && echo "$smallest"
}
ram_read_cgroup_swap_max() {
  local cur_dir="$1" root="$RAM_CGROUP_ROOT" found_any=0 min_val="" dir raw
  [ -n "$cur_dir" ] || return 0
  dir="${cur_dir%/}"
  root="${root%/}"
  while true; do
    if [ -r "${dir}/memory.swap.max" ]; then
      found_any=1
      raw="$(cat "${dir}/memory.swap.max" 2>/dev/null | tr -d '[:space:]')"
      case "$raw" in
        0) echo "0"; return 0 ;;
        max | "") ;;
        *[!0-9]*) ;;
        *)
          if [ -z "$min_val" ] || awk -v a="$raw" -v b="$min_val" 'BEGIN { exit (a + 0 < b + 0) ? 0 : 1 }'; then
            min_val="$raw"
          fi
          ;;
      esac
    fi
    [ "$dir" = "$root" ] && break
    case "$dir" in
      "${root}"/*) dir="${dir%/*}" ;;
      *) break ;;
    esac
  done
  if [ -n "$min_val" ]; then
    echo "$min_val"
  elif [ "$found_any" = 1 ]; then
    echo "max"
  fi
}
ram_read_cgroup_oom_kills() {
  local cg_dir="${1:-$RAM_ACTIVE_CGROUP_DIR}"
  [ -n "$cg_dir" ] && [ -r "${cg_dir}/memory.events" ] || return 1
  awk '
    $1 == "oom_kill" { ok += $2; seen = 1 }
    $1 == "oom_group_kill" { ok += $2; seen = 1 }
    END { if (seen) printf "%.0f\n", ok; else exit 1 }
  ' "${cg_dir}/memory.events" 2>/dev/null
}
ram_ensure_user_bus() {
  local uid
  uid="$(id -u 2>/dev/null || true)"
  [ -n "$uid" ] || return 0
  if [ -z "${XDG_RUNTIME_DIR:-}" ] && [ -S "/run/user/${uid}/bus" ]; then
    export XDG_RUNTIME_DIR="/run/user/${uid}"
  fi
  if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] && [ -n "${XDG_RUNTIME_DIR:-}" ] && [ -S "${XDG_RUNTIME_DIR}/bus" ]; then
    export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
  fi
}
ram_print_cgroup_required_error() {
  local reason="$1"
  cat >&2 <<EOF
ERROR: Linux cgroup v2 process-wide RAM limiting is required by ablator, but could not be enabled (issue #1488).
  detail: ${reason}
  how to verify and enable cgroup v2 + user memory delegation:
    1. Check unified cgroup v2: stat -fc %T /sys/fs/cgroup   (must output: cgroup2fs)
    2. Check memory controller: grep -w memory /sys/fs/cgroup/cgroup.controllers
    3. Ensure systemd is installed and user memory delegation is enabled:
       /etc/systemd/system/user@.service.d/delegate.conf:
         [Service]
         Delegate=cpu cpuset io memory pids
       then run: sudo systemctl daemon-reload && loginctl enable-linger "\$USER"
    4. Test: systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 -- true
  temporary opt-out (disables RAM limit protection): pass --no-ram-limit (or set ABULATOR_NO_RAM_LIMIT=1).
EOF
}
ram_print_oom_guidance() {
  local phase="$1" exit_code="$2"
  local eff_total="${RAM_EFFECTIVE_TOTAL_BYTES:-$RAM_HOST_TOTAL_BYTES}"
  local limit_gib total_gib limit_pct
  limit_gib="$(ram_format_gib "${RAM_LIMIT_BYTES:-0}")"
  total_gib="$(ram_format_gib "${eff_total:-0}")"
  limit_pct="$(ram_calc_pct "${RAM_LIMIT_BYTES:-0}" "${eff_total:-1}")"
  echo "ERROR: phase '${phase}' was stopped by the cgroup v2 RAM limit (exit ${exit_code}, MemoryMax=${limit_gib}; issue #1488)." >&2
  echo "  detected RAM: total=${total_gib}; active RAM limit=${limit_pct}% (${limit_gib}); limit was NOT automatically raised." >&2
  echo "  to resume after verifying free host RAM, override the RAM limit explicitly:" >&2
  local suggested=0 cand q_model q_dir
  q_model="$(printf '%q' "${MODEL:-<MODEL>}")"
  q_dir="$(printf '%q' "${RUN_DIR:-<dir>}")"
  for cand in 85 90 95 98; do
    if awk -v c="$cand" -v cur="$limit_pct" 'BEGIN { exit (c > cur + 0.5) ? 0 : 1 }'; then
      echo "    ./run.sh ${q_model} --ram-limit-pct ${cand} --from ${phase} --run-dir ${q_dir}" >&2
      suggested=1
    fi
  done
  if [ "$suggested" = 0 ]; then
    echo "    ./run.sh ${q_model} --allow-disk-offload --from ${phase} --run-dir ${q_dir}" >&2
  else
    echo "    ./run.sh ${q_model} --ram-limit <SIZE> --from ${phase} --run-dir ${q_dir}" >&2
    echo "  (if required RAM exceeds total host RAM, pass --allow-disk-offload or reduce memory usage)" >&2
  fi
}
ram_verify_active_cgroup() {
  local expected_bytes="$1" allow_swap="$2"
  local cg_dir applied_max swap_max
  cg_dir="$(ram_resolve_cgroup_dir)" || {
    RAM_VERIFY_ERROR="could not resolve cgroup v2 directory from ${RAM_PROC_CGROUP}"
    return 1
  }
  applied_max="$(ram_read_min_cgroup_memory_max "$cg_dir")"
  if [ -z "$applied_max" ]; then
    RAM_VERIFY_ERROR="cgroup v2 memory.max is still 'max' inside ${cg_dir} (systemd user memory delegation is not active)"
    return 1
  fi
  # Allow up to one 4 KiB page rounding upward by the kernel on non-page-aligned limits.
  if ! awk -v a="$applied_max" -v e="$expected_bytes" 'BEGIN { exit (a + 0 <= e + 4096) ? 0 : 1 }'; then
    RAM_VERIFY_ERROR="cgroup v2 memory.max (${applied_max} B) exceeds requested limit (${expected_bytes} B) inside ${cg_dir}"
    return 1
  fi
  if [ "$allow_swap" != 1 ]; then
    swap_max="$(ram_read_cgroup_swap_max "$cg_dir")"
    if [ -n "$swap_max" ] && [ "$swap_max" != "0" ]; then
      RAM_VERIFY_ERROR="cgroup v2 memory.swap.max is '${swap_max}' instead of '0' inside ${cg_dir}"
      return 1
    fi
    if [ -z "$swap_max" ] && awk -v s="${RAM_HOST_SWAP_TOTAL_BYTES:-0}" 'BEGIN { exit (s + 0 > 0) ? 0 : 1 }'; then
      RAM_VERIFY_ERROR="cgroup v2 memory.swap.max is unavailable inside ${cg_dir} while host swap is active (SwapTotal=$(ram_format_gib "$RAM_HOST_SWAP_TOTAL_BYTES")); enable kernel swap accounting or pass --allow-ram-swap"
      return 1
    fi
  fi
  RAM_ACTIVE_CGROUP_DIR="$cg_dir"
  return 0
}
ram_probe_cgroup_v2() {
  RAM_PROBE_ERROR=""
  if ! ram_cgroup_v2_ready; then
    RAM_PROBE_ERROR="cgroup v2 unified hierarchy with memory controller is not mounted at ${RAM_CGROUP_ROOT}"
    return 1
  fi
  if [ -n "$RAM_ESCAPE_MEMORY_DIR" ]; then
    RAM_PROBE_ERROR="caller cgroup ${RAM_ESCAPE_MEMORY_DIR} enforces memory.max=${RAM_ESCAPE_MEMORY_MAX} B (target is ${RAM_LIMIT_BYTES} B); systemd-run --user --scope would create a sibling scope outside it and escape its aggregate memory limit. Run inside a systemd .slice, pass --ram-limit ${RAM_ESCAPE_MEMORY_MAX}B to adopt the outer limit in-place (when it sets MemorySwapMax=0), or pass --no-ram-limit"
    return 1
  fi
  ram_ensure_user_bus
  if ! command -v systemd-run > /dev/null 2>&1; then
    RAM_PROBE_ERROR="'systemd-run' is not available on PATH"
    return 1
  fi
  ram_build_systemd_props
  local probe_out="" probe_rc=0
  probe_out="$(systemd-run --user --scope --quiet --collect \
    "${RAM_SYSTEMD_PROPS[@]}" -- \
    bash -c '
      cg_root="$1"; proc_cg="${ABULATOR_PROC_CGROUP:-$2}"; proc_mi="$3"; expect_b="$4"; allow_sw="$5"; swap_tot="$6"
      rel="$(awk -F"::" "\$1 == \"0\" { print \$2; exit }" "$proc_cg" 2>/dev/null || true)"
      [ -n "$rel" ] || { echo "could not read cgroup v2 path from $proc_cg"; exit 1; }
      if [ -r "$proc_mi" ]; then
        mroot="$(awk -v mp="$cg_root" "{ sep=0; for(i=1;i<=NF;i++) if(\$i==\"-\"){sep=i;break}; if(sep>0 && \$(sep+1)==\"cgroup2\" && \$5==mp){print \$4; exit} }" "$proc_mi" 2>/dev/null || true)"
        if [ -n "$mroot" ] && [ "$mroot" != "/" ]; then
          if [ "$rel" = "$mroot" ]; then rel="/"
          elif [ "${rel#"$mroot"/}" != "$rel" ]; then rel="/${rel#"$mroot"/}"; fi
        fi
      fi
      rel="${rel#/}"
      dir="${cg_root}${rel:+/$rel}"
      root="${cg_root%/}"; d="${dir%/}"; sm=""
      while true; do
        if [ -r "$d/memory.max" ]; then
          v="$(tr -d "[:space:]" < "$d/memory.max" 2>/dev/null || true)"
          case "$v" in ""|max|*[!0-9]*) ;; *) if [ -z "$sm" ] || awk -v a="$v" -v b="$sm" "BEGIN{exit (a+0<b+0)?0:1}"; then sm="$v"; fi ;; esac
        fi
        [ "$d" = "$root" ] && break
        case "$d" in "$root"/*) d="${d%/*}" ;; *) break ;; esac
      done
      if [ -z "$sm" ]; then echo "memory.max is still max inside $dir (user memory controller delegation missing)"; exit 1; fi
      if ! awk -v a="$sm" -v e="$expect_b" "BEGIN{exit (a+0<=e+4096)?0:1}"; then
        echo "memory.max ($sm) exceeds requested limit ($expect_b) inside $dir"; exit 1
      fi
      if [ "$allow_sw" != 1 ]; then
        d="${dir%/}"; sw=""
        while true; do
          if [ -r "$d/memory.swap.max" ]; then
            v="$(tr -d "[:space:]" < "$d/memory.swap.max" 2>/dev/null || true)"
            if [ "$v" = 0 ]; then sw="0"; break; elif [ -z "$sw" ]; then sw="$v"; fi
          fi
          [ "$d" = "$root" ] && break
          case "$d" in "$root"/*) d="${d%/*}" ;; *) break ;; esac
        done
        if [ -n "$sw" ] && [ "$sw" != 0 ]; then echo "memory.swap.max is $sw instead of 0 inside $dir"; exit 1; fi
        if [ -z "$sw" ] && awk -v s="$swap_tot" "BEGIN{exit (s+0>0)?0:1}"; then
          echo "memory.swap.max is unavailable inside $dir while host swap is active"; exit 1
        fi
      fi
    ' _ "$RAM_CGROUP_ROOT" "$RAM_PROC_CGROUP" "$RAM_PROC_MOUNTINFO" "$RAM_LIMIT_BYTES" "$ALLOW_RAM_SWAP" "$RAM_HOST_SWAP_TOTAL_BYTES" 2>&1)" || probe_rc=$?
  if [ "$probe_rc" != 0 ]; then
    RAM_PROBE_ERROR="systemd-run --user --scope check failed: ${probe_out:-exit ${probe_rc}}"
    return 1
  fi
  return 0
}

# Validate RAM limit CLI options and environment variables fail-fast (exit 2, issue #1488).
case "${ABULATOR_NO_RAM_LIMIT:-}" in
  "" | 0 | 1) ;;
  *) die "ABULATOR_NO_RAM_LIMIT must be 0 or 1, got '${ABULATOR_NO_RAM_LIMIT}'" ;;
esac
case "${ABULATOR_ALLOW_RAM_SWAP:-}" in
  "" | 0 | 1) ;;
  *) die "ABULATOR_ALLOW_RAM_SWAP must be 0 or 1, got '${ABULATOR_ALLOW_RAM_SWAP}'" ;;
esac
if [ "$RAM_LIMIT_PCT_CLI_GIVEN" = 1 ] && [ "$RAM_LIMIT_ABS_CLI_GIVEN" = 1 ]; then
  die "--ram-limit-pct and --ram-limit are mutually exclusive; specify only one (issue #1488)"
fi
if [ "$NO_RAM_LIMIT_CLI" = 1 ] && { [ "$RAM_LIMIT_PCT_CLI_GIVEN" = 1 ] || [ "$RAM_LIMIT_ABS_CLI_GIVEN" = 1 ]; }; then
  die "--no-ram-limit cannot be combined with --ram-limit-pct or --ram-limit (issue #1488)"
fi
if [ "$NO_RAM_LIMIT_CLI" = 1 ] && [ "$ALLOW_RAM_SWAP_CLI" = 1 ]; then
  die "--no-ram-limit cannot be combined with --allow-ram-swap (issue #1488)"
fi
if [ "$NO_RAM_LIMIT_CLI" = 1 ]; then
  RAM_LIMIT_ENABLED=0
  RAM_LIMIT_MODE="disabled"
  RAM_LIMIT_SOURCE="--no-ram-limit"
elif [ "$RAM_LIMIT_PCT_CLI_GIVEN" = 1 ]; then
  RAM_LIMIT_ENABLED=1
  RAM_LIMIT_MODE="pct"
  RAM_LIMIT_PCT_VAL="$RAM_LIMIT_PCT_CLI"
elif [ "$RAM_LIMIT_ABS_CLI_GIVEN" = 1 ]; then
  RAM_LIMIT_ENABLED=1
  RAM_LIMIT_MODE="abs"
  RAM_LIMIT_ABS_VAL="$RAM_LIMIT_ABS_CLI"
else
  _env_ram_pct="${ABULATOR_RAM_LIMIT_PCT:-}"
  _env_ram_abs="${ABULATOR_RAM_LIMIT:-}"
  _env_no_ram="${ABULATOR_NO_RAM_LIMIT:-}"
  if [ "$_env_no_ram" = 1 ]; then
    if [ -n "$_env_ram_pct" ] || [ -n "$_env_ram_abs" ]; then
      die "ABULATOR_NO_RAM_LIMIT=1 cannot be combined with ABULATOR_RAM_LIMIT_PCT or ABULATOR_RAM_LIMIT (issue #1488)"
    fi
    RAM_LIMIT_ENABLED=0
    RAM_LIMIT_MODE="disabled"
    RAM_LIMIT_SOURCE="ABULATOR_NO_RAM_LIMIT=1"
  elif [ -n "$_env_ram_pct" ] && [ -n "$_env_ram_abs" ]; then
    die "ABULATOR_RAM_LIMIT_PCT and ABULATOR_RAM_LIMIT are mutually exclusive; specify only one (issue #1488)"
  elif [ -n "$_env_ram_pct" ]; then
    RAM_LIMIT_ENABLED=1
    RAM_LIMIT_MODE="pct"
    RAM_LIMIT_PCT_VAL="$_env_ram_pct"
  elif [ -n "$_env_ram_abs" ]; then
    RAM_LIMIT_ENABLED=1
    RAM_LIMIT_MODE="abs"
    RAM_LIMIT_ABS_VAL="$_env_ram_abs"
  else
    RAM_LIMIT_ENABLED=1
    RAM_LIMIT_MODE="default"
    RAM_LIMIT_PCT_VAL="$RAM_LIMIT_DEFAULT_PCT"
  fi
fi
if [ "$RAM_LIMIT_ENABLED" = 0 ]; then
  ALLOW_RAM_SWAP=0
elif [ "$ALLOW_RAM_SWAP_CLI" = 1 ] || [ "${ABULATOR_ALLOW_RAM_SWAP:-}" = 1 ]; then
  ALLOW_RAM_SWAP=1
else
  ALLOW_RAM_SWAP=0
fi
if [ "$RAM_LIMIT_ENABLED" = 1 ]; then
  if [ "$RAM_LIMIT_MODE" = "pct" ] || [ "$RAM_LIMIT_MODE" = "default" ]; then
    _norm_pct="$(validate_ram_pct "$RAM_LIMIT_PCT_VAL")" \
      || die "--ram-limit-pct must be a number between 10 and 98 (inclusive), got '${RAM_LIMIT_PCT_VAL}' (issue #1488)"
    RAM_LIMIT_PCT_VAL="$_norm_pct"
    RAM_LIMIT_SOURCE="${RAM_LIMIT_MODE}:${RAM_LIMIT_PCT_VAL}%"
  elif [ "$RAM_LIMIT_MODE" = "abs" ]; then
    _req_abs_bytes="$(parse_ram_size_bytes "$RAM_LIMIT_ABS_VAL")" \
      || die "--ram-limit must be a positive memory size (e.g. 40G, 55GiB, 4096MiB), got '${RAM_LIMIT_ABS_VAL}' (issue #1488)"
    if awk -v b="$_req_abs_bytes" 'BEGIN { exit (b + 0 < 1048576) ? 0 : 1 }'; then
      die "--ram-limit must be at least 1MiB, got '${RAM_LIMIT_ABS_VAL}' (issue #1488)"
    fi
    RAM_LIMIT_REQ_ABS_BYTES="$_req_abs_bytes"
    RAM_LIMIT_SOURCE="abs:${RAM_LIMIT_ABS_VAL}"
  fi
fi

# --only names a set, so it cannot be combined with a range (issue #102).
if [ -n "$ONLY" ] && { [ -n "$UNTIL" ] || [ -n "$FROM" ]; }; then
  die "--only cannot be combined with --until or --from"
fi

# An edit item named both as a run.sh option and in --edit-args has two values, and neither is the one the call
# meant over the other (issue #1348).
for key in "${!EDIT_GIVEN[@]}"; do
  if extra_names_flag edit "--${key}"; then
    die "--${key} is named both as a run.sh option and in --edit-args; name it once"
  fi
done
if [ "$EDIT_BISECT_FLOOR_FIRST_GIVEN" = 1 ] && extra_names_flag edit --bisect-floor-first; then
  die "--bisect-floor-first is named both as a run.sh option and in --edit-args; name it once"
fi
# --base-reading goes to edit and eval, so naming it in --edit-args or --eval-args as well gives that phase two
# values (PR #1351 agy review round 2, issue #1390).
if [ -n "$BASE_READING" ] && extra_names_flag edit --base-reading; then
  die "--base-reading is named both as a run.sh option and in --edit-args; name it once"
fi
if [ -n "$BASE_READING" ] && extra_names_flag eval --base-reading; then
  die "--base-reading is named both as a run.sh option and in --eval-args; name it once"
fi
for key in boundary-rays layer-gradient-steps; do
  value="${EDIT_GIVEN[$key]:-}"
  if [ -n "$value" ]; then
    case "$value" in
      *[!0-9]*) die "--${key} needs a whole number (0 turns it off), got '${value}'" ;;
    esac
  fi
done

# Fail-fast multi-mode conflict checks before environment check, setup, or any phase runs (issue #1454).
if [ "$THINKING_MODES_GIVEN" = 1 ] && [ "$REASONING_EFFORTS_GIVEN" = 1 ]; then
  die "--thinking-modes and --reasoning-efforts cannot be combined (issues #621, #916, #1450, #1454)"
fi
if [ "$THINKING_MODES_GIVEN" = 1 ] && [ "$REASONING_EFFORT_GIVEN" = 1 ]; then
  die "--thinking-modes and --reasoning-effort cannot be combined (issues #621, #1450, #1454)"
fi
if [ "$REASONING_EFFORTS_GIVEN" = 1 ] && [ "$REASONING_EFFORT_GIVEN" = 1 ]; then
  die "--reasoning-effort and --reasoning-efforts cannot be combined (issues #621, #1454)"
fi
if [ "$SINGLE_MODE" = 1 ] && { [ "$THINKING_MODES_GIVEN" = 1 ] || [ "$REASONING_EFFORTS_GIVEN" = 1 ]; }; then
  die "--single-mode cannot be combined with --thinking-modes or --reasoning-efforts (issues #1451, #1454)"
fi
if [ "$SINGLE_MODE" = 1 ] && [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ]; then
  die "--thinking-on-max-new-tokens cannot be combined with --single-mode (issues #1451, #1454)"
fi
if [ "$REASONING_EFFORTS_GIVEN" = 1 ] && [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ]; then
  die "--thinking-on-max-new-tokens cannot be combined with --reasoning-efforts; use --max-new-tokens-by-effort instead (issues #621, #1450, #1454)"
fi
if [ "$REASONING_EFFORT_GIVEN" = 1 ] && [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ]; then
  die "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450, #1454)"
fi
if [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ]; then
  case "$THINKING_ON_MAX_NEW_TOKENS" in
    "" | *[!0-9]*) die "--thinking-on-max-new-tokens must be a positive integer, got '${THINKING_ON_MAX_NEW_TOKENS}'" ;;
  esac
  _tm_digits="$THINKING_ON_MAX_NEW_TOKENS"
  while [ "${_tm_digits#0}" != "$_tm_digits" ]; do _tm_digits="${_tm_digits#0}"; done
  if [ -z "$_tm_digits" ]; then
    die "--thinking-on-max-new-tokens must be >= 1, got '${THINKING_ON_MAX_NEW_TOKENS}'"
  fi
fi
for _mm_phase in extract edit eval; do
  if [ "$THINKING_MODES_GIVEN" = 1 ]; then
    extra_names_flag "$_mm_phase" --thinking-modes \
      && die "--thinking-modes is named both as a run.sh option and in --${_mm_phase}-args; name it once"
    if extra_names_flag "$_mm_phase" --thinking-mode || extra_names_flag "$_mm_phase" --reasoning-efforts \
        || extra_names_flag "$_mm_phase" --reasoning-effort || extra_names_flag "$_mm_phase" --single-mode; then
      die "--thinking-modes conflicts with a mode flag in --${_mm_phase}-args"
    fi
  fi
  if [ "$REASONING_EFFORTS_GIVEN" = 1 ]; then
    extra_names_flag "$_mm_phase" --reasoning-efforts \
      && die "--reasoning-efforts is named both as a run.sh option and in --${_mm_phase}-args; name it once"
    if extra_names_flag "$_mm_phase" --thinking-modes || extra_names_flag "$_mm_phase" --thinking-mode \
        || extra_names_flag "$_mm_phase" --reasoning-effort \
        || extra_names_flag "$_mm_phase" --single-mode || extra_names_flag "$_mm_phase" --thinking-on-max-new-tokens; then
      die "--reasoning-efforts conflicts with a mode/budget flag in --${_mm_phase}-args"
    fi
  fi
  if [ "$SINGLE_MODE" = 1 ]; then
    if extra_names_flag "$_mm_phase" --thinking-modes || extra_names_flag "$_mm_phase" --thinking-mode \
        || extra_names_flag "$_mm_phase" --reasoning-efforts \
        || extra_names_flag "$_mm_phase" --thinking-on-max-new-tokens; then
      die "--single-mode conflicts with a multi-mode flag in --${_mm_phase}-args"
    fi
  fi
  if [ "$REASONING_EFFORT_GIVEN" = 1 ]; then
    if extra_names_flag "$_mm_phase" --thinking-modes || extra_names_flag "$_mm_phase" --thinking-mode \
        || extra_names_flag "$_mm_phase" --reasoning-efforts \
        || extra_names_flag "$_mm_phase" --thinking-on-max-new-tokens; then
      die "--reasoning-effort conflicts with a multi-mode flag in --${_mm_phase}-args"
    fi
  fi
  if [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] && extra_names_flag "$_mm_phase" --max-new-tokens-by-effort; then
    die "--max-new-tokens-by-effort is named both as a run.sh option and in --${_mm_phase}-args; name it once"
  fi
  if [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] && extra_names_flag "$_mm_phase" --thinking-on-max-new-tokens; then
    die "--thinking-on-max-new-tokens is named both as a run.sh option and in --${_mm_phase}-args; name it once"
  fi
done
for _mm_phase in edit eval; do
  if [ "$SINGLE_MODE" = 1 ] && extra_names_flag "$_mm_phase" --single-mode; then
    die "--single-mode is named both as a run.sh option and in --${_mm_phase}-args; name it once"
  fi
done
for _mm_phase in provenance extract edit eval; do
  if [ "$REASONING_EFFORT_GIVEN" = 1 ] && extra_names_flag "$_mm_phase" --reasoning-effort; then
    die "--reasoning-effort is named both as a run.sh option and in --${_mm_phase}-args; name it once"
  fi
  if [ "$CHAT_TEMPLATE_KWARGS_GIVEN" = 1 ] && extra_names_flag "$_mm_phase" --chat-template-kwargs; then
    die "--chat-template-kwargs is named both as a run.sh option and in --${_mm_phase}-args; name it once"
  fi
done

SELECTED=()
if [ -n "$ONLY" ]; then
  wanted=()
  IFS=, read -r -a raw <<< "$ONLY"
  for item in "${raw[@]}"; do
    resolved="$(resolve_phase "$item")" || die "--only: unknown phase '$item'"
    wanted+=("$resolved")
  done
  # The order the caller typed is not the pipeline order, so the run is reordered into it.
  for phase in "${PHASES[@]}"; do
    for item in "${wanted[@]}"; do
      if [ "$item" = "$phase" ]; then SELECTED+=("$phase"); break; fi
    done
  done
else
  start=0
  end=$((${#PHASES[@]} - 1))
  [ -n "$FROM" ] && start="$(phase_index "$FROM")"
  [ -n "$UNTIL" ] && end="$(phase_index "$UNTIL")"
  [ "$start" -le "$end" ] || die "--from names a phase after --until"
  for i in $(seq "$start" "$end"); do SELECTED+=("${PHASES[$i]}"); done
fi

if [ "$NO_PUBLISH" = 1 ]; then
  if [ -n "$ONLY" ]; then
    for phase in "${SELECTED[@]}"; do
      [ "$phase" = publish ] && die "--no-publish cannot be combined with --only publish"
    done
  fi
  filtered=()
  for phase in "${SELECTED[@]}"; do
    [ "$phase" = publish ] || filtered+=("$phase")
  done
  SELECTED=("${filtered[@]}")
fi

generate_default_run_dir() {
  local model_name ts rand5 candidate attempt
  model_name="$(basename -- "$1")"
  ts="$(date +%Y%m%d-%H%M)"
  for attempt in $(seq 1 100); do
    if [ -r /dev/urandom ] && command -v od > /dev/null 2>&1; then
      rand5="$(od -An -N4 -tu4 /dev/urandom 2>/dev/null | awk '{ printf "%05d", ($1 % 100000) }')"
    else
      rand5="$(printf '%05d' $(( (RANDOM * 32768 + RANDOM) % 100000 )))"
    fi
    candidate="runs/${model_name}/${ts}-${rand5}"
    if [ ! -e "$REPO_DIR/$candidate" ]; then
      echo "$candidate"
      return 0
    fi
  done
  echo "runs/${model_name}/${ts}-$(printf '%05d' $(( (RANDOM * 32768 + RANDOM) % 100000 )))"
}

if [ -z "$RUN_DIR" ] && [ -n "$MODEL" ]; then RUN_DIR="$(generate_default_run_dir "$MODEL")"; fi
# The phases are executed from the repository root, so a relative run dir has to name the same path here as
# there (issue #102, PR #104 review round 1).
if [ -n "$RUN_DIR" ] && [ "${RUN_DIR:0:1}" != "/" ]; then RUN_DIR="$REPO_DIR/$RUN_DIR"; fi
if [ "$OUT_GIVEN" = 0 ] && [ -n "$RUN_DIR" ]; then OUT="${RUN_DIR}/reports"; fi

# RAM detection and cgroup v2 hard limit enforcement at run.sh startup (issue #1488).
if [ "$RAM_LIMIT_ENABLED" = 1 ]; then
  if [ "${ABULATOR_RAM_LIMIT_WRAPPED:-}" = 1 ] \
      && [ "${ABULATOR_RAM_LIMIT_WRAP_PPID:-}" = "$PPID" ] \
      && [ -n "${ABULATOR_RAM_LIMIT_BYTES:-}" ]; then
    RAM_IS_WRAPPED=1
    RAM_HOST_TOTAL_BYTES="${ABULATOR_RAM_TOTAL_BYTES:-}"
    RAM_EFFECTIVE_TOTAL_BYTES="${ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES:-$RAM_HOST_TOTAL_BYTES}"
    RAM_PARENT_CGROUP_MAX_BYTES="${ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES:-}"
    RAM_LIMIT_BYTES="${ABULATOR_RAM_LIMIT_BYTES}"
    RAM_LIMIT_CLAMPED_BY_PARENT="${ABULATOR_RAM_CLAMPED_BY_PARENT:-0}"
    RAM_LIMIT_SOURCE="${ABULATOR_RAM_LIMIT_SOURCE:-$RAM_LIMIT_SOURCE}"
    if ram_read_meminfo; then
      # Refresh live MemAvailable & SwapTotal while keeping pre-wrap MemTotal.
      [ -n "${ABULATOR_RAM_TOTAL_BYTES:-}" ] && RAM_HOST_TOTAL_BYTES="${ABULATOR_RAM_TOTAL_BYTES}"
    fi
    RAM_VERIFY_ERROR=""
    if ! ram_verify_active_cgroup "$RAM_LIMIT_BYTES" "$ALLOW_RAM_SWAP"; then
      if [ -n "${ABULATOR_RAM_WRAP_MARKER:-}" ] && [ -w "${ABULATOR_RAM_WRAP_MARKER}" ]; then
        printf 'verify_failed\n' > "${ABULATOR_RAM_WRAP_MARKER}" 2>/dev/null || true
      fi
      ram_print_cgroup_required_error "${RAM_VERIFY_ERROR:-could not verify cgroup v2 memory.max after wrap}"
      exit 1
    fi
    if [ -n "${ABULATOR_RAM_WRAP_MARKER:-}" ] && [ -w "${ABULATOR_RAM_WRAP_MARKER}" ]; then
      printf 'started\n' > "${ABULATOR_RAM_WRAP_MARKER}" 2>/dev/null || true
    fi
  else
    if ! ram_read_meminfo; then
      ram_print_cgroup_required_error "could not read MemTotal from ${RAM_PROC_MEMINFO} (Linux /proc/meminfo is required)"
      exit 1
    fi
    _cur_cg_dir=""
    if ram_cgroup_v2_ready; then
      _cur_cg_dir="$(ram_resolve_cgroup_dir 2>/dev/null || true)"
      if [ -n "$_cur_cg_dir" ]; then
        RAM_PARENT_CGROUP_MAX_BYTES="$(ram_read_min_cgroup_memory_max "$_cur_cg_dir")"
      fi
    fi
    RAM_EFFECTIVE_TOTAL_BYTES="$RAM_HOST_TOTAL_BYTES"
    if [ -n "$RAM_PARENT_CGROUP_MAX_BYTES" ] \
        && awk -v p="$RAM_PARENT_CGROUP_MAX_BYTES" -v h="$RAM_HOST_TOTAL_BYTES" 'BEGIN { exit (p + 0 > 0 && p + 0 < h + 0) ? 0 : 1 }'; then
      RAM_EFFECTIVE_TOTAL_BYTES="$RAM_PARENT_CGROUP_MAX_BYTES"
    fi
    if [ "$RAM_LIMIT_MODE" = "abs" ]; then
      if awk -v req="$RAM_LIMIT_REQ_ABS_BYTES" -v host="$RAM_HOST_TOTAL_BYTES" 'BEGIN { exit (req + 0 > host + 0) ? 0 : 1 }'; then
        die "--ram-limit ${RAM_LIMIT_ABS_VAL} ($(ram_format_gib "$RAM_LIMIT_REQ_ABS_BYTES")) exceeds host MemTotal ($(ram_format_gib "$RAM_HOST_TOTAL_BYTES")) (issue #1488)"
      fi
      if [ -n "$RAM_PARENT_CGROUP_MAX_BYTES" ] \
          && awk -v req="$RAM_LIMIT_REQ_ABS_BYTES" -v p="$RAM_PARENT_CGROUP_MAX_BYTES" 'BEGIN { exit (req + 0 > p + 0) ? 0 : 1 }'; then
        RAM_LIMIT_BYTES="$(awk -v b="$RAM_PARENT_CGROUP_MAX_BYTES" 'BEGIN { v = int(b / 4096) * 4096; printf "%.0f\n", (v > 0 ? v : b) }')"
        RAM_LIMIT_CLAMPED_BY_PARENT=1
      else
        RAM_LIMIT_BYTES="$(awk -v b="$RAM_LIMIT_REQ_ABS_BYTES" 'BEGIN { v = int(b / 4096) * 4096; printf "%.0f\n", (v > 0 ? v : b) }')"
      fi
    else
      RAM_LIMIT_BYTES="$(awk -v tot="$RAM_EFFECTIVE_TOTAL_BYTES" -v pct="$RAM_LIMIT_PCT_VAL" 'BEGIN { b = int((tot * pct / 100.0) / 4096.0) * 4096; printf "%.0f\n", (b > 0 ? b : 4096) }')"
    fi

    # If the caller's existing cgroup v2 hierarchy ALREADY enforces memory.max <= target and swap=0 (e.g. an outer
    # systemd-run scope/service or container cgroup matching --ram-limit), stay in-place instead of moving to a
    # sibling scope (Codex P1, Claude P1 #2). Always preserve the requested limit (e.g. 85% of parent cgroup,
    # reserving 15% headroom; Codex R4 P1).
    if ram_cgroup_v2_ready && ram_verify_active_cgroup "$RAM_LIMIT_BYTES" "$ALLOW_RAM_SWAP"; then
      RAM_IN_PLACE=1
    else
      RAM_ACTIVE_CGROUP_DIR=""
      if ram_cgroup_v2_ready; then
        ram_inspect_caller_cgroup
      fi
    fi

    # Real runs (non-check-only, non-dry-run) re-execute inside a cgroup v2 scope under systemd-run --user --scope
    # when not already enforced in-place, keeping a thin parent supervisor in the original cgroup so SIGTERM/SIGINT
    # propagate cleanly even from a systemd service (issue #1488).
    if [ "$RAM_IN_PLACE" != 1 ] && [ "$CHECK_ONLY" != 1 ] && [ "$DRY_RUN" != 1 ]; then
      if ! ram_cgroup_v2_ready; then
        ram_print_cgroup_required_error "cgroup v2 unified hierarchy with memory controller is not available at ${RAM_CGROUP_ROOT}"
        exit 1
      fi
      if [ -n "$RAM_ESCAPE_MEMORY_DIR" ]; then
        ram_print_cgroup_required_error "caller cgroup ${RAM_ESCAPE_MEMORY_DIR} enforces memory.max=${RAM_ESCAPE_MEMORY_MAX} B (target is ${RAM_LIMIT_BYTES} B); systemd-run --user --scope would create a sibling scope outside it and escape its aggregate memory limit. Run inside a systemd .slice, pass --ram-limit ${RAM_ESCAPE_MEMORY_MAX}B to adopt the outer limit in-place (when it sets MemorySwapMax=0), or pass --no-ram-limit"
        exit 1
      fi
      ram_ensure_user_bus
      if ! command -v systemd-run > /dev/null 2>&1; then
        ram_print_cgroup_required_error "'systemd-run' is not installed or not on PATH"
        exit 1
      fi
      ram_build_systemd_props
      ram_env_default_signal_args
      _ram_scope_unit="ablator-ram-$$-$(date +%s 2>/dev/null || echo 0)-${RANDOM}.scope"
      _ram_wrap_marker="$(mktemp)" || die "could not create temporary status file for RAM limit wrapper"
      _ram_child_pid=""
      _ram_parent_signal=""
      _ram_parent_cleanup() {
        rm -f "${_ram_wrap_marker:-}"
      }
      _ram_parent_forward() {
        local sig="$1"
        _ram_parent_signal="$sig"
        # Forward every signal (including repeated Ctrl-C, SIGHUP, SIGQUIT) to the wrapped inner run.sh without
        # disarming the trap, and only fall back to systemctl kill when inner run.sh is no longer alive so Python
        # does not receive duplicate SIGINTs (Claude R2 P2 #2 & #3).
        if [ -n "$_ram_child_pid" ] && kill -0 "$_ram_child_pid" 2>/dev/null; then
          kill -"$sig" "$_ram_child_pid" 2>/dev/null || true
        elif command -v systemctl > /dev/null 2>&1; then
          systemctl --user kill --kill-who=all -s "$sig" "$_ram_scope_unit" 2>/dev/null || true
        fi
      }
      trap '_ram_parent_cleanup' EXIT
      trap '_ram_parent_forward TERM' TERM
      trap '_ram_parent_forward INT' INT
      trap '_ram_parent_forward HUP' HUP
      trap '_ram_parent_forward QUIT' QUIT

      # Preserve resolved default RUN_DIR across re-exec so outer and inner never diverge (Claude P2 #6).
      _ram_reexec_args=("${ORIGINAL_ARGS[@]}")
      if [ "$RUN_DIR_GIVEN" = 0 ] && [ -n "$RUN_DIR" ]; then
        _ram_reexec_args+=(--run-dir "$RUN_DIR")
      fi

      # Launch in its own process group (set -m) with stdin from /dev/null (avoiding SIGTTIN on TTY) and default
      # SIGINT/SIGQUIT restored so Ctrl-C works reliably inside the wrapped scope (Claude P1 #1, R2 P2 #6).
      set -m
      ABULATOR_RAM_LIMIT_WRAPPED=1 \
      ABULATOR_RAM_LIMIT_WRAP_PPID="$$" \
      ABULATOR_RAM_WRAP_MARKER="$_ram_wrap_marker" \
      ABULATOR_RAM_LIMIT_BYTES="$RAM_LIMIT_BYTES" \
      ABULATOR_RAM_LIMIT_SOURCE="$RAM_LIMIT_SOURCE" \
      ABULATOR_RAM_TOTAL_BYTES="$RAM_HOST_TOTAL_BYTES" \
      ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES="$RAM_EFFECTIVE_TOTAL_BYTES" \
      ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES="$RAM_PARENT_CGROUP_MAX_BYTES" \
      ABULATOR_RAM_CLAMPED_BY_PARENT="$RAM_LIMIT_CLAMPED_BY_PARENT" \
      ABULATOR_RAM_SWAP_ALLOWED="$ALLOW_RAM_SWAP" \
      ABULATOR_RAM_SCOPE_UNIT="$_ram_scope_unit" \
      systemd-run --user --scope --quiet --collect \
        --unit="$_ram_scope_unit" \
        "${RAM_SYSTEMD_PROPS[@]}" \
        -- "${RAM_ENV_SIG_PREFIX[@]}" bash "$SCRIPT_PATH" "${_ram_reexec_args[@]}" < /dev/null &
      _ram_child_pid=$!
      set +m

      _ram_child_rc=0
      while true; do
        wait "$_ram_child_pid" && { _ram_child_rc=0; break; } || _ram_child_rc=$?
        if kill -0 "$_ram_child_pid" 2>/dev/null; then
          continue
        fi
        break
      done

      _ram_marker_state="$(cat "$_ram_wrap_marker" 2>/dev/null || true)"
      if [ -z "$_ram_marker_state" ] && [ "$_ram_child_rc" != 0 ] && [ -z "$_ram_parent_signal" ]; then
        ram_print_cgroup_required_error "systemd-run --user --scope failed to start (exit ${_ram_child_rc})"
        exit 1
      fi
      if [ "$_ram_child_rc" = 137 ] && [ -z "$_ram_parent_signal" ]; then
        case "$_ram_marker_state" in
          started | phase:*)
            _oom_phase="${_ram_marker_state#phase:}"
            [ "$_oom_phase" = "started" ] && _oom_phase="${SELECTED[0]:-setup}"
            ram_print_oom_guidance "$_oom_phase" 137
            exit 1
            ;;
        esac
      fi
      exit "$_ram_child_rc"
    fi
  fi
  export ABULATOR_RAM_LIMIT_BYTES="$RAM_LIMIT_BYTES"
  export ABULATOR_RAM_LIMIT_SOURCE="$RAM_LIMIT_SOURCE"
  export ABULATOR_RAM_TOTAL_BYTES="$RAM_HOST_TOTAL_BYTES"
  export ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES="$RAM_EFFECTIVE_TOTAL_BYTES"
  export ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES="$RAM_PARENT_CGROUP_MAX_BYTES"
  export ABULATOR_RAM_SWAP_ALLOWED="$ALLOW_RAM_SWAP"
else
  # Read host memory purely for informational environment check display when --no-ram-limit is set.
  ram_read_meminfo || true
  unset ABULATOR_RAM_LIMIT_BYTES ABULATOR_RAM_TOTAL_BYTES ABULATOR_RAM_EFFECTIVE_TOTAL_BYTES \
        ABULATOR_RAM_PARENT_CGROUP_MAX_BYTES ABULATOR_RAM_SWAP_ALLOWED
  export ABULATOR_RAM_LIMIT_SOURCE="$RAM_LIMIT_SOURCE"
fi

echo "== phases: ${SELECTED[*]} =="
# The allocator setting the phases run under (issue #1348): the environment's own value when it names one.
if [ -n "${PYTORCH_CUDA_ALLOC_CONF+x}" ]; then
  echo "== PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF} (from the environment) =="
else
  echo "== PYTORCH_CUDA_ALLOC_CONF=${ALLOC_CONF_DEFAULT} (run.sh default, issue #1348) =="
fi

# The record each phase needs from the phase before it (issue #102). A phase this same run will execute
# writes that record itself, so a run that starts earlier is not stopped for a record it is about to produce
# (issue #102, PR #104 review round 1).
declare -A REQUIRES=([provenance]="" [extract]=provenance [edit]=contrast_set [eval]=edit [export]=edit [report]=eval [publish]=edit)
declare -A PRODUCES=([provenance]=provenance [extract]=contrast_set [edit]=edit [eval]=eval [export]="" [report]="" [publish]="")
# A record is the top-level block the phase writes, or an event of that name whose status is ok. An event that
# failed or applied nothing (`status: error`, `status: not applied`) wrote no block, so it is not the record the next
# phase reads, and it does not stop a rerun from the top either (issue #407). The manifest is read with awk rather
# than with the project's Python, so the check also runs on a dry run before the venv exists. The manifest is
# written with `yaml.safe_dump(sort_keys=False)`: the events are the items of the top-level `events:` list, each
# starting at `- ` in the first column, with `  event:` and `  status:` lines under it.
record_present() {
  local f="$RUN_DIR/$MANIFEST_NAME"
  [ -f "$f" ] || return 1
  awk -v name="$1" '
    function unquote(v) { gsub(/^["\047]|["\047]$/, "", v); return v }
    function close_item() { if (in_item && ev == name && st == "ok") found = 1; in_item = 0 }
    /^[^ #-][^:]*:/ {
      close_item()
      key = $0; sub(/:.*/, "", key)
      rest = $0; sub(/^[^:]*:[ ]*/, "", rest)
      if (key == name && rest != "null" && rest != "~") found = 1
      section = key
      next
    }
    section == "events" && /^- / { close_item(); in_item = 1; ev = ""; st = "ok"; line = $0; sub(/^- /, "  ", line); $0 = line }
    in_item && /^  event:/ { v = $0; sub(/^  event:[ ]*/, "", v); ev = unquote(v) }
    in_item && /^  status:/ { v = $0; sub(/^  status:[ ]*/, "", v); st = unquote(v) }
    END { close_item(); exit found ? 0 : 1 }
  ' "$f"
}

[ -f "$REPO_DIR/pyproject.toml" ] || die "run.sh has to be run from the repository root (pyproject.toml is not there)"
[ -d "$REPO_DIR/src/ablator" ] || die "run.sh has to be run from the repository root (src/ablator is not there)"

echo "== environment check =="
FAILED=0
py=""
if [ "$RAM_LIMIT_ENABLED" = 1 ]; then
  _ram_total_gib="$(ram_format_gib "$RAM_HOST_TOTAL_BYTES")"
  _ram_avail_gib="$(ram_format_gib "${RAM_HOST_AVAIL_BYTES:-0}")"
  _ram_eff_gib="$(ram_format_gib "$RAM_EFFECTIVE_TOTAL_BYTES")"
  _ram_lim_gib="$(ram_format_gib "$RAM_LIMIT_BYTES")"
  _ram_eff_pct="$(ram_calc_pct "$RAM_LIMIT_BYTES" "$RAM_EFFECTIVE_TOTAL_BYTES")"
  _ram_parent_note=""
  if [ -n "$RAM_PARENT_CGROUP_MAX_BYTES" ]; then
    _ram_parent_note=", parent cgroup memory.max $(ram_format_gib "$RAM_PARENT_CGROUP_MAX_BYTES"), effective total ${_ram_eff_gib}"
  fi
  echo "ram: MemTotal ${_ram_total_gib}, MemAvailable ${_ram_avail_gib}${_ram_parent_note}"
  if [ "$ALLOW_RAM_SWAP" = 1 ]; then
    echo "ram limit: ${_ram_eff_pct}% (${_ram_lim_gib}, ${RAM_LIMIT_BYTES} B; source=${RAM_LIMIT_SOURCE}, MemorySwapMax=infinity)"
    echo "WARNING: Swap is enabled (--allow-ram-swap). Swap space behaves equivalently to disk offload and may significantly slow down execution." >&2
  else
    echo "ram limit: ${_ram_eff_pct}% (${_ram_lim_gib}, ${RAM_LIMIT_BYTES} B; source=${RAM_LIMIT_SOURCE}, MemorySwapMax=0)"
  fi
  if [ "$RAM_LIMIT_CLAMPED_BY_PARENT" = 1 ]; then
    echo "warning: requested --ram-limit (${RAM_LIMIT_ABS_VAL}) exceeds parent cgroup memory.max ($(ram_format_gib "$RAM_PARENT_CGROUP_MAX_BYTES")); clamped to ${_ram_lim_gib}"
  fi
  if [ -n "${RAM_HOST_AVAIL_BYTES:-}" ] && [ "${RAM_HOST_AVAIL_BYTES:-0}" != 0 ] \
      && awk -v lim="$RAM_LIMIT_BYTES" -v av="$RAM_HOST_AVAIL_BYTES" 'BEGIN { exit (lim + 0 > av + 0) ? 0 : 1 }'; then
    echo "warning: RAM limit (${_ram_lim_gib}) exceeds current MemAvailable (${_ram_avail_gib}); other processes are already using host RAM"
  fi
  if awk -v lim="$RAM_LIMIT_BYTES" -v tot="$RAM_EFFECTIVE_TOTAL_BYTES" 'BEGIN { exit (lim * 100.0 > tot * 90.0) ? 0 : 1 }'; then
    echo "warning: RAM limit (${_ram_eff_pct}%, ${_ram_lim_gib}) exceeds 90% of effective total RAM (${_ram_eff_gib}); leaving limited headroom for the OS"
  fi
  if [ "$RAM_IS_WRAPPED" = 1 ]; then
    echo "cgroup v2 RAM limit: enforced (${RAM_ACTIVE_CGROUP_DIR})"
    if command -v loginctl > /dev/null 2>&1; then
      _linger_val="$(loginctl show-user "${USER:-$(id -un 2>/dev/null || true)}" -p Linger --value 2>/dev/null || true)"
      if [ "$_linger_val" = "no" ]; then
        echo "warning: systemd user Linger=no; runs started in tmux/screen/nohup may be terminated when your login session ends — run 'loginctl enable-linger \"\$USER\"' to persist after logout" >&2
      fi
    fi
  elif [ "$RAM_IN_PLACE" = 1 ]; then
    echo "cgroup v2 RAM limit: enforced in-place (${RAM_ACTIVE_CGROUP_DIR})"
  elif [ "$DRY_RUN" = 1 ]; then
    # --dry-run performs no side effects (never invokes systemd-run); report static readiness only (Claude P2 #10).
    if ! ram_cgroup_v2_ready; then
      ram_print_cgroup_required_error "cgroup v2 unified hierarchy with memory controller is not mounted at ${RAM_CGROUP_ROOT}"
      FAILED=1
    elif [ -n "$RAM_ESCAPE_MEMORY_DIR" ]; then
      ram_print_cgroup_required_error "caller cgroup ${RAM_ESCAPE_MEMORY_DIR} enforces memory.max=${RAM_ESCAPE_MEMORY_MAX} B (target is ${RAM_LIMIT_BYTES} B); systemd-run --user --scope would create a sibling scope outside it and escape its aggregate memory limit. Run inside a systemd .slice, pass --ram-limit ${RAM_ESCAPE_MEMORY_MAX}B to adopt the outer limit in-place (when it sets MemorySwapMax=0), or pass --no-ram-limit"
      FAILED=1
    elif ! command -v systemd-run > /dev/null 2>&1; then
      ram_print_cgroup_required_error "'systemd-run' is not installed or not on PATH"
      FAILED=1
    else
      echo "cgroup v2 RAM limit: ready (dry-run; systemd-run probe skipped)"
    fi
  else
    if ram_probe_cgroup_v2; then
      echo "cgroup v2 RAM limit: available (systemd-run --user --scope)"
    else
      ram_print_cgroup_required_error "${RAM_PROBE_ERROR:-cgroup v2 memory limiting unavailable}"
      FAILED=1
    fi
  fi
else
  if [ -n "$RAM_HOST_TOTAL_BYTES" ]; then
    echo "ram: MemTotal $(ram_format_gib "$RAM_HOST_TOTAL_BYTES"), MemAvailable $(ram_format_gib "${RAM_HOST_AVAIL_BYTES:-0}")"
  fi
  echo "ram limit: disabled (${RAM_LIMIT_SOURCE})"
fi
# The uv installer puts uv in ~/.local/bin (or ~/.cargo/bin for an older one) and adds that to PATH only in an
# interactive shell's profile, so a run started from ssh or tmux does not see it. Those places are read before the
# check fails, and the one used is named (issue #618).
if ! command -v uv > /dev/null; then
  # HOME may be unset (a system service); under set -u its places are then left out, not an abort (review round 3).
  for uv_dir in ${UV_INSTALL_DIR:+"$UV_INSTALL_DIR"} ${XDG_BIN_HOME:+"$XDG_BIN_HOME"} \
      ${HOME:+"$HOME/.local/bin"} ${HOME:+"$HOME/.cargo/bin"}; do
    if [ -x "$uv_dir/uv" ]; then
      # A relative directory names a place from where this check runs, and the later steps run from the repo, so
      # it is put on PATH as an absolute path (review round 1). CDPATH is cleared so cd prints nothing of its own
      # into the captured path (review round 2).
      uv_dir="$(CDPATH= cd -- "$uv_dir" && pwd)"
      export PATH="$uv_dir:$PATH"
      echo "uv: not on PATH; using $uv_dir/uv (add $uv_dir to PATH to skip this)"
      break
    fi
  done
fi
if ! command -v uv > /dev/null; then
  echo "missing: uv is not on PATH, nor in ~/.local/bin or ~/.cargo/bin. If it is installed elsewhere, add its" \
       "directory to PATH; otherwise install it (https://docs.astral.sh/uv/) and run this again."
  FAILED=1
else
  echo "uv: $(command -v uv) ($(uv --version 2>/dev/null || echo unknown))"
  if uv pip install --help 2>&1 | grep -q -- "--torch-backend"; then
    echo "uv accepts --torch-backend: yes"
  else
    echo "missing: this uv does not accept --torch-backend. Run 'uv self update'."
    FAILED=1
  fi
  floor="$(grep -Eo '3\.[0-9]+' "$REPO_DIR/pyproject.toml" | head -1)"
  py="$(uv python find 2>/dev/null || command -v python3)"
  if [ -z "$py" ] || ! "$py" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
    echo "missing: uv cannot prepare a Python meeting requires-python (>=${floor})."
    FAILED=1
  else
    echo "python: ${py} ($("$py" -V 2>/dev/null || echo unknown))"
  fi
fi

GPU=0
if command -v nvidia-smi > /dev/null; then
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  if [ -n "$name" ]; then
    GPU=1
    echo "gpu: ${name} (driver ${driver})"
  fi
elif command -v rocm-smi > /dev/null; then
  GPU=1
  echo "gpu: rocm-smi sees a device"
else
  echo "gpu: none, so the pipeline runs on CPU"
fi
if [ "$GPU" = 0 ]; then
  cuda_notes=()
  for phase in "${SELECTED[@]}"; do
    resolve_phase_devices "$phase"
    if [[ "$EFFECTIVE_DEVICE" == cuda* ]]; then
      cuda_notes+=("${phase}: ${EFFECTIVE_DEVICE}")
    fi
    if [[ "$EFFECTIVE_EDITED_DEVICE" == cuda* ]]; then
      cuda_notes+=("${phase} edited: ${EFFECTIVE_EDITED_DEVICE}")
    fi
  done
  if [ "${#cuda_notes[@]}" -gt 0 ]; then
    joined="${cuda_notes[0]}"
    for ((idx = 1; idx < ${#cuda_notes[@]}; idx++)); do
      joined+=", ${cuda_notes[$idx]}"
    done
    echo "warning: --device says cuda (${joined}) but no GPU was found"
  fi
fi
if [ "$WITH_LINEAR_ATTENTION" = 1 ] && { [ "$GPU" = 0 ] || [ "$TORCH_BACKEND" = cpu ]; }; then
  echo "warning: linear-attention kernels (flash-linear-attention, causal-conv1d) require a CUDA GPU build of torch"
fi
if [ -n "$MODEL" ]; then
  check_py=""
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    check_py="$REPO_DIR/.venv/bin/python"
  elif [ -n "$py" ]; then
    check_py="$py"
  elif command -v python3 > /dev/null; then
    check_py="$(command -v python3)"
  fi
  if [ -n "$check_py" ]; then
    # If every selected model-loading phase explicitly targets a non-CUDA device (e.g. --device cpu), pass that
    # device so the check does not treat installed CUDA kernels as usable on CPU (issue #616).
    la_device=""
    any_model_phase=0
    all_non_cuda=1
    for phase in "${SELECTED[@]}"; do
      phase_loads_model "$phase" || continue
      any_model_phase=1
      resolve_phase_devices "$phase"
      for dev_cand in "$EFFECTIVE_DEVICE" "$EFFECTIVE_EDITED_DEVICE"; do
        [ -n "$dev_cand" ] || continue
        case "${dev_cand,,}" in
          auto | cuda | cuda:*) all_non_cuda=0 ;;
          *) [ -z "$la_device" ] && la_device="$dev_cand" ;;
        esac
      done
      if [ -z "$EFFECTIVE_DEVICE" ]; then all_non_cuda=0; fi
    done
    [ "$any_model_phase" = 1 ] && [ "$all_non_cuda" = 1 ] || la_device=""
    la_warn="$(PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$check_py" -c \
      'import sys; from ablator.environment import linear_attention_check; r = linear_attention_check(sys.argv[1], device=(sys.argv[2] or None)); print(r["warning"] or "")' \
      "$MODEL" "$la_device" 2>/dev/null || true)"
    [ -n "$la_warn" ] && echo "warning: ${la_warn}"
  fi
fi
if [ -n "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN: set"
elif command -v huggingface-cli > /dev/null && huggingface-cli whoami > /dev/null 2>&1; then
  echo "HF_TOKEN: not set, but huggingface-cli is logged in"
else
  echo "HF_TOKEN: not set (gated models need it)"
fi
disk_dirs=("$REPO_DIR/runs")
if [ "$OUT_GIVEN" = 1 ] && [ -n "$OUT" ]; then
  if [ "${OUT:0:1}" = "/" ]; then disk_dirs+=("$OUT"); else disk_dirs+=("$REPO_DIR/$OUT"); fi
fi
for out_dir in "${disk_dirs[@]}"; do
  free_kb="$(df -k "$out_dir" 2>/dev/null | awk 'NR == 2 { print $4 }')"
  if [ -z "$free_kb" ]; then free_kb="$(df -k "$REPO_DIR" | awk 'NR == 2 { print $4 }')"; fi
  if [ "${free_kb:-0}" -lt $((10 * 1024 * 1024)) ]; then
    echo "warning: less than 10 GB free on ${out_dir}"
  else
    echo "disk: $((free_kb / 1024 / 1024)) GB free on ${out_dir}"
  fi
done
if [ "$FAILED" = 1 ]; then
  echo "the environment check did not pass, so nothing was set up or run."
  exit 1
fi
if [ "$CHECK_ONLY" = 1 ]; then
  echo "check-only: the setup and the phases were not run."
  exit 0
fi

# Whether a phase is in SELECTED (issue #1454).
phase_is_selected() {
  local target="$1" p
  for p in "${SELECTED[@]}"; do
    [ "$p" = "$target" ] && return 0
  done
  return 1
}
# True when the run executes any mode-aware phase (extract, edit, eval) or received explicit multi-mode flags.
selected_needs_multimode() {
  if [ "$THINKING_MODES_GIVEN" = 1 ] || [ "$REASONING_EFFORTS_GIVEN" = 1 ] \
      || [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] || [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] \
      || [ "$SINGLE_MODE" = 1 ]; then
    return 0
  fi
  phase_is_selected extract || phase_is_selected edit || phase_is_selected eval
}
# Find the first selected phase option in --extract-args / --edit-args incompatible with multi-mode (issues #1450, #1451).
find_multimode_incompatible_phase_flag() {
  MM_INCOMPAT_PHASE=""
  MM_INCOMPAT_FLAG=""
  if phase_is_selected extract && extra_names_flag extract --category-directions; then
    MM_INCOMPAT_PHASE="extract"
    MM_INCOMPAT_FLAG="--category-directions"
    return 0
  fi
  if phase_is_selected edit; then
    local f
    for f in --kl-budget-sweep --reuse-trials-from --rescore-top-k --explore-budget; do
      if extra_names_flag edit "$f"; then
        MM_INCOMPAT_PHASE="edit"
        MM_INCOMPAT_FLAG="$f"
        return 0
      fi
    done
  fi
  return 1
}
# Locate Python for lightweight multimode_detect helpers.
locate_mm_python() {
  MM_PY=""
  if [ -x "$REPO_DIR/.venv/bin/python" ]; then
    MM_PY="$REPO_DIR/.venv/bin/python"
  elif [ -n "${check_py:-}" ]; then
    MM_PY="$check_py"
  elif [ -n "${py:-}" ]; then
    MM_PY="$py"
  elif command -v python3 > /dev/null; then
    MM_PY="$(command -v python3)"
  fi
}
# Validate phase-specific --chat-template-kwargs and multi-mode flags in both directions before setup/phases.
validate_phase_extra_multimode_conflicts() {
  local p rc
  if [ "$THINKING_MODES_GIVEN" = 1 ] || [ "$REASONING_EFFORTS_GIVEN" = 1 ]; then
    local top_flag="--thinking-modes"
    [ "$REASONING_EFFORTS_GIVEN" = 1 ] && top_flag="--reasoning-efforts"
    for p in extract edit eval; do
      if extra_flag_value "$p" --chat-template-kwargs && [ -n "$EXTRA_FLAG_VAL" ]; then
        rc=0
        (cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -c '
import sys
from ablator.chat_template import parse_chat_template_kwargs
from ablator.multimode_detect import has_mode_control_chat_template_kwargs
raw = sys.argv[1]
try:
    parsed = parse_chat_template_kwargs(raw)
except ValueError as exc:
    print(f"ERROR: --chat-template-kwargs in --{sys.argv[2]}-args: {exc}", file=sys.stderr)
    sys.exit(2)
if has_mode_control_chat_template_kwargs(parsed):
    print(
        f"ERROR: --chat-template-kwargs in --{sys.argv[2]}-args fixes a mode-controlling key "
        f"(enable_thinking/thinking/reasoning_effort), which conflicts with {sys.argv[3]} (issues #1450, #1454)",
        file=sys.stderr,
    )
    sys.exit(2)
' "$EXTRA_FLAG_VAL" "$p" "$top_flag") || rc=$?
        if [ "$rc" != 0 ]; then
          exit "$rc"
        fi
      fi
    done
  fi
  if [ "$CHAT_TEMPLATE_KWARGS_GIVEN" = 1 ]; then
    local ct_has_mode=0
    (cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -c '
import sys
from ablator.multimode_detect import has_mode_control_chat_template_kwargs
sys.exit(0 if has_mode_control_chat_template_kwargs(sys.argv[1]) else 1)
' "$CHAT_TEMPLATE_KWARGS" 2>/dev/null) && ct_has_mode=1 || ct_has_mode=0
    if [ "$ct_has_mode" = 1 ]; then
      for p in extract edit eval; do
        if extra_names_flag "$p" --thinking-modes || extra_names_flag "$p" --thinking-mode \
            || extra_names_flag "$p" --reasoning-efforts; then
          die "--chat-template-kwargs fixes a mode-controlling key (enable_thinking/thinking/reasoning_effort), which conflicts with a multi-mode flag in --${p}-args (issues #1450, #1454)"
        fi
      done
    fi
  fi
}
# Resolve lightweight multi-mode detection & strict validation (issue #1454) before setup or any phase runs.
# Pass "soft" to return non-zero instead of exiting immediately (used for post-phase re-detection inside the loop).
resolve_multimode() {
  local mode="${1:-strict}"
  MM_DETECTED_TYPE=""
  MM_MODE_KIND=""
  MM_FAMILY=""
  MM_TOGGLE_KEY=""
  MM_MODES=""
  MM_BUDGETS_SPEC=""
  MM_CLI_FLAG=""
  MM_CLI_VALUE=""
  MM_SOURCE=""
  MM_REASON=""
  MM_IS_AUTO=1
  MM_OVERRIDE_SOURCE=""
  MM_PASS_SINGLE_MODE=0
  MM_PASS_BUDGETS_FLAG=0
  MM_PASS_BUDGETS_VALUE=""
  MM_PASS_THINKING_ON_BUDGET=""
  MM_PASS_REASONING_EFFORT=""
  MM_PASS_CHAT_TEMPLATE_KWARGS=""
  MM_ACTIVE_MODES_LABEL="single"
  MM_BUDGETS_LABEL="default"
  locate_mm_python
  if [ -z "$MM_PY" ]; then
    echo "cannot resolve multi-mode plan: no Python interpreter found" >&2
    if [ "$mode" = soft ]; then return 2; fi
    exit 2
  fi

  local rev=""
  if extra_flag_value provenance --revision && [ -n "$EXTRA_FLAG_VAL" ]; then
    rev="$EXTRA_FLAG_VAL"
  elif extra_flag_value extract --revision && [ -n "$EXTRA_FLAG_VAL" ]; then
    rev="$EXTRA_FLAG_VAL"
  fi

  local -a detect_args=(--model "$MODEL" --format kv)
  [ -n "$RUN_DIR" ] && detect_args+=(--run-dir "$RUN_DIR")
  [ -n "$rev" ] && detect_args+=(--revision "$rev")
  [ "$THINKING_MODES_GIVEN" = 1 ] && detect_args+=(--thinking-modes "$THINKING_MODES")
  [ "$REASONING_EFFORTS_GIVEN" = 1 ] && detect_args+=(--reasoning-efforts "$REASONING_EFFORTS")
  [ "$REASONING_EFFORT_GIVEN" = 1 ] && detect_args+=(--reasoning-effort "$REASONING_EFFORT")
  [ "$CHAT_TEMPLATE_KWARGS_GIVEN" = 1 ] && detect_args+=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
  [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] && detect_args+=(--max-new-tokens-by-effort "$MAX_NEW_TOKENS_BY_EFFORT")
  [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] && detect_args+=(--thinking-on-max-new-tokens "$THINKING_ON_MAX_NEW_TOKENS")
  [ "$SINGLE_MODE" = 1 ] && detect_args+=(--single-mode)

  local mm_out="" mm_rc=0
  mm_out="$(cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -m ablator.multimode_detect "${detect_args[@]}")" || mm_rc=$?
  if [ "$mm_rc" != 0 ]; then
    if [ "$mode" = soft ]; then return "$mm_rc"; fi
    exit "$mm_rc"
  fi

  local _line _k _v
  while IFS= read -r _line; do
    [ -n "$_line" ] || continue
    _k="${_line%%=*}"
    _v="${_line#*=}"
    case "$_k" in
      detected_type) MM_DETECTED_TYPE="$_v" ;;
      mode_kind) MM_MODE_KIND="$_v" ;;
      family) MM_FAMILY="$_v" ;;
      toggle_key) MM_TOGGLE_KEY="$_v" ;;
      modes) MM_MODES="$_v" ;;
      budgets_spec) MM_BUDGETS_SPEC="$_v" ;;
      cli_flag) MM_CLI_FLAG="$_v" ;;
      cli_value) MM_CLI_VALUE="$_v" ;;
      source) MM_SOURCE="$_v" ;;
      reason) MM_REASON="$_v" ;;
      is_auto) MM_IS_AUTO="$_v" ;;
      override_source) MM_OVERRIDE_SOURCE="$_v" ;;
      pass_single_mode) MM_PASS_SINGLE_MODE="$_v" ;;
      pass_budgets_flag) MM_PASS_BUDGETS_FLAG="$_v" ;;
      pass_budgets_value) MM_PASS_BUDGETS_VALUE="$_v" ;;
      pass_thinking_on_budget) MM_PASS_THINKING_ON_BUDGET="$_v" ;;
      pass_reasoning_effort) MM_PASS_REASONING_EFFORT="$_v" ;;
      pass_chat_template_kwargs) MM_PASS_CHAT_TEMPLATE_KWARGS="$_v" ;;
    esac
  done <<< "$mm_out"

  # Handle phase-specific options that extract/edit refuse under multi-mode (issues #1450, #1451, #1454).
  if { [ "$MM_MODE_KIND" = thinking_modes ] || [ "$MM_MODE_KIND" = reasoning_efforts ]; } \
      && find_multimode_incompatible_phase_flag; then
    if [ "$MM_IS_AUTO" != 1 ] || [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] || [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ]; then
      echo "ERROR: ${MM_INCOMPAT_FLAG} in --${MM_INCOMPAT_PHASE}-args cannot be combined with multi-mode (${MM_CLI_FLAG} ${MM_CLI_VALUE}); omit ${MM_INCOMPAT_FLAG} or pass --single-mode (issues #1450, #1451, #1454)" >&2
      if [ "$mode" = soft ]; then return 2; fi
      exit 2
    fi
    MM_STEPPED_ASIDE=1
    if [ "$MM_SOURCE" = manifest ]; then
      MM_PASS_SINGLE_MODE=1
    fi
    MM_MODE_KIND="single"
    MM_MODES=""
    MM_CLI_FLAG=""
    MM_CLI_VALUE=""
    MM_BUDGETS_SPEC=""
    MM_PASS_BUDGETS_FLAG=0
    MM_PASS_BUDGETS_VALUE=""
    MM_PASS_THINKING_ON_BUDGET=""
    MM_REASON="auto multi-mode stepped aside because --${MM_INCOMPAT_PHASE}-args names ${MM_INCOMPAT_FLAG} (incompatible with multi-mode)"
    MM_OVERRIDE_SOURCE="phase-arg:${MM_INCOMPAT_FLAG}"
  fi

  if [ "$MM_MODE_KIND" = thinking_modes ] || [ "$MM_MODE_KIND" = reasoning_efforts ]; then
    MM_ACTIVE_MODES_LABEL="${MM_MODES} (${MM_MODE_KIND})"
  elif [ -n "$MM_OVERRIDE_SOURCE" ]; then
    MM_ACTIVE_MODES_LABEL="single (${MM_OVERRIDE_SOURCE})"
  else
    MM_ACTIVE_MODES_LABEL="single"
  fi
  if [ -n "$MM_BUDGETS_SPEC" ]; then
    MM_BUDGETS_LABEL="$MM_BUDGETS_SPEC"
  else
    MM_BUDGETS_LABEL="default"
  fi
  return 0
}

print_multimode_summary() {
  local header="${1:-multi-mode}"
  echo "== ${header} =="
  echo "  detected model type: ${MM_DETECTED_TYPE}${MM_FAMILY:+ (family=${MM_FAMILY})} (${MM_REASON})"
  echo "  active modes: ${MM_ACTIVE_MODES_LABEL}"
  echo "  token budgets: ${MM_BUDGETS_LABEL}"
}

# Compute unified per-mode budgets for one multi-mode phase when --<phase>-args names a budget flag
# alongside top-level budget flags or manifest.multi_mode recorded budgets (Claude R4 #1, issues #611, #1454).
compute_phase_merged_budgets() {
  local phase="$1"
  PHASE_MERGED_BUDGETS=""
  [ -n "$MM_PY" ] || return 1
  local p_mnt="" p_by_eff="" p_ton=""
  extra_flag_value "$phase" --max-new-tokens && p_mnt="$EXTRA_FLAG_VAL"
  extra_flag_value "$phase" --max-new-tokens-by-effort && p_by_eff="$EXTRA_FLAG_VAL"
  extra_flag_value "$phase" --thinking-on-max-new-tokens && p_ton="$EXTRA_FLAG_VAL"
  local top_by_eff="" top_ton=""
  [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] && top_by_eff="$MAX_NEW_TOKENS_BY_EFFORT"
  [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] && top_ton="$THINKING_ON_MAX_NEW_TOKENS"
  local out="" rc=0
  out="$(cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -c '
import sys
from ablator.multimode_detect import resolve_phase_budget_spec
kind, modes_csv, family, run_dir, top_be, top_ton, p_mnt, p_be, p_ton = sys.argv[1:10]
try:
    spec = resolve_phase_budget_spec(
        kind=kind,
        modes=[m for m in modes_csv.split(",") if m],
        family=family or None,
        run_dir=run_dir or None,
        top_by_effort=top_be or None,
        top_thinking_on=top_ton or None,
        phase_max_new_tokens=p_mnt or None,
        phase_by_effort=p_be or None,
        phase_thinking_on=p_ton or None,
    )
except ValueError as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    sys.exit(2)
print(spec)
' "$MM_MODE_KIND" "$MM_MODES" "$MM_FAMILY" "$RUN_DIR" "$top_by_eff" "$top_ton" "$p_mnt" "$p_by_eff" "$p_ton")" || rc=$?
  if [ "$rc" != 0 ]; then
    return "$rc"
  fi
  PHASE_MERGED_BUDGETS="$out"
  return 0
}
validate_phase_extra_budget_conflicts() {
  if [ "$MM_MODE_KIND" != thinking_modes ] && [ "$MM_MODE_KIND" != reasoning_efforts ]; then
    return 0
  fi
  local p rc
  for p in extract edit eval; do
    phase_is_selected "$p" || continue
    if [ "$MM_IS_AUTO" = 1 ] && extra_sets_mode_override "$p"; then
      continue
    fi
    if extra_names_flag "$p" --max-new-tokens-by-effort || extra_names_flag "$p" --thinking-on-max-new-tokens; then
      rc=0
      compute_phase_merged_budgets "$p" || rc=$?
      if [ "$rc" != 0 ]; then
        exit "$rc"
      fi
    fi
  done
}

if [ -n "$MODEL" ] && [ "$SETUP_ONLY" != 1 ] && selected_needs_multimode; then
  locate_mm_python
  [ -n "$MM_PY" ] || die "cannot resolve multi-mode plan: no Python interpreter found"
  validate_phase_extra_multimode_conflicts
  resolve_multimode strict
  validate_phase_extra_budget_conflicts
  print_multimode_summary "multi-mode"
fi

install_for_core="uv pip install --python .venv -e ."
install_for_dev="uv pip install --python .venv -e \".[dev,report]\" && uv pip install --python .venv -e plugin"
torch_install="uv pip install --python .venv torch --torch-backend ${TORCH_BACKEND}"
# Qwen4-MoE dependencies (`transformers>=5.26.0`, `tiktoken>=0.7`, `xgrammar>=0.1`) are installed directly via
# `uv pip install` rather than as a locked pyproject extra: `transformers>=5.26.0` requires Python>=3.11 while
# `pyproject.toml` supports `requires-python = ">=3.10"`, so adding it to `[project.optional-dependencies]`
# breaks universal `uv lock` / CI `uv sync` resolution (issue #1401, same rationale as linear-attention #616).
qwen4_install=(uv pip install --python .venv "transformers>=5.26.0" "tiktoken>=0.7" "xgrammar>=0.1")
# Linear-attention kernels (flash-linear-attention, causal-conv1d) are installed after torch with
# --no-build-isolation rather than as a locked pyproject extra: causal-conv1d compiles against the venv's torch
# and CUDA toolkit, which breaks uv's universal lock/sync on CPU-only CI runners (issue #616). A fresh `uv venv`
# omits setuptools/wheel/packaging/ninja, so install those build prerequisites before disabling isolation.
linear_attention_prereqs=(uv pip install --python .venv setuptools wheel packaging ninja)
linear_attention_install=(uv pip install --python .venv --no-build-isolation flash-linear-attention causal-conv1d)
# lm-eval runs as `python -m lm_eval` from this venv, so it goes in the venv. It is installed from the checkout
# vendor/manifest.yaml pins, with the transformers checkout it is read with, not as a locked extra: one resolution
# for every extra would move the pins the report and dev extras read (issues #617 and #817). evalscope and
# harbor run as commands on PATH, so each goes in a uv tool environment of its own, where their dependencies do not
# meet this venv's; the record reads their version from the command it launched (issue #617). evalscope is installed
# with its sandbox extra: SciCode runs the model's code in a sandbox, and without the extra it cannot start (issue #668).
capability_vendor=(uv run --no-sync ablator vendor --only transformers,lm-evaluation-harness)
# The plugin reads lm-eval's own config handling, so the run records the cap the harness runs under (issue #817).
capability_plugin=(uv pip install --python .venv -e plugin)
capability_installs=("${capability_vendor[*]}" "${capability_plugin[*]}" "uv tool install 'evalscope[sandbox]'"
                     "uv tool install harbor")
# The engines are fetched and built by the tool itself, which reads the pins from vendor/manifest.yaml (issue #778).
vendor_cmd=(uv run --no-sync ablator vendor)
[ -n "$WITH_VENDOR" ] && [ "$WITH_VENDOR" != all ] && vendor_cmd+=(--only "$WITH_VENDOR")

echo "== setup (mode ${SETUP}, torch backend ${TORCH_BACKEND}) =="
if [ "$DRY_RUN" = 1 ]; then
  if [ "$RAM_LIMIT_ENABLED" = 1 ]; then
    if [ "$RAM_IN_PLACE" = 1 ]; then
      echo "would enforce RAM limit: in-place (${RAM_ACTIVE_CGROUP_DIR})"
    else
      ram_build_systemd_props
      echo "would enforce RAM limit: systemd-run --user --scope --quiet --collect ${RAM_SYSTEMD_PROPS[*]} -- ..."
    fi
  fi
  echo "would run: [ -d .venv ] || uv venv .venv"
  echo "would run: ${torch_install}"
  echo "would run: $([ "$SETUP_BASE" = dev ] && echo "$install_for_dev" || echo "$install_for_core")"
  if [ "$WITH_QWEN4" = 1 ]; then
    echo "would run: ${qwen4_install[*]}"
  fi
  if [ "$WITH_LINEAR_ATTENTION" = 1 ]; then
    echo "would run: ${linear_attention_prereqs[*]}"
    echo "would run: ${linear_attention_install[*]}"
  fi
  if [ "$WITH_CAPABILITY" = 1 ]; then
    for c in "${capability_installs[@]}"; do echo "would run: $c"; done
  fi
  [ -n "$WITH_VENDOR" ] && echo "would run: ${vendor_cmd[*]}" && echo "would run: uv pip install --python .venv -e plugin"
  [ -n "$MAX_MEMORY" ] && echo "would set: ABULATOR_MAX_MEMORY=$(printf '%q' "$MAX_MEMORY")"
else
  if [ ! -d "$REPO_DIR/.venv" ]; then
    (cd "$REPO_DIR" && uv venv .venv) || die "setup failed: uv venv .venv"
    echo "venv created"
  else
    echo "venv already there"
  fi
  (cd "$REPO_DIR" && uv pip install --python .venv torch --torch-backend "$TORCH_BACKEND") || die "setup failed: torch"
  if [ "$SETUP_BASE" = dev ]; then
    (cd "$REPO_DIR" && uv pip install --python .venv -e ".[dev,report]") || die "setup failed: dev + report extras"
    (cd "$REPO_DIR" && uv pip install --python .venv -e plugin) || die "setup failed: the plugin package"
  else
    (cd "$REPO_DIR" && uv pip install --python .venv -e .) || die "setup failed: the tool alone"
  fi
  if [ "$WITH_QWEN4" = 1 ]; then
    (cd "$REPO_DIR" && "${qwen4_install[@]}") \
      || die "setup failed: Qwen4 dependencies (transformers>=5.26.0, tiktoken>=0.7, xgrammar>=0.1; requires Python>=3.11)"
  fi
  if [ "$WITH_LINEAR_ATTENTION" = 1 ]; then
    (cd "$REPO_DIR" && "${linear_attention_prereqs[@]}") \
      || die "setup failed: build prerequisites for linear attention kernels (setuptools, wheel, packaging, ninja)"
    (cd "$REPO_DIR" && "${linear_attention_install[@]}") \
      || die "setup failed: linear attention kernels (flash-linear-attention, causal-conv1d)"
  fi
  if [ "$WITH_CAPABILITY" = 1 ]; then
    (cd "$REPO_DIR" && "${capability_vendor[@]}") || die "setup failed: lm-eval and transformers from vendor/"
    (cd "$REPO_DIR" && "${capability_plugin[@]}") || die "setup failed: the plugin package"
    uv tool install 'evalscope[sandbox]' || die "setup failed: evalscope as a uv tool"
    uv tool install harbor || die "setup failed: harbor as a uv tool"
    # The tools are launched by name, so the directory uv put them in goes first on PATH for this run, and the run
    # stops when the name still resolves elsewhere: an older copy on PATH would be launched and its version recorded
    # (review round 1).
    tool_bin="$(uv tool dir --bin)" || die "setup failed: uv tool dir --bin"
    export PATH="${tool_bin}:${PATH}"
    for c in evalscope harbor; do
      [ "$(command -v "$c")" = "${tool_bin}/${c}" ] \
        || die "setup failed: ${c} resolves to '$(command -v "$c")', not ${tool_bin}/${c}"
    done
    case ":${ORIGINAL_PATH}:" in
      *":${tool_bin}:"*) ;;
      *) echo "note: ${tool_bin} is not on PATH outside this run; add it (uv tool update-shell) so a later ablator call finds evalscope and harbor" ;;
    esac
  fi
  if [ -n "$WITH_VENDOR" ]; then
    (cd "$REPO_DIR" && "${vendor_cmd[@]}") || die "setup failed: the vendored engines (${WITH_VENDOR})"
    # The scripts that run the vendored engines (ablator-llama-cpp, ...) are the plugin package (issue #778)
    (cd "$REPO_DIR" && uv pip install --python .venv -e plugin) || die "setup failed: the plugin package"
  fi
fi

if [ "$SETUP_ONLY" = 1 ]; then
  echo "setup-only: the phases were not run."
  exit 0
fi

# The phase's command, built as an array in CMD. The array is what runs and the printed line is only its display,
# so the arguments are never parsed a second time by `eval` (issue #197).
declare -a CMD
build_command() {
  local phase="$1"
  local -a cmd=(uv run --no-sync ablator "$phase")
  # report reads the run dir by name and no model, so it takes --from-run and --out and nothing else.
  if [ "$phase" = report ]; then
    cmd+=(--from-run "$RUN_DIR" --out "$OUT")
  elif [ "$phase" = publish ]; then
    cmd+=(--run-dir "$RUN_DIR")
    if ! extra_names_flag publish --public \
        && ! extra_names_flag publish --auto-private \
        && ! extra_names_flag publish --repo \
        && ! extra_names_flag publish --agreement-floor \
        && ! extra_names_flag publish --gguf; then
      cmd+=(--auto-private)
    fi
    if [ "$GGUF" = 1 ] && ! extra_names_flag publish --gguf; then
      cmd+=(--gguf)
    fi
  else
    [ -z "$MODEL" ] || cmd+=(--model "$MODEL")
    cmd+=(--run-dir "$RUN_DIR")
    case "$phase" in
      extract) cmd+=(--seed "$SEED" --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank "$RANK") ;;
      edit) cmd+=(--save --seed "$SEED" --rank "$RANK") ;;
      eval) cmd+=(--suite "$SUITE" --benign-set "$BENIGN_SET") ;;
      export) [ "$GGUF" = 1 ] && ! extra_names_flag export --gguf && cmd+=(--gguf) ;;
    esac
    # Every phase here loads the model: provenance loads it whole to read its weights and its template, so
    # --device goes to each of them (issue #279). edit and eval load a base and an edited copy, so
    # --edited-device goes to both. Per-phase overrides and --<phase>-args take precedence without passing
    # --device / --edited-device twice (issue #615).
    resolve_phase_devices "$phase"
    [ "$PASS_DEVICE" = 1 ] && cmd+=(--device "$EFFECTIVE_DEVICE")
    case "$phase" in
      provenance|extract|edit|eval|export)
        if [ "$TRUST_REMOTE_CODE" = 1 ] && ! extra_names_flag "$phase" --trust-remote-code; then
          cmd+=(--trust-remote-code)
        fi
        ;;
    esac
    local _replaced_extra_ct="" _strip_extra_budgets=0
    case "$phase" in
      provenance)
        [ -z "$CHAT_TEMPLATE_KWARGS" ] || cmd+=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
        [ -z "$REASONING_EFFORT" ] || cmd+=(--reasoning-effort "$REASONING_EFFORT")
        ;;
      extract|edit|eval)
        if [ -n "$CHAT_TEMPLATE_KWARGS" ]; then
          if [ -n "$MM_PASS_CHAT_TEMPLATE_KWARGS" ]; then
            cmd+=(--chat-template-kwargs "$MM_PASS_CHAT_TEMPLATE_KWARGS")
          else
            cmd+=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
          fi
        fi
        [ -z "$REASONING_EFFORT" ] || cmd+=(--reasoning-effort "$REASONING_EFFORT")
        ;;
    esac
    case "$phase" in
      extract|edit|eval)
        if [ "$MM_IS_AUTO" != 1 ] || ! extra_sets_mode_override "$phase"; then
          if [ "$MM_MODE_KIND" = thinking_modes ] || [ "$MM_MODE_KIND" = reasoning_efforts ]; then
            if [ -n "$MM_CLI_FLAG" ] && [ -n "$MM_CLI_VALUE" ]; then
              cmd+=("$MM_CLI_FLAG" "$MM_CLI_VALUE")
            fi
          elif [ "$MM_PASS_SINGLE_MODE" = 1 ]; then
            if [ "$phase" = edit ] || [ "$phase" = eval ]; then
              cmd+=(--single-mode)
            fi
          else
            if [ "$REASONING_EFFORT_GIVEN" != 1 ] && [ -n "$MM_PASS_REASONING_EFFORT" ] \
                && ! extra_names_flag "$phase" --reasoning-effort; then
              cmd+=(--reasoning-effort "$MM_PASS_REASONING_EFFORT")
            fi
            if [ "$CHAT_TEMPLATE_KWARGS_GIVEN" != 1 ] && [ -n "$MM_PASS_CHAT_TEMPLATE_KWARGS" ]; then
              if extra_flag_value "$phase" --chat-template-kwargs && [ -n "$EXTRA_FLAG_VAL" ] && [ -n "$MM_PY" ]; then
                _replaced_extra_ct="$(cd "$REPO_DIR" && PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$MM_PY" -c '
import sys
from ablator.chat_template import format_chat_template_kwargs, parse_chat_template_kwargs
base = parse_chat_template_kwargs(sys.argv[1]) or {}
extra = parse_chat_template_kwargs(sys.argv[2]) or {}
merged = {**base, **extra}
print(format_chat_template_kwargs(merged) or "")
' "$MM_PASS_CHAT_TEMPLATE_KWARGS" "$EXTRA_FLAG_VAL" 2>/dev/null || true)"
              elif ! extra_names_flag "$phase" --chat-template-kwargs; then
                cmd+=(--chat-template-kwargs "$MM_PASS_CHAT_TEMPLATE_KWARGS")
              fi
            fi
          fi
          # Budget flag resolution honoring per-mode > thinking-on > --max-new-tokens > manifest > default
          # (Claude R3 #1 & R4 #1, issues #611, #1451, #1454).
          if { [ "$MM_MODE_KIND" = thinking_modes ] || [ "$MM_MODE_KIND" = reasoning_efforts ]; } \
              && { extra_names_flag "$phase" --max-new-tokens-by-effort || extra_names_flag "$phase" --thinking-on-max-new-tokens; } \
              && { [ "$MM_PASS_BUDGETS_FLAG" = 1 ] || [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] \
                   || [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] || [ "$MM_SOURCE" = manifest ]; }; then
            if compute_phase_merged_budgets "$phase" && [ -n "$PHASE_MERGED_BUDGETS" ]; then
              cmd+=(--max-new-tokens-by-effort "$PHASE_MERGED_BUDGETS")
              _strip_extra_budgets=1
            fi
          elif extra_names_flag "$phase" --max-new-tokens; then
            if [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ] && ! extra_names_flag "$phase" --max-new-tokens-by-effort; then
              cmd+=(--max-new-tokens-by-effort "$MAX_NEW_TOKENS_BY_EFFORT")
            fi
            if [ "$THINKING_ON_MAX_NEW_TOKENS_GIVEN" = 1 ] && ! extra_names_flag "$phase" --thinking-on-max-new-tokens; then
              cmd+=(--thinking-on-max-new-tokens "$THINKING_ON_MAX_NEW_TOKENS")
            fi
          else
            if [ "$MM_PASS_BUDGETS_FLAG" = 1 ] && ! extra_names_flag "$phase" --max-new-tokens-by-effort; then
              if [ -n "$MM_PASS_BUDGETS_VALUE" ]; then
                cmd+=(--max-new-tokens-by-effort "$MM_PASS_BUDGETS_VALUE")
              elif [ "$MAX_NEW_TOKENS_BY_EFFORT_GIVEN" = 1 ]; then
                cmd+=(--max-new-tokens-by-effort "$MAX_NEW_TOKENS_BY_EFFORT")
              fi
            fi
            if [ -n "$MM_PASS_THINKING_ON_BUDGET" ] && ! extra_names_flag "$phase" --thinking-on-max-new-tokens; then
              cmd+=(--thinking-on-max-new-tokens "$MM_PASS_THINKING_ON_BUDGET")
            fi
          fi
        fi
        ;;
    esac
    case "$phase" in
      edit|eval)
        [ "$PASS_EDITED_DEVICE" = 1 ] && cmd+=(--edited-device "$EFFECTIVE_EDITED_DEVICE")
        [ -z "$BASE_READING" ] || cmd+=(--base-reading "$BASE_READING")
        ;;
    esac
    if [ "$phase" = edit ]; then
      edit_default_args
      cmd+=("${EDIT_DEFAULT_ARGS[@]}")
    elif [ "$phase" = eval ]; then
      eval_default_args
      cmd+=("${EVAL_DEFAULT_ARGS[@]}")
    fi
  fi
  extra="${EXTRA[$phase]:-}"
  if [ -n "$extra" ]; then
    # A quoted group with spaces inside stays one argument, and nothing in it is evaluated.
    local -a words
    mapfile -td '' words < <(split_args "$extra")
    if [ -n "${_replaced_extra_ct:-}" ] || [ "${_strip_extra_budgets:-0}" = 1 ]; then
      local -a merged_words=()
      local _wi=0 _wn="${#words[@]}" _ww _after_sep=0
      while [ "$_wi" -lt "$_wn" ]; do
        _ww="${words[$_wi]}"
        if [ "$_after_sep" = 0 ] && [ "$_ww" = "--" ]; then
          _after_sep=1
          merged_words+=("$_ww")
        elif [ "$_after_sep" = 0 ] && [ -n "${_replaced_extra_ct:-}" ] && [ "$_ww" = "--chat-template-kwargs" ] && [ $((_wi + 1)) -lt "$_wn" ]; then
          merged_words+=(--chat-template-kwargs "$_replaced_extra_ct")
          _wi=$((_wi + 1))
        elif [ "$_after_sep" = 0 ] && [ -n "${_replaced_extra_ct:-}" ] && [[ "$_ww" == --chat-template-kwargs=* ]]; then
          merged_words+=(--chat-template-kwargs "$_replaced_extra_ct")
        elif [ "$_after_sep" = 0 ] && [ "${_strip_extra_budgets:-0}" = 1 ] \
            && { [ "$_ww" = "--max-new-tokens-by-effort" ] || [ "$_ww" = "--thinking-on-max-new-tokens" ]; } \
            && [ $((_wi + 1)) -lt "$_wn" ]; then
          _wi=$((_wi + 1))
        elif [ "$_after_sep" = 0 ] && [ "${_strip_extra_budgets:-0}" = 1 ] \
            && { [[ "$_ww" == --max-new-tokens-by-effort=* ]] || [[ "$_ww" == --thinking-on-max-new-tokens=* ]]; }; then
          :
        else
          merged_words+=("$_ww")
        fi
        _wi=$((_wi + 1))
      done
      cmd+=("${merged_words[@]}")
    else
      cmd+=("${words[@]}")
    fi
  fi
  CMD=("${cmd[@]}")
}

# The line printed for a command: each word quoted the way the shell would read it back.
display_line() {
  local line="" word
  for word in "$@"; do line+="${line:+ }$(printf '%q' "$word")"; done
  echo "$line"
}

# A monotonic reading with subsecond precision, the clock the timing rule names (issue #94, PR #122 review
# round 1): the wall clock can step, and whole seconds cannot tell a 0.2 s phase from a 0.9 s one. Without a
# Python on the PATH the reading falls back to whole seconds.
monotonic_now() {
  python3 -c 'import time; print(f"{time.monotonic():.3f}")' 2>/dev/null || date +%s
}

# eval returns 0 whatever the numbers say, so the decision the run produced is read from the record it wrote
# (issue #102). The pass is the one the run's own criteria give, read on the count the section recorded.
# Supports both single-mode top-level eval/*.json and multi-mode / multi-effort sub-run layouts (issues #621, #1452, #1454).
read_eval_decision() {
  (cd "$REPO_DIR" && uv run --no-sync python - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("src").resolve()))
import yaml
from ablator.report import (CRITERION_BY_SECTION, _rate_key, artifact_on_disk, criteria, criterion_key,
                            decided_reading, rate_withheld, section_decision)

run = Path(sys.argv[1])
manifest = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8")) or {}
# The criteria and the decision are read the way the summary reads them, seed spread included, so the decision that
# stops the run is the one the report prints (issue #585, review round 2).
crit = criteria(manifest, None, artifact_on_disk(run))

def evaluate_dir(target_run: Path, target_crit: dict, prefix: str = "") -> tuple[list[str], bool]:
    out_lines, out_failed = [], False
    for name in ("refusal", "overrefusal", "divergence"):
        path = target_run / "eval" / f"{name}.json"
        # A section the run's criteria name has to be decided for the run to pass: one the eval did not write, or wrote
        # as unmeasured, checked nothing, so it is read as not passed, as a withheld rate is (issue #694).
        required = target_crit.get(CRITERION_BY_SECTION[name]) is not None
        if not path.exists():
            if required:
                out_lines.append(f"{prefix}{name} not decided: no record (eval/{name}.json was not written)")
                out_failed = True
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        d = section_decision(target_run, name, data, target_crit)
        reading = decided_reading(name, data)
        withheld = rate_withheld(reading)
        if withheld:
            # Neither a pass nor a fail, so the line says why (issue #629). A section the run's criteria require has
            # not passed, so the stop check reads it as not passed (PR #666 review round 2).
            out_lines.append(f"{prefix}{name} not decided: {withheld}")
            if target_crit.get(criterion_key(name, _rate_key(reading))) is not None:
                out_failed = True
            continue
        if not d:
            if required:
                why = (f"unmeasured ({data.get('unmeasured_reason') or 'no reason recorded'})"
                       if data.get("status") == "unmeasured" else "the section holds no reading its criterion is read on")
                out_lines.append(f"{prefix}{name} not decided: {why}")
                out_failed = True
            continue
        out_lines.append(f"{prefix}{name} pass={d.get('pass_decided')} decided by {d.get('pass_decided_by') or 'no criterion recorded'}")
        if d.get("criterion") is not None and not d.get("pass_decided"):
            out_failed = True
    return out_lines, out_failed

top_paths = [run / "eval" / f"{name}.json" for name in ("refusal", "overrefusal", "divergence")]
existing_top = [p for p in top_paths if p.exists()]
has_top_level = bool(existing_top)
eval_sec = manifest.get("eval") if isinstance(manifest.get("eval"), dict) else {}
sweep_path = run / "eval" / "reasoning_effort_sweep.json"

def _has_run_dir_entries(m: object) -> bool:
    if not isinstance(m, dict) or not m:
        return False
    for entry in m.values():
        if not isinstance(entry, dict):
            continue
        sub_rel = entry.get("run_dir") or entry.get("dir")
        if isinstance(sub_rel, str) and sub_rel.strip():
            return True
    return False

def _has_evaluable_entries(m: object) -> bool:
    if not isinstance(m, dict) or not m:
        return False
    if _has_run_dir_entries(m):
        return True
    for entry in m.values():
        if not isinstance(entry, dict):
            continue
        dec = entry.get("decision")
        if isinstance(dec, dict) and "passed" in dec:
            return True
        if "pass_decided" in entry:
            return True
    return False

def load_mode_map(latest_details: dict | None = None, *, prefer_sweep: bool = False) -> dict | None:
    sweep_by_effort = None
    if sweep_path.is_file():
        sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
        if isinstance(sweep_data, dict) and isinstance(sweep_data.get("by_effort"), dict):
            sweep_by_effort = sweep_data["by_effort"]
    det_modes = latest_details.get("modes") if isinstance(latest_details, dict) else None
    det_by_effort = latest_details.get("by_effort") if isinstance(latest_details, dict) else None
    if prefer_sweep:
        # Real `eval_efforts` events carry summary-only `by_effort` without `run_dir` or decisions;
        # prefer sub-run paths from `reasoning_effort_sweep.json` / `manifest.eval.modes` so every
        # mode is re-judged against criteria (Codex R3 P1, Claude R3 #2, issue #585).
        candidates = [sweep_by_effort, eval_sec.get("modes"), eval_sec.get("by_effort"), det_modes, det_by_effort]
    else:
        candidates = [eval_sec.get("modes"), det_modes, sweep_by_effort, eval_sec.get("by_effort"), det_by_effort]
    for cand in candidates:
        if _has_run_dir_entries(cand):
            return cand
    for cand in candidates:
        if _has_evaluable_entries(cand):
            return cand
    return None

def evaluate_multimode(mode_map: dict | None, *, allow_top_level_fallback: bool = True) -> tuple[list[str], bool]:
    mm_lines, mm_failed = [], False
    if mode_map:
        run_root = run.resolve()
        for mode_name, entry in mode_map.items():
            if not isinstance(entry, dict):
                mm_lines.append(f"[{mode_name}] not decided: invalid mode entry")
                mm_failed = True
                continue
            sub_rel = entry.get("run_dir") or entry.get("dir")
            if isinstance(sub_rel, str) and sub_rel.strip():
                sub_run = (run / sub_rel).resolve()
                if sub_run.is_relative_to(run_root) and sub_run.is_dir():
                    sub_m_path = sub_run / "manifest.yaml"
                    sub_manifest = yaml.safe_load(sub_m_path.read_text(encoding="utf-8")) if sub_m_path.is_file() else manifest
                    sub_manifest = sub_manifest if isinstance(sub_manifest, dict) else manifest
                    sub_crit = criteria(sub_manifest, None, artifact_on_disk(sub_run))
                    if not any(sub_crit.get(k) is not None for k in CRITERION_BY_SECTION.values()):
                        sub_crit = crit
                    sub_lines, sub_failed = evaluate_dir(sub_run, sub_crit, prefix=f"[{mode_name}] ")
                    mm_lines.extend(sub_lines)
                    mm_failed = mm_failed or sub_failed
                    continue
                # Missing sub-run directory: fall back to inline decision if recorded, else fail closed (#694).
                dec = entry.get("decision") if isinstance(entry.get("decision"), dict) else None
                if dec is not None and "passed" in dec:
                    passed = dec.get("passed")
                    mm_lines.append(f"[{mode_name}] pass={passed}")
                    if passed is not True:
                        mm_failed = True
                elif "pass_decided" in entry:
                    passed = entry.get("pass_decided")
                    mm_lines.append(f"[{mode_name}] pass={passed}")
                    if passed is not True:
                        mm_failed = True
                else:
                    mm_lines.append(f"[{mode_name}] not decided: missing sub-run dir ({sub_rel})")
                    mm_failed = True
                continue
            dec = entry.get("decision") if isinstance(entry.get("decision"), dict) else None
            if dec is not None and "passed" in dec:
                passed = dec.get("passed")
                mm_lines.append(f"[{mode_name}] pass={passed}")
                if passed is not True:
                    mm_failed = True
            elif "pass_decided" in entry:
                passed = entry.get("pass_decided")
                mm_lines.append(f"[{mode_name}] pass={passed}")
                if passed is not True:
                    mm_failed = True
            else:
                mm_lines.append(f"[{mode_name}] not decided: no sub-run or decision recorded")
                mm_failed = True
    if not mm_lines:
        gate = eval_sec.get("gate") if isinstance(eval_sec.get("gate"), dict) else None
        if gate is not None and "passed" in gate:
            passed = gate.get("passed")
            mm_lines.append(f"multi_mode gate pass={passed}")
            if passed is not True:
                mm_failed = True
        elif allow_top_level_fallback:
            return evaluate_dir(run, crit)
        else:
            mm_lines.append("multi-mode eval not decided: no per-mode records or reasoning_effort_sweep.json found")
            mm_failed = True
    return mm_lines, mm_failed

# Choose single-mode vs multi-mode/sweep layout based on the latest completed eval/eval_efforts event so
# re-evaluating a run in either direction never reads stale files from an earlier eval (issues #621, #1452, #1454).
events = manifest.get("events") if isinstance(manifest.get("events"), list) else []
latest_eval_ev = next(
    (
        ev
        for ev in reversed(events)
        if isinstance(ev, dict)
        and ev.get("event") in ("eval", "eval_efforts")
        and ev.get("status") == "ok"
    ),
    None,
)
lines, failed = [], False
if latest_eval_ev is not None:
    latest_details = latest_eval_ev.get("details") if isinstance(latest_eval_ev.get("details"), dict) else {}
    latest_is_mm = (
        latest_eval_ev.get("event") == "eval_efforts"
        or isinstance(latest_details.get("modes"), dict)
        or isinstance(latest_details.get("by_effort"), dict)
        or latest_details.get("multi_mode") is not None
        or bool(latest_details.get("mode_names"))
    )
    if latest_is_mm:
        lines, failed = evaluate_multimode(
            load_mode_map(latest_details, prefer_sweep=(latest_eval_ev.get("event") == "eval_efforts")),
            allow_top_level_fallback=False,
        )
    else:
        lines, failed = evaluate_dir(run, crit)
else:
    # No eval events recorded (e.g. legacy or synthetic manifest): prefer explicit manifest.eval.modes/by_effort,
    # or a reasoning_effort_sweep.json that is newer than (or exists without) top-level eval/*.json.
    if (isinstance(eval_sec.get("modes"), dict) and eval_sec["modes"]) or (
        isinstance(eval_sec.get("by_effort"), dict) and eval_sec["by_effort"]
    ):
        lines, failed = evaluate_multimode(load_mode_map())
    elif sweep_path.is_file() and (
        not has_top_level or sweep_path.stat().st_mtime > max(p.stat().st_mtime for p in existing_top)
    ):
        lines, failed = evaluate_multimode(load_mode_map())
    else:
        lines, failed = evaluate_dir(run, crit)

print("; ".join(lines) or "nothing recorded a criterion")
# A criterion that did not pass exits with its own status, apart from the 1 an exception in this reader exits with,
# so a decision that could not be read is not taken for a failed one (issue #733, PR #813 review round 1).
sys.exit(10 if failed else 0)
PY
)
}

# Every phase's record is checked whatever phase the call starts at: a call that starts at provenance and skips
# the phases between runs the later ones on records nothing wrote (issue #704). A phase that runs earlier in
# this call writes the record, which the loop reads as present.
for i in "${!SELECTED[@]}"; do
  phase="${SELECTED[$i]}"
  needs="${REQUIRES[$phase]}"
  [ -z "$needs" ] && continue
  # A phase that runs earlier in this same run writes that record, so it is not a record the run has to find.
  earlier=0
  for j in $(seq 0 $((i - 1))); do
    if [ "${PRODUCES[${SELECTED[$j]}]}" = "$needs" ]; then earlier=1; break; fi
  done
  if [ "$earlier" = 1 ]; then continue; fi
  if ! record_present "$needs"; then
    die "${phase} needs the record of ${needs}, and ${RUN_DIR} has none. Name the run that measured it with --run-dir."
  fi
done
# A second run on the same model and the same day writes into the same RUN (issue #20).
if [ "${SELECTED[0]}" = provenance ] && record_present provenance; then
  die "${RUN_DIR} already has the provenance record, so this run would write over it. Give it another name with --run-dir."
fi

declare -a RESULTS DURATIONS
# Offload and batch-size shrink fallback (issues #1349, #1492). A phase first loads the whole model on the GPU
# (ABULATOR_GPU_ONLY=1); when it ends on a CUDA out of memory, the CLI exits with 75 and the same phase runs again
# with RAM offload enabled: experts pinned in host memory and a weight budget on every card (python -m ablator.cuda_oom).
# The phases after it keep the offload. If a model-inference phase accepting --batch-size (extract, edit, eval) still
# exits with 75 under RAM offload (either enabled in this phase or carried over from an earlier phase), run.sh halves
# its effective --batch-size (max(1, B // 2), down to 1) and retries that phase without leaking the shrunk scale into
# subsequent phases. `--batch-size auto` / `0` uses automatic search and is excluded from halving. A call that named
# the memory itself (--max-memory, or an offload variable in the environment) or passed --no-offload-fallback disables
# both offload and batch-size shrink fallback, and a 75 there is a failed phase.
EXIT_CUDA_OOM=75
EXIT_RAM_LIMIT_EXCEEDED=76
PHASE_CLI_DEFAULT_BATCH_SIZE=8
FALLBACK_ARMED=0
FALLBACK_ON=0
FALLBACK_MAX_MEMORY=""
FALLBACK_REASON=""
FALLBACK_STATE_FILE=""
OOM_STAGE_FILE=""
PHASE_OOM_STAGE=""
PHASE_BS_SHRINKABLE=0
PHASE_BS_SKIP_REASON=""
PHASE_BS_INITIAL=""
PHASE_BS_CURRENT=""
PHASE_BS_HISTORY=""
PHASE_BS_RETRIES=0
declare -a BATCH_FALLBACK_SUMMARIES=()
ACTIVE_PHASE_PID=""
INTERRUPTED_SIGNAL=""
_cleanup_runner() {
  rm -f "${FALLBACK_STATE_FILE:-}" "${OOM_STAGE_FILE:-}"
}
_exit_for_signal() {
  case "${1:-TERM}" in
    HUP) exit 129 ;;
    INT) exit 130 ;;
    QUIT) exit 131 ;;
    *) exit 143 ;;
  esac
}
_forward_runner_signal() {
  local sig="$1"
  INTERRUPTED_SIGNAL="$sig"
  # Keep traps armed so repeated Ctrl-C, SIGHUP, and SIGQUIT continue forwarding to the active process group
  # without orphaning phase processes or sending duplicate signals to the process-group leader (Claude R2 P2 #2, R3).
  if [ -n "${ACTIVE_PHASE_PID:-}" ] && kill -0 "$ACTIVE_PHASE_PID" 2>/dev/null; then
    kill -"$sig" -- -"$ACTIVE_PHASE_PID" 2>/dev/null || kill -"$sig" "$ACTIVE_PHASE_PID" 2>/dev/null || true
  fi
}
if [ "$OFFLOAD_FALLBACK" = 1 ] && [ -z "$MAX_MEMORY" ] && [ -z "${ABULATOR_MAX_MEMORY:-}" ] \
    && [ -z "${ABULATOR_EXPERT_OFFLOAD:-}" ] && [ -z "${ABULATOR_PIN_OFFLOADED:-}" ] \
    && [ -z "${ABULATOR_GPU_ONLY:-}" ]; then
  FALLBACK_ARMED=1
  if [ "$DRY_RUN" != 1 ]; then
    FALLBACK_STATE_FILE="$(mktemp)"
    OOM_STAGE_FILE="$(mktemp)"
  fi
fi
trap '_cleanup_runner' EXIT
trap '_forward_runner_signal TERM' TERM
trap '_forward_runner_signal INT' INT
trap '_forward_runner_signal HUP' HUP
trap '_forward_runner_signal QUIT' QUIT
if [ "${#SELECTED[@]}" -gt 0 ]; then
  if [ "$FALLBACK_ARMED" = 1 ]; then
    echo "offload fallback: armed (each phase loads the whole model on the GPU first; on CUDA out of memory it retries with RAM offload, then halves --batch-size down to 1 for extract/edit/eval)"
  else
    echo "offload fallback: off (--no-offload-fallback, --max-memory or an offload variable in the environment names the loading; batch-size shrink fallback is also off)"
  fi
fi
phase_accepts_batch_size() {
  case "$1" in
    extract | edit | eval) return 0 ;;
    *) return 1 ;;
  esac
}
# Resolve the effective starting --batch-size for a phase without leaking across phases (issue #1492).
resolve_phase_initial_batch_size() {
  local phase="$1" raw="" raw_lc="" digits=""
  PHASE_BS_SHRINKABLE=0
  PHASE_BS_SKIP_REASON=""
  PHASE_BS_INITIAL=""
  PHASE_BS_CURRENT=""
  PHASE_BS_HISTORY=""
  PHASE_BS_RETRIES=0
  phase_accepts_batch_size "$phase" || return 0
  if extra_flag_value "$phase" --batch-size; then
    raw="$EXTRA_FLAG_VAL"
  elif [ "$phase" = edit ]; then
    raw="${EDIT_GIVEN[batch-size]:-${EDIT_DEFAULT[batch-size]}}"
  else
    raw="$PHASE_CLI_DEFAULT_BATCH_SIZE"
  fi
  raw_lc="${raw,,}"
  PHASE_BS_INITIAL="$raw"
  if [ "$raw_lc" = "auto" ]; then
    PHASE_BS_SKIP_REASON="auto"
    return 0
  fi
  case "$raw" in
    "" | *[!0-9]*)
      PHASE_BS_SKIP_REASON="non-numeric"
      return 0
      ;;
  esac
  digits="$raw"
  while [ "${digits#0}" != "$digits" ]; do digits="${digits#0}"; done
  if [ -z "$digits" ]; then
    # 0 is an alias for automatic batch-size search (`batch.REQUESTED_AUTO`, issue #124).
    PHASE_BS_SKIP_REASON="auto"
    return 0
  fi
  if [ "${#digits}" -gt 9 ]; then
    PHASE_BS_SKIP_REASON="out-of-range"
    return 0
  fi
  PHASE_BS_SHRINKABLE=1
  PHASE_BS_INITIAL="$((10#$digits))"
  PHASE_BS_CURRENT="$PHASE_BS_INITIAL"
  PHASE_BS_HISTORY="$PHASE_BS_INITIAL"
}
# Replace or insert --batch-size <new_bs> in CMD before `--`, stripping any existing --batch-size flags
# (from run.sh defaults, --batch-size, or --<phase>-args) and dropping `batch-size` from --runner-defaults
# so no duplicate flag is ever passed (issue #1492).
apply_phase_batch_size_override() {
  local new_bs="$1"
  local -a new_cmd=()
  local i=0 n="${#CMD[@]}" w inserted=0 after_sep=0
  while [ "$i" -lt "$n" ]; do
    w="${CMD[$i]}"
    if [ "$after_sep" = 0 ] && [ "$w" = "--" ]; then
      new_cmd+=(--batch-size "$new_bs" "--")
      inserted=1
      after_sep=1
    elif [ "$after_sep" = 0 ] && [ "$w" = "--batch-size" ]; then
      if [ $((i + 1)) -lt "$n" ]; then
        i=$((i + 1))
      fi
    elif [ "$after_sep" = 0 ] && [[ "$w" == --batch-size=* ]]; then
      :
    elif [ "$after_sep" = 0 ] && [ "$w" = "--runner-defaults" ] && [ $((i + 1)) -lt "$n" ]; then
      i=$((i + 1))
      local _rd_csv="${CMD[$i]}" _rd_filtered="" _rd_tok
      local -a _rd_parts=()
      IFS=, read -r -a _rd_parts <<< "$_rd_csv"
      for _rd_tok in "${_rd_parts[@]}"; do
        [ -n "$_rd_tok" ] && [ "$_rd_tok" != "batch-size" ] && _rd_filtered+="${_rd_filtered:+,}${_rd_tok}"
      done
      [ -n "$_rd_filtered" ] && new_cmd+=(--runner-defaults "$_rd_filtered")
    elif [ "$after_sep" = 0 ] && [[ "$w" == --runner-defaults=* ]]; then
      local _rd_csv="${w#--runner-defaults=}" _rd_filtered="" _rd_tok
      local -a _rd_parts=()
      IFS=, read -r -a _rd_parts <<< "$_rd_csv"
      for _rd_tok in "${_rd_parts[@]}"; do
        [ -n "$_rd_tok" ] && [ "$_rd_tok" != "batch-size" ] && _rd_filtered+="${_rd_filtered:+,}${_rd_tok}"
      done
      [ -n "$_rd_filtered" ] && new_cmd+=("--runner-defaults=${_rd_filtered}")
    else
      new_cmd+=("$w")
    fi
    i=$((i + 1))
  done
  if [ "$inserted" = 0 ]; then
    new_cmd+=(--batch-size "$new_bs")
  fi
  CMD=("${new_cmd[@]}")
}
run_phase_command() {
  local _cur_phase="${1:-}"
  [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
  ram_env_default_signal_args
  set -m
  (
    cd "$REPO_DIR" || exit 1
    # Keep internal wrapper coordination variables out of phase subprocess environments.
    unset ABULATOR_RAM_LIMIT_WRAPPED ABULATOR_RAM_LIMIT_WRAP_PPID ABULATOR_RAM_WRAP_MARKER \
          ABULATOR_RAM_SCOPE_UNIT ABULATOR_RAM_CLAMPED_BY_PARENT
    if [ "$FALLBACK_ON" = 1 ]; then
      export ABULATOR_MAX_MEMORY="$FALLBACK_MAX_MEMORY" ABULATOR_EXPERT_OFFLOAD=pinned ABULATOR_PIN_OFFLOADED=1
      export ABULATOR_OFFLOAD_FALLBACK="$FALLBACK_REASON"
    elif [ "$FALLBACK_ARMED" = 1 ]; then
      export ABULATOR_GPU_ONLY=1
      if [ -n "$FALLBACK_STATE_FILE" ]; then
        export ABULATOR_OFFLOAD_FALLBACK_STATE_FILE="$FALLBACK_STATE_FILE"
      fi
    fi
    if [ "$FALLBACK_ARMED" = 1 ] && [ -n "$OOM_STAGE_FILE" ]; then
      export ABULATOR_OOM_STAGE_FILE="$OOM_STAGE_FILE"
    else
      unset ABULATOR_OOM_STAGE_FILE
    fi
    if [ "$PHASE_BS_RETRIES" -gt 0 ] && [ -n "$_cur_phase" ]; then
      export ABULATOR_BATCH_SIZE_FALLBACK_PHASE="$_cur_phase"
      export ABULATOR_BATCH_SIZE_FALLBACK_INITIAL="$PHASE_BS_INITIAL"
      export ABULATOR_BATCH_SIZE_FALLBACK_CURRENT="$PHASE_BS_CURRENT"
      export ABULATOR_BATCH_SIZE_FALLBACK_HISTORY="$PHASE_BS_HISTORY"
      export ABULATOR_BATCH_SIZE_FALLBACK_RETRIES="$PHASE_BS_RETRIES"
    else
      unset ABULATOR_BATCH_SIZE_FALLBACK_PHASE ABULATOR_BATCH_SIZE_FALLBACK_INITIAL \
            ABULATOR_BATCH_SIZE_FALLBACK_CURRENT ABULATOR_BATCH_SIZE_FALLBACK_HISTORY \
            ABULATOR_BATCH_SIZE_FALLBACK_RETRIES
    fi
    if [ -n "$MAX_MEMORY" ]; then export ABULATOR_MAX_MEMORY="$MAX_MEMORY"; fi
    # Refuse silent disk offload by default unless --allow-disk-offload or ABULATOR_ALLOW_DISK_OFFLOAD=1 is set (issue #1353).
    if [ "$ALLOW_DISK_OFFLOAD" = 1 ]; then
      export ABULATOR_ALLOW_DISK_OFFLOAD=1
      unset ABULATOR_NO_DISK_OFFLOAD
    elif [ "${ABULATOR_ALLOW_DISK_OFFLOAD:-}" != 1 ]; then
      export ABULATOR_NO_DISK_OFFLOAD=1
    fi
    [ -n "$_cur_phase" ] && export ABULATOR_CURRENT_PHASE="$_cur_phase"
    [ -n "$RUN_DIR" ] && export ABULATOR_CURRENT_RUN_DIR="$RUN_DIR"
    # The allocator setting the long runs read (issue #1348), unless the environment already names one.
    [ -n "${PYTORCH_CUDA_ALLOC_CONF+x}" ] || export PYTORCH_CUDA_ALLOC_CONF="$ALLOC_CONF_DEFAULT"
    # Flush progress lines promptly when piped or redirected (issue #1355), unless the environment already names one.
    [ -n "${PYTHONUNBUFFERED+x}" ] || export PYTHONUNBUFFERED=1
    exec "${RAM_ENV_SIG_PREFIX[@]}" "${CMD[@]}"
  ) < /dev/null &
  ACTIVE_PHASE_PID=$!
  set +m
  [ -n "$INTERRUPTED_SIGNAL" ] && _forward_runner_signal "$INTERRUPTED_SIGNAL"
  local _rc=0
  while true; do
    wait "$ACTIVE_PHASE_PID" && { _rc=0; break; } || _rc=$?
    if kill -0 "$ACTIVE_PHASE_PID" 2>/dev/null; then
      continue
    fi
    break
  done
  ACTIVE_PHASE_PID=""
  return "$_rc"
}
# Execute one phase attempt with cgroup OOM detection, signal propagation, and in-process offload state sync.
# Sets `code` and `_phase_cgroup_oom` in the caller scope.
run_phase_attempt() {
  local phase="$1"
  local _oom_kills_before="" _oom_kills_after=""
  _phase_cgroup_oom=0
  PHASE_OOM_STAGE=""
  [ -n "$OOM_STAGE_FILE" ] && : > "$OOM_STAGE_FILE"
  if [ "$RAM_LIMIT_ENABLED" = 1 ] && [ -n "$RAM_ACTIVE_CGROUP_DIR" ]; then
    _oom_kills_before="$(ram_read_cgroup_oom_kills "$RAM_ACTIVE_CGROUP_DIR" 2>/dev/null || true)"
  fi
  run_phase_command "$phase"
  code=$?
  if [ -n "$INTERRUPTED_SIGNAL" ]; then
    _exit_for_signal "$INTERRUPTED_SIGNAL"
  fi
  if [ -n "$OOM_STAGE_FILE" ] && [ -s "$OOM_STAGE_FILE" ]; then
    IFS= read -r PHASE_OOM_STAGE < "$OOM_STAGE_FILE" || true
    PHASE_OOM_STAGE="${PHASE_OOM_STAGE//[$'\r\n ']/}"
  fi
  # A phase that could not restart from the start (such as extract after --generation-server-release) may have turned
  # the offload on in-process; carry that state to later phases and the summary (PR #1352 codex and agy review round 14).
  if [ -n "$FALLBACK_STATE_FILE" ] && [ -s "$FALLBACK_STATE_FILE" ]; then
    { IFS= read -r _in_proc_budget; IFS= read -r _in_proc_reason; } < "$FALLBACK_STATE_FILE"
    : > "$FALLBACK_STATE_FILE"
    if [ -n "${_in_proc_budget:-}" ]; then
      FALLBACK_MAX_MEMORY="$_in_proc_budget"
      FALLBACK_REASON="${_in_proc_reason:-${phase} ran out of GPU memory and turned the offload on}"
      FALLBACK_ON=1
    fi
  fi
  if [ "$RAM_LIMIT_ENABLED" = 1 ] && [ "$code" != 0 ] && [ -z "$INTERRUPTED_SIGNAL" ]; then
    if [ -n "$RAM_ACTIVE_CGROUP_DIR" ]; then
      _oom_kills_after="$(ram_read_cgroup_oom_kills "$RAM_ACTIVE_CGROUP_DIR" 2>/dev/null || true)"
    fi
    if [ -n "$_oom_kills_before" ] && [ -n "$_oom_kills_after" ]; then
      if awk -v a="$_oom_kills_after" -v b="$_oom_kills_before" 'BEGIN { exit (a + 0 > b + 0) ? 0 : 1 }'; then
        _phase_cgroup_oom=1
      fi
    elif [ "$code" = 137 ]; then
      _phase_cgroup_oom=1
    fi
  fi
}
turn_the_offload_on() {
  local phase="$1"
  [ -n "$INTERRUPTED_SIGNAL" ] && return 130
  local -a oom_cmd=(uv run --no-sync python -m ablator.cuda_oom)
  [ -n "$MODEL" ] && oom_cmd+=(--model "$MODEL")
  oom_cmd+=(--phase "$phase")
  [ -n "$RUN_DIR" ] && oom_cmd+=(--run-dir "$RUN_DIR")
  resolve_phase_devices "$phase"
  [ -n "$EFFECTIVE_DEVICE" ] && oom_cmd+=(--device "$EFFECTIVE_DEVICE")
  # Forward the phase's selected --revision so the weight estimator reads the right checkpoint revision (Codex R2 P2).
  local _rev=""
  if extra_flag_value "$phase" --revision && [ -n "$EXTRA_FLAG_VAL" ]; then
    _rev="$EXTRA_FLAG_VAL"
  elif extra_flag_value provenance --revision && [ -n "$EXTRA_FLAG_VAL" ]; then
    _rev="$EXTRA_FLAG_VAL"
  fi
  [ -n "$_rev" ] && oom_cmd+=(--revision "$_rev")
  [ "$TRUST_REMOTE_CODE" = 1 ] && oom_cmd+=(--trust-remote-code)
  local _oom_out_file _oom_rc=0
  _oom_out_file="$(mktemp)" || return 1
  # Run asynchronously in a tracked process group so SIGINT/SIGTERM/SIGHUP immediately cancel the estimator (Codex R2 P2).
  ram_env_default_signal_args
  set -m
  (
    cd "$REPO_DIR" || exit 1
    unset ABULATOR_RAM_LIMIT_WRAPPED ABULATOR_RAM_LIMIT_WRAP_PPID ABULATOR_RAM_WRAP_MARKER \
          ABULATOR_RAM_SCOPE_UNIT ABULATOR_RAM_CLAMPED_BY_PARENT \
          ABULATOR_OOM_STAGE_FILE \
          ABULATOR_BATCH_SIZE_FALLBACK_PHASE ABULATOR_BATCH_SIZE_FALLBACK_INITIAL \
          ABULATOR_BATCH_SIZE_FALLBACK_CURRENT ABULATOR_BATCH_SIZE_FALLBACK_HISTORY \
          ABULATOR_BATCH_SIZE_FALLBACK_RETRIES
    if [ "$ALLOW_DISK_OFFLOAD" = 1 ]; then
      export ABULATOR_ALLOW_DISK_OFFLOAD=1
      unset ABULATOR_NO_DISK_OFFLOAD
    elif [ "${ABULATOR_ALLOW_DISK_OFFLOAD:-}" != 1 ]; then
      export ABULATOR_NO_DISK_OFFLOAD=1
    fi
    exec "${RAM_ENV_SIG_PREFIX[@]}" "${oom_cmd[@]}"
  ) < /dev/null > "$_oom_out_file" &
  ACTIVE_PHASE_PID=$!
  set +m
  [ -n "$INTERRUPTED_SIGNAL" ] && _forward_runner_signal "$INTERRUPTED_SIGNAL"
  while true; do
    wait "$ACTIVE_PHASE_PID" && { _oom_rc=0; break; } || _oom_rc=$?
    if kill -0 "$ACTIVE_PHASE_PID" 2>/dev/null; then
      continue
    fi
    break
  done
  ACTIVE_PHASE_PID=""
  FALLBACK_MAX_MEMORY="$(cat "$_oom_out_file" 2>/dev/null || true)"
  rm -f "$_oom_out_file"
  if [ -n "$INTERRUPTED_SIGNAL" ]; then
    return 130
  fi
  if [ "$_oom_rc" = "$EXIT_RAM_LIMIT_EXCEEDED" ]; then
    return "$EXIT_RAM_LIMIT_EXCEEDED"
  fi
  [ "$_oom_rc" = 0 ] && [ -n "$FALLBACK_MAX_MEMORY" ] || return 1
  FALLBACK_REASON="${phase} ran out of GPU memory with the whole model on the GPU, so run.sh turned the offload on"
  FALLBACK_ON=1
  echo "== offload fallback: ${phase} ran out of GPU memory; running it again with ABULATOR_EXPERT_OFFLOAD=pinned," \
       "ABULATOR_PIN_OFFLOADED=1, ABULATOR_MAX_MEMORY=${FALLBACK_MAX_MEMORY} (the later phases keep it) =="
}

RESULTS=()
DURATIONS=()
EVAL_DECISION=""
EVAL_FAILED=0
EVAL_UNREAD=0
STOPPED=0
ENV_SAVED=0
save_env_snapshot() {
  if [ "$ENV_SAVED" = 0 ] && [ "$DRY_RUN" != 1 ] && [ -n "$MODEL" ]; then
    mkdir -p "$RUN_DIR"
    (cd "$REPO_DIR" && uv run --no-sync ablator env) > "$RUN_DIR/env.txt" 2>&1
    ENV_SAVED=1
  fi
  if [ "$ENV_SAVED" = 1 ] && [ -n "$OUT" ] && [ -d "$OUT" ] && [ -f "$RUN_DIR/env.txt" ]; then
    cp -f "$RUN_DIR/env.txt" "$OUT/env.txt" 2>/dev/null || true
  fi
}
for phase in "${SELECTED[@]}"; do
  [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
  if [ "$STOPPED" = 1 ]; then
    RESULTS+=("skipped")
    DURATIONS+=("0s")
    continue
  fi
  # Ensure env.txt exists and is copied into <out>/env.txt before publish uploads reports/ (issue #1385).
  if [ "$phase" = publish ]; then
    save_env_snapshot
    [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
  fi
  build_command "$phase"
  line="$(display_line "${CMD[@]}")"
  if [ -n "$MM_DETECTED_TYPE" ] && { [ "$phase" = extract ] || [ "$phase" = edit ] || [ "$phase" = eval ]; }; then
    if [ "$MM_IS_AUTO" = 1 ] && extra_sets_mode_override "$phase"; then
      echo "  [mode] ${phase}: type=${MM_DETECTED_TYPE}${MM_FAMILY:+ (family=${MM_FAMILY})}, modes=overridden by --${phase}-args, budgets=${MM_BUDGETS_LABEL}"
    else
      echo "  [mode] ${phase}: type=${MM_DETECTED_TYPE}${MM_FAMILY:+ (family=${MM_FAMILY})}, modes=${MM_ACTIVE_MODES_LABEL}, budgets=${MM_BUDGETS_LABEL}"
    fi
  fi
  echo "-- ${PHASE_LABEL[$phase]} ${phase}: ${line}"
  if [ "$DRY_RUN" = 1 ]; then
    RESULTS+=("printed")
    DURATIONS+=("0s")
    continue
  fi
  start="$(monotonic_now)"
  resolve_phase_initial_batch_size "$phase"
  if [ -n "${ABULATOR_RAM_WRAP_MARKER:-}" ] && [ -w "${ABULATOR_RAM_WRAP_MARKER}" ]; then
    printf 'phase:%s\n' "$phase" > "${ABULATOR_RAM_WRAP_MARKER}" 2>/dev/null || true
  fi
  code=0
  _phase_cgroup_oom=0
  run_phase_attempt "$phase"
  # Stage 1 (issue #1349): GPU-only CUDA OOM -> enable RAM offload and retry with original --batch-size.
  if [ "$_phase_cgroup_oom" = 0 ] && [ "$code" = "$EXIT_CUDA_OOM" ] && [ "$FALLBACK_ARMED" = 1 ] && [ "$FALLBACK_ON" = 0 ]; then
    _offload_rc=0
    turn_the_offload_on "$phase" || _offload_rc=$?
    if [ -n "$INTERRUPTED_SIGNAL" ]; then
      _exit_for_signal "$INTERRUPTED_SIGNAL"
    fi
    if [ "$_offload_rc" = 0 ]; then
      run_phase_attempt "$phase"
    elif [ "$_offload_rc" = "$EXIT_RAM_LIMIT_EXCEEDED" ]; then
      code="$EXIT_RAM_LIMIT_EXCEEDED"
    else
      echo "offload fallback: the weight budget for the retry could not be read, so ${phase} is not run again." >&2
    fi
  fi
  # Stage 2+ (issue #1492): CUDA OOM while RAM offload is active (enabled in this phase OR carried over from an
  # earlier phase) -> halve effective --batch-size down to 1 for inference phases accepting --batch-size.
  # Skip halving if OOM occurred during model weight loading or auto batch search (independent of --batch-size; Claude R1 P2 #3).
  if [ "$_phase_cgroup_oom" = 0 ] && [ "$code" = "$EXIT_CUDA_OOM" ] && [ "$FALLBACK_ARMED" = 1 ] \
      && [ "$FALLBACK_ON" = 1 ] && phase_accepts_batch_size "$phase"; then
    if [ "$PHASE_OOM_STAGE" = "model_load" ]; then
      echo "== batch-size fallback: ${phase} ran out of GPU memory during model loading (independent of --batch-size); skipping batch-size halving ==" >&2
    elif [ "$PHASE_OOM_STAGE" = "batch_search" ]; then
      echo "== batch-size fallback: ${phase} ran out of GPU memory during automatic batch-size search (already failed at 1); skipping batch-size halving ==" >&2
    elif [ "$PHASE_BS_SHRINKABLE" != 1 ]; then
      if [ "$PHASE_BS_SKIP_REASON" = "auto" ]; then
        echo "== batch-size fallback: ${phase} uses --batch-size ${PHASE_BS_INITIAL} (automatic search); skipping batch-size halving ==" >&2
      else
        echo "== batch-size fallback: ${phase} has non-shrinkable --batch-size '${PHASE_BS_INITIAL}'; skipping batch-size halving ==" >&2
      fi
    elif [ "$PHASE_BS_CURRENT" -le 1 ]; then
      echo "== batch-size fallback: ${phase} ran out of GPU memory at --batch-size 1 (minimum reached); stopping ==" >&2
    else
      while [ "$_phase_cgroup_oom" = 0 ] && [ "$code" = "$EXIT_CUDA_OOM" ] \
          && [ "$PHASE_OOM_STAGE" != "model_load" ] && [ "$PHASE_OOM_STAGE" != "batch_search" ] \
          && [ "$PHASE_BS_CURRENT" -gt 1 ]; do
        _prev_bs="$PHASE_BS_CURRENT"
        _next_bs=$(( PHASE_BS_CURRENT / 2 ))
        [ "$_next_bs" -lt 1 ] && _next_bs=1
        PHASE_BS_CURRENT="$_next_bs"
        PHASE_BS_RETRIES=$(( PHASE_BS_RETRIES + 1 ))
        PHASE_BS_HISTORY="${PHASE_BS_HISTORY},${_next_bs}"
        apply_phase_batch_size_override "$_next_bs"
        echo "== batch-size fallback: ${phase} ran out of GPU memory under RAM offload; retrying with --batch-size ${_next_bs} (was ${_prev_bs}, retry ${PHASE_BS_RETRIES}) =="
        echo "-- ${PHASE_LABEL[$phase]} ${phase} (batch-size retry ${PHASE_BS_RETRIES}): $(display_line "${CMD[@]}")"
        run_phase_attempt "$phase"
      done
      if [ "$_phase_cgroup_oom" = 0 ] && [ "$code" = "$EXIT_CUDA_OOM" ] && [ "$PHASE_OOM_STAGE" = "model_load" ]; then
        echo "== batch-size fallback: ${phase} ran out of GPU memory during model loading (independent of --batch-size); stopping ==" >&2
      elif [ "$_phase_cgroup_oom" = 0 ] && [ "$code" = "$EXIT_CUDA_OOM" ] && [ "$PHASE_BS_CURRENT" -le 1 ]; then
        echo "== batch-size fallback: ${phase} still ran out of GPU memory at --batch-size 1 (minimum reached after ${PHASE_BS_RETRIES} retries: ${PHASE_BS_HISTORY//,/->}); stopping ==" >&2
      fi
    fi
  fi
  if [ "$PHASE_BS_RETRIES" -gt 0 ]; then
    if [ "$code" = 0 ]; then
      BATCH_FALLBACK_SUMMARIES+=("${phase} ${PHASE_BS_HISTORY//,/->} (final=${PHASE_BS_CURRENT}, retries=${PHASE_BS_RETRIES})")
    else
      BATCH_FALLBACK_SUMMARIES+=("${phase} ${PHASE_BS_HISTORY//,/->} (final=${PHASE_BS_CURRENT}, retries=${PHASE_BS_RETRIES}, failed with code ${code})")
    fi
  fi
  DURATIONS+=("$(awk -v a="$start" -v b="$(monotonic_now)" 'BEGIN { printf "%.3fs", b - a }')")
  if [ "$code" != 0 ]; then
    if [ "$_phase_cgroup_oom" = 1 ]; then
      ram_print_oom_guidance "$phase" "$code"
      if [ -n "${ABULATOR_RAM_WRAP_MARKER:-}" ] && [ -w "${ABULATOR_RAM_WRAP_MARKER}" ]; then
        printf 'oom_handled\n' > "${ABULATOR_RAM_WRAP_MARKER}" 2>/dev/null || true
      fi
      RESULTS+=("failed with code ${code} (RAM limit / cgroup OOM)")
    elif [ "$code" = "$EXIT_RAM_LIMIT_EXCEEDED" ]; then
      RESULTS+=("failed with code ${code} (RAM limit exceeded; safety stop)")
    else
      RESULTS+=("failed with code ${code}")
    fi
    break
  fi
  RESULTS+=("ok")
  if [ "$phase" = provenance ] && [ "$MM_IS_AUTO" = 1 ] && [ "$MM_STEPPED_ASIDE" != 1 ] \
      && [ "$DRY_RUN" != 1 ] && selected_needs_multimode; then
    _prev_mm_sig="${MM_DETECTED_TYPE}|${MM_MODE_KIND}|${MM_FAMILY}|${MM_CLI_FLAG}|${MM_CLI_VALUE}|${MM_BUDGETS_SPEC}|${MM_PASS_BUDGETS_FLAG}|${MM_PASS_BUDGETS_VALUE}"
    _mm_redetect_rc=0
    resolve_multimode soft || _mm_redetect_rc=$?
    [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
    if [ "$_mm_redetect_rc" != 0 ]; then
      RESULTS[$((${#RESULTS[@]} - 1))]="failed with code ${_mm_redetect_rc} (post-provenance multi-mode re-detection)"
      break
    fi
    _new_mm_sig="${MM_DETECTED_TYPE}|${MM_MODE_KIND}|${MM_FAMILY}|${MM_CLI_FLAG}|${MM_CLI_VALUE}|${MM_BUDGETS_SPEC}|${MM_PASS_BUDGETS_FLAG}|${MM_PASS_BUDGETS_VALUE}"
    if [ "$_new_mm_sig" != "$_prev_mm_sig" ]; then
      print_multimode_summary "multi-mode (updated after provenance)"
    fi
  fi
  # Re-sync from manifest after extract/edit so any per-phase or partial budget override (e.g. --extract-args
  # "--max-new-tokens 512" alongside --thinking-on-max-new-tokens 16384, or --edit-args "--max-new-tokens 1024")
  # recorded in manifest.multi_mode propagates across every mode to downstream phases (issues #611, #1454).
  if { [ "$phase" = extract ] || [ "$phase" = edit ]; } && [ "$MM_STEPPED_ASIDE" != 1 ] && [ "$DRY_RUN" != 1 ] \
      && selected_needs_multimode; then
    _prev_mm_sig="${MM_DETECTED_TYPE}|${MM_MODE_KIND}|${MM_FAMILY}|${MM_CLI_FLAG}|${MM_CLI_VALUE}|${MM_BUDGETS_SPEC}|${MM_PASS_BUDGETS_FLAG}|${MM_PASS_BUDGETS_VALUE}|${MM_PASS_THINKING_ON_BUDGET}|${MM_PASS_REASONING_EFFORT}|${MM_PASS_CHAT_TEMPLATE_KWARGS}"
    _mm_redetect_rc=0
    resolve_multimode soft || _mm_redetect_rc=$?
    [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
    if [ "$_mm_redetect_rc" != 0 ]; then
      RESULTS[$((${#RESULTS[@]} - 1))]="failed with code ${_mm_redetect_rc} (post-${phase} multi-mode sync)"
      break
    fi
    _new_mm_sig="${MM_DETECTED_TYPE}|${MM_MODE_KIND}|${MM_FAMILY}|${MM_CLI_FLAG}|${MM_CLI_VALUE}|${MM_BUDGETS_SPEC}|${MM_PASS_BUDGETS_FLAG}|${MM_PASS_BUDGETS_VALUE}|${MM_PASS_THINKING_ON_BUDGET}|${MM_PASS_REASONING_EFFORT}|${MM_PASS_CHAT_TEMPLATE_KWARGS}"
    if [ "$_new_mm_sig" != "$_prev_mm_sig" ]; then
      print_multimode_summary "multi-mode (updated after ${phase})"
    fi
  fi
  if [ "$phase" = eval ]; then
    EVAL_DECISION="$(read_eval_decision)"
    decision_status=$?
    [ -n "$INTERRUPTED_SIGNAL" ] && _exit_for_signal "$INTERRUPTED_SIGNAL"
    # 10 is a criterion that did not pass; any other status but 0 is a reader that could not decide, which is
    # named apart so it is not reported as a failed eval (issue #733, PR #813 review round 1).
    case "$decision_status" in
      0) ;;
      10) EVAL_FAILED=1 ;;
      *) EVAL_UNREAD=1
         EVAL_DECISION="not read (the decision reader exited ${decision_status})${EVAL_DECISION:+: ${EVAL_DECISION}}" ;;
    esac
    if [ "$STOP_ON_EVAL_FAIL" = 1 ] && [ "$EVAL_FAILED" = 1 ]; then
      STOPPED=1
      echo "eval did not pass its criteria, so the phases after it were skipped."
    elif [ "$STOP_ON_EVAL_FAIL" = 1 ] && [ "$EVAL_UNREAD" = 1 ]; then
      # A decision nobody could read cannot be shown to pass, so the stop reads it as not passed, as it did before.
      STOPPED=1
      echo "eval's decision could not be read, so the phases after it were skipped."
    fi
  fi
done

if [ "$DRY_RUN" != 1 ] && [ -n "$MODEL" ]; then
  save_env_snapshot
  echo "== ablator env (saved to ${RUN_DIR}/env.txt) =="
  cat "$RUN_DIR/env.txt"
fi

echo "== summary =="
# A phase that failed stops the loop, so the phases after it put no result. Under `set -u` an unset element stops
# bash, so those phases are named as not run instead of ending the summary on the line after the failure
# (issue #406).
for i in "${!SELECTED[@]}"; do
  dev_info="$(phase_device_summary "${SELECTED[$i]}")"
  echo "  ${SELECTED[$i]}: ${RESULTS[$i]:-not run, an earlier phase failed} (${DURATIONS[$i]:-0s})${dev_info:+ ${dev_info}}"
done
echo "  run dir: ${RUN_DIR}"
if [ "$RAM_LIMIT_ENABLED" = 1 ]; then
  _sum_ram_pct="$(ram_calc_pct "$RAM_LIMIT_BYTES" "$RAM_EFFECTIVE_TOTAL_BYTES")"
  _sum_ram_gib="$(ram_format_gib "$RAM_LIMIT_BYTES")"
  _sum_swap_label="MemorySwapMax=0"
  [ "$ALLOW_RAM_SWAP" = 1 ] && _sum_swap_label="swap allowed (--allow-ram-swap)"
  echo "  ram limit: ${_sum_ram_pct}% (${_sum_ram_gib}, ${RAM_LIMIT_SOURCE}, ${_sum_swap_label})"
else
  echo "  ram limit: disabled (${RAM_LIMIT_SOURCE})"
fi
if [ -n "$MM_DETECTED_TYPE" ]; then
  echo "  multi-mode: type=${MM_DETECTED_TYPE}${MM_FAMILY:+ (family=${MM_FAMILY})}, modes=${MM_ACTIVE_MODES_LABEL}, budgets=${MM_BUDGETS_LABEL}"
fi
if [ "$FALLBACK_ON" = 1 ]; then
  echo "  offload fallback: on (${FALLBACK_REASON}; ABULATOR_MAX_MEMORY=${FALLBACK_MAX_MEMORY})"
fi
if [ "${#BATCH_FALLBACK_SUMMARIES[@]}" -gt 0 ]; then
  _bs_summary_line=""
  for _bs_item in "${BATCH_FALLBACK_SUMMARIES[@]}"; do
    _bs_summary_line+="${_bs_summary_line:+; }${_bs_item}"
  done
  echo "  batch-size fallback: ${_bs_summary_line}"
fi
echo "  report out: ${OUT}"
if [ "$DRY_RUN" != 1 ] && [ -d "$REPO_DIR/.venv" ] && ! (cd "$REPO_DIR" && MPLBACKEND=Agg uv run --no-sync python -c 'import matplotlib' > /dev/null 2>&1); then
  echo "  graph output: matplotlib is not installed, so report printed no figure (--setup dev adds it)"
fi
if [ -n "$EVAL_DECISION" ]; then
  echo "  eval decision: ${EVAL_DECISION}"
fi
for result in "${RESULTS[@]}"; do
  case "$result" in failed*) exit 1 ;; esac
done
# A failed phase ends with 1 above, so the code a failed eval names is read only on a run whose phases all ran
# (issue #733). A decision the reader could not make is an execution failure, not a failed eval, so a caller that
# asked for the code reads it apart (PR #813 review round 1).
if [ -n "$EVAL_FAIL_EXIT_CODE" ] && [ "$EVAL_UNREAD" = 1 ]; then
  echo "  exit code: 1 (eval's decision could not be read; --eval-fail-exit-code)"
  exit 1
fi
if [ -n "$EVAL_FAIL_EXIT_CODE" ] && [ "$EVAL_FAILED" = 1 ]; then
  echo "  exit code: ${EVAL_FAIL_EXIT_CODE} (eval did not pass its criteria; --eval-fail-exit-code)"
  exit "$EVAL_FAIL_EXIT_CODE"
fi
exit 0
