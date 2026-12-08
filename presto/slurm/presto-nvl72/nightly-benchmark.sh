#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ==============================================================================
# Nightly Presto Benchmark Runner
# ==============================================================================
# Runs in a persistent tmux/screen session, sleeping until 3 AM EST (08:00 UTC)
# each day, then:
#   1. Pulls the latest nightly-pinned coordinator and GPU worker images from GHCR
#      into a temporary directory (does not overwrite IMAGE_DIR images).
#   2. Runs a 1-node / 4-GPU TPC-H sf1000 benchmark.
#   3. Runs a 2-node / 8-GPU TPC-H sf3000 benchmark.
#   4. Posts results to the benchmarking DB via post_results.py.
#   5. Posts a summary (with links to the DB runs) to Slack, if SLACK_WEBHOOK_URL is set.
#   6. Removes the temporary images.
#
# Required environment variables (no defaults — set before launching):
#   SKU_NAME                  Hardware SKU name (--sku-name for post_results.py)
#   STORAGE_CONFIG_1K         --storage-configuration-name for the sf1000 run
#   STORAGE_CONFIG_3K         --storage-configuration-name for the sf3000 run
#
# Note: BENCHMARK_API_URL and BENCHMARK_API_KEY must also be set in the
# environment so that post_results.py can authenticate with the DB.
#
# Optional environment variables:
#   ITERATIONS      Number of benchmark iterations per run (default: 5)
#   RUN_HOUR_UTC    Hour (UTC) at which to fire each night (default: 8, i.e. 3 AM EST)
#   NIGHTLY_DEDICATED_COORDINATOR
#                   1 (default) runs the coordinator on its own node that hosts no workers,
#                   so each run allocates one node more than its worker count. Set to 0 to
#                   share the first worker node with the coordinator.
#   NIGHTLY_RUNS    Space-separated runs to perform (default: "1k 3k"). Set to "3k" or "1k" to
#                   run only one; also settable per invocation with --runs 3k.
#   NIGHTLY_JOB_TIME
#                   Slurm time limit for each benchmark job (default: 01:15:00). Healthy runs take
#                   about 7-8 minutes (up to ~25 when a node is slow, ~52 when the pip install of
#                   the test requirements stalls); when a worker crashes the benchmark can hang
#                   until this limit, so keep it short. It overrides CLUSTER_*_TIME_BENCHMARK from
#                   the cluster config for the nightly only.
#   NIGHTLY_QUOTA_WARN_PCT, NIGHTLY_QUOTA_ABORT_PCT
#                   Home-directory quota preflight, checked before the images are pulled (default:
#                   85 and 97). At or above the warning level a Slack message pings SLACK_MENTION
#                   and the run continues; at or above the abort level the run is not started,
#                   because writes fail ("Disk quota exceeded") and the runs fail with no message.
#                   Skipped when zfs or a per-user quota is not available. Set a level to 0 to
#                   disable that action.
#   SLACK_WEBHOOK_URL
#                   Slack incoming webhook to post the nightly summary to. When unset,
#                   no Slack message is sent. Slack errors never fail the nightly run.
#   SLACK_MENTION   Who to ping in the Slack message when a run fails (no results or failed
#                   queries) or the nightly aborts. A Slack member ID such as U012ABCDE (Slack
#                   profile > ... > Copy member ID) or mrkdwn such as <@U012ABCDE>. A display
#                   name like "Misiu Godfrey" cannot notify anyone through a webhook. When
#                   unset, nobody is pinged.
#
# Usage:
#   export SKU_NAME="..."
#   export STORAGE_CONFIG_1K="..."
#   export STORAGE_CONFIG_3K="..."
#   export BENCHMARK_API_URL="..."
#   export BENCHMARK_API_KEY="..."
#   export SLACK_WEBHOOK_URL="..."   # optional
#   tmux new -s nightly-presto
#   ./nightly-benchmark.sh
#
# To trigger immediately (e.g. for testing), pass --now:
#   ./nightly-benchmark.sh --now
#
# To run only one of the benchmarks (e.g. re-run just sf3000):
#   ./nightly-benchmark.sh --now --runs 3k
#
# To check that the Slack webhook and SLACK_MENTION notify you (sends one test message, runs nothing):
#   ./nightly-benchmark.sh --test-slack

set -euo pipefail

RUN_NOW=0
TEST_SLACK=0
: "${NIGHTLY_RUNS:=1k 3k}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --now) RUN_NOW=1 ;;
        --test-slack) TEST_SLACK=1 ;;
        --runs) [[ $# -ge 2 ]] || { echo "--runs needs a value (1k, 3k or \"1k 3k\")" >&2; exit 1; }
                NIGHTLY_RUNS="$2"; shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done
for r in ${NIGHTLY_RUNS}; do
    [[ "${r}" == "1k" || "${r}" == "3k" ]] || { echo "Invalid run '${r}' (expected 1k or 3k)" >&2; exit 1; }
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# --test-slack: send one message that pings SLACK_MENTION through SLACK_WEBHOOK_URL, using this
# shell's environment (the one the nightly would run with), then exit without running anything.
if [[ "${TEST_SLACK}" -eq 1 ]]; then
    exec python3 "${VT_ROOT}/benchmark_reporting_tools/post_slack_summary.py" --test-ping
fi

# Set RESULTS_BASE before sourcing defaults.env so that the VT_WORKSPACE
# slash-to-dash flattening logic doesn't produce a path that doesn't exist.
: "${RESULTS_BASE:=${VT_ROOT}/results}"
source "${SCRIPT_DIR}/defaults.env"
source "${SCRIPT_DIR}/echo_helpers.sh"
source "${SCRIPT_DIR}/launcher_common.sh"

: "${NIGHTLY_DEDICATED_COORDINATOR:=1}"

# ------------------------------------------------------------------------------
# Image constants — the -latest tags are only updated by nightly pinned CI runs
# Override COORD_TAG / WORKER_TAG in the environment to pull a specific image:
#   COORD_TAG=presto-coordinator-pr-338 WORKER_TAG=presto-pr-338-gpu-cuda13.1 \
#     ./nightly-benchmark.sh --now
# ------------------------------------------------------------------------------
REGISTRY="ghcr.io/rapidsai/velox-testing-images"
: "${COORD_TAG:=presto-coordinator-latest}"
: "${WORKER_TAG:=presto-latest-gpu-cuda13.1}"

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
: "${ITERATIONS:=5}"
: "${RUN_HOUR_UTC:=8}"
# Time limit for each benchmark job. Recent healthy runs: 1k ~7 min, 3k ~8 min (up to ~25 min on a
# slow node, ~52 min when the pip install of the test requirements stalls; 3k took ~36 min before
# the exchange changes). A crashed worker can leave the benchmark hanging until Slurm kills the
# job, so do not leave this at the cluster default (3h).
: "${NIGHTLY_JOB_TIME:=01:15:00}"
# Home quota preflight levels (percent of the per-user ZFS quota). The enroot layer cache under
# ~/.cache/enroot grows with every image pull and filled a 200G quota in December, after which the
# runs slowed down and then failed silently.
: "${NIGHTLY_QUOTA_WARN_PCT:=85}"
: "${NIGHTLY_QUOTA_ABORT_PCT:=97}"

NIGHTLY_IMAGE_DIR="${IMAGE_DIR}/nightly-temp"
COORD_SQSH="${NIGHTLY_IMAGE_DIR}/presto-coordinator-nightly.sqsh"
WORKER_SQSH="${NIGHTLY_IMAGE_DIR}/presto-gpu-cuda13.1-nightly.sqsh"

INTER_RUN_SLEEP=90

# Validate required env vars before entering the loop
for req in SKU_NAME STORAGE_CONFIG_1K STORAGE_CONFIG_3K; do
    [[ -n "${!req:-}" ]] || echo_error "Required env var ${req} is not set"
done

# Append all output to a persistent log file
mkdir -p "${RESULTS_BASE}"
LOG_FILE="${RESULTS_BASE}/nightly-benchmark.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "Nightly benchmark daemon started (logging to ${LOG_FILE})"
echo "  RUN_HOUR_UTC=${RUN_HOUR_UTC}  ITERATIONS=${ITERATIONS}"
echo "  COORD_TAG=${COORD_TAG}  WORKER_TAG=${WORKER_TAG}"
echo "  (override COORD_TAG / WORKER_TAG in the environment to use a different image)"

# ------------------------------------------------------------------------------
# Functions
# ------------------------------------------------------------------------------

sleep_until_next_run() {
    local now next target_time next_str delay
    now=$(date -u +%s)
    target_time=$(printf '%02d:00:00' "${RUN_HOUR_UTC}")
    next=$(date -u -d "$(date -u +%Y-%m-%d) ${target_time}" +%s)
    if [[ ${next} -le ${now} ]]; then
        next=$(( next + 86400 ))
    fi
    delay=$(( next - now ))
    next_str=$(date -u -d "@${next}" '+%Y-%m-%d %H:%M:%S UTC')
    echo "Sleeping ${delay}s until next run at ${next_str}..."
    sleep "${delay}"
}

# --- enroot layer cache -------------------------------------------------------------------------
# `enroot import` downloads every layer of an image into the enroot cache under $HOME, and nothing
# removes them afterwards: each nightly pull left ~7 GB there, and the cache grew to 177 GB and
# filled the 200G home quota. Record which layers exist before the pull and delete the ones the
# pull added once the images are staged; layers that were already cached are left alone.
ENROOT_CACHE_DIR="${ENROOT_CACHE_PATH:-${XDG_CACHE_HOME:-${HOME}/.cache}/enroot}"

enroot_layers_state_file() {
    echo "${RESULTS_BASE}/.enroot-layers-before-${DATE_TAG:-unknown}"
}

# Cached layer files (64 hex digit names only, so nothing else in the directory is ever touched).
list_enroot_layers() {
    [[ -d "${ENROOT_CACHE_DIR}" ]] || return 0
    ls -1 "${ENROOT_CACHE_DIR}" 2>/dev/null | grep -E '^[0-9a-f]{64}$' | sort || true
}

snapshot_enroot_layers() {
    list_enroot_layers > "$(enroot_layers_state_file)"
}

cleanup_enroot_layers() {
    local state
    state="$(enroot_layers_state_file)"
    if [[ -z "${DATE_TAG:-}" || ! -f "${state}" ]]; then
        echo "Enroot layer cleanup skipped: no snapshot was taken before the pull"
        return 0
    fi
    local added file size count=0 bytes=0
    added=$(comm -13 "${state}" <(list_enroot_layers))
    while IFS= read -r file; do
        [[ -n "${file}" ]] || continue
        size=$(stat -c %s "${ENROOT_CACHE_DIR}/${file}" 2>/dev/null || echo 0)
        if rm -f -- "${ENROOT_CACHE_DIR}/${file}"; then
            bytes=$((bytes + size))
            count=$((count + 1))
        fi
    done <<< "${added}"
    rm -f -- "${state}"
    echo "Enroot layer cleanup: removed ${count} layer(s), $((bytes / 1048576)) MiB from ${ENROOT_CACHE_DIR}"
}

pull_images() {
    snapshot_enroot_layers
    echo "Pulling coordinator image (${COORD_TAG})..."
    "${SCRIPT_DIR}/pull_ghcr_image.sh" \
        "${REGISTRY}:${COORD_TAG}" \
        --output "${COORD_SQSH}" \
        --overwrite
    echo "Pulling worker image (${WORKER_TAG})..."
    "${SCRIPT_DIR}/pull_ghcr_image.sh" \
        "${REGISTRY}:${WORKER_TAG}" \
        --output "${WORKER_SQSH}" \
        --overwrite
}

run_benchmark() {
    local nodes="$1" gpus_per_node="$2" scale_factor="$3" output_dir="$4"
    # <nodes> counts worker nodes; a dedicated coordinator adds one more node.
    local dedicated_coordinator_args=()
    if [[ "${NIGHTLY_DEDICATED_COORDINATOR}" == "1" ]]; then
        dedicated_coordinator_args=(--dedicated-coordinator)
    fi
    rm -rf "${output_dir}"
    "${SCRIPT_DIR}/launch-run.sh" \
        -n "${nodes}" \
        -g "${gpus_per_node}" \
        -s "${scale_factor}" \
        --gpu \
        -c "${COORD_SQSH}" \
        -w "${WORKER_SQSH}" \
        -o "${output_dir}" \
        -i "${ITERATIONS}" \
        "${dedicated_coordinator_args[@]}" \
        -- --time="${NIGHTLY_JOB_TIME}"
}

post_results() {
    local output_dir="$1" benchmark_name="$2" storage_config="$3"
    "${VT_ROOT}/scripts/run_py_script.sh" \
        -p "${VT_ROOT}/benchmark_reporting_tools/post_results.py" \
        "${output_dir}" \
        --sku-name "${SKU_NAME}" \
        --storage-configuration-name "${storage_config}" \
        --cache-state "warm" \
        --benchmark-name "${benchmark_name}" \
        --label "nightly"
}

post_slack_summary() {
    # $1: optional extra note. Any further arguments go to post_slack_summary.py (e.g. --alert).
    local note="${1:-}"
    local extra_args=("${@:2}")
    if [[ -z "${SLACK_WEBHOOK_URL:-}" ]]; then
        echo "SLACK_WEBHOOK_URL not set — skipping Slack summary"
        return 0
    fi
    local args=(
        "${RESULTS_BASE}/nightly-${DATE_TAG}"
        --note "Images: \`${COORD_TAG}\` · \`${WORKER_TAG}\`"
    )
    [[ " ${NIGHTLY_RUNS} " == *" 1k "* ]] && args+=(--run tpch-1k)
    [[ " ${NIGHTLY_RUNS} " == *" 3k "* ]] && args+=(--run tpch-3k)
    [[ -n "${note}" ]] && args+=(--note "${note}")
    args+=("${extra_args[@]}")
    echo "Posting summary to Slack..."
    python3 "${VT_ROOT}/benchmark_reporting_tools/post_slack_summary.py" "${args[@]}"
}

# Send a plain Slack message (no results). Extra arguments go to post_slack_summary.py, e.g. --alert
# to ping SLACK_MENTION.
post_slack_text() {
    local text="$1"
    local extra_args=("${@:2}")
    if [[ -z "${SLACK_WEBHOOK_URL:-}" ]]; then
        echo "SLACK_WEBHOOK_URL not set — not sending: ${text}"
        return 0
    fi
    python3 "${VT_ROOT}/benchmark_reporting_tools/post_slack_summary.py" --text "${text}" "${extra_args[@]}"
}

# Preflight: the per-user ZFS quota on the home filesystem. Returns 1 (so the run is not started) at
# or above NIGHTLY_QUOTA_ABORT_PCT, and sends a Slack warning at or above NIGHTLY_QUOTA_WARN_PCT.
# Anything that cannot be determined (no zfs, no per-user quota) skips the check.
check_home_quota() {
    if ! command -v zfs >/dev/null 2>&1; then
        echo "Quota check skipped: zfs is not available"
        return 0
    fi
    local dataset quota used pct
    dataset=$(df --output=source "${HOME}" 2>/dev/null | tail -n 1 | tr -d ' ')
    quota=$(zfs get -Hp -o value "userquota@${USER}" "${dataset}" 2>/dev/null || true)
    used=$(zfs get -Hp -o value "userused@${USER}" "${dataset}" 2>/dev/null || true)
    if [[ ! "${quota}" =~ ^[0-9]+$ || ! "${used}" =~ ^[0-9]+$ || "${quota}" -eq 0 ]]; then
        echo "Quota check skipped: no per-user quota found for ${USER} on '${dataset}'"
        return 0
    fi
    pct=$(( used * 100 / quota ))
    local used_gib=$(( used / 1073741824 )) quota_gib=$(( quota / 1073741824 ))
    echo "Home quota: ${used_gib} GiB of ${quota_gib} GiB used (${pct}%) on ${dataset}"

    local abort_pct="${NIGHTLY_QUOTA_ABORT_PCT}" warn_pct="${NIGHTLY_QUOTA_WARN_PCT}"
    if (( pct < warn_pct || warn_pct == 0 )) && (( pct < abort_pct || abort_pct == 0 )); then
        return 0
    fi

    # Where the space is: the enroot layer cache has been the culprit. Bounded so the check stays quick.
    local enroot_size
    enroot_size=$(timeout 30 du -sh "${HOME}/.cache/enroot" 2>/dev/null | cut -f1 || true)
    local detail="${used_gib}/${quota_gib} GiB (${pct}%) of the home quota on \`$(hostname)\` is used"
    detail+="; ~/.cache/enroot is ${enroot_size:-unknown}. Prune it, e.g. \`find ~/.cache/enroot -type f -mtime +3 -delete\`."

    if (( abort_pct > 0 && pct >= abort_pct )); then
        echo_warning "Home quota at ${pct}% (abort level ${abort_pct}%) — not starting the nightly"
        post_slack_text ":rotating_light: Nightly not started: ${detail}" --alert || true
        return 1
    fi
    echo_warning "Home quota at ${pct}% (warning level ${warn_pct}%)"
    post_slack_text ":warning: Home quota is nearly full: ${detail}" --alert || true
    return 0
}

cleanup_images() {
    # The layers the pull downloaded into the home enroot cache are not needed once the .sqsh files
    # exist. This runs first and never fails the cleanup, so the image deletion below still happens.
    cleanup_enroot_layers || echo_warning "Enroot layer cleanup failed"

    # IMAGE_DIR is on compute-node-only scratch storage on some clusters, so
    # run the deletion via srun to match how pull_ghcr_image.sh created the files.
    resolve_cluster_variant cpu
    local slurm_args=()
    [[ -n "${CLUSTER_DEFAULT_PARTITION:-}" ]] && slurm_args+=(--partition="${CLUSTER_DEFAULT_PARTITION}")
    [[ -n "${CLUSTER_DEFAULT_ACCOUNT:-}" ]]   && slurm_args+=(--account="${CLUSTER_DEFAULT_ACCOUNT}")
    export COORD_SQSH WORKER_SQSH NIGHTLY_IMAGE_DIR
    srun "${slurm_args[@]}" --nodes=1 --mem=0 --ntasks-per-node=1 \
        bash -c 'rm -f "${COORD_SQSH}" "${WORKER_SQSH}"; rmdir --ignore-fail-on-non-empty "${NIGHTLY_IMAGE_DIR}" 2>/dev/null || true'
}

run_nightly() {
    local output_1k="${RESULTS_BASE}/nightly-${DATE_TAG}/tpch-1k"
    local output_3k="${RESULTS_BASE}/nightly-${DATE_TAG}/tpch-3k"

    echo_success "=== Nightly benchmark starting: ${DATE_TAG} ==="
    echo "  Coordinator image: ${REGISTRY}:${COORD_TAG}"
    echo "  Worker image:      ${REGISTRY}:${WORKER_TAG}"
    echo "  Iterations:        ${ITERATIONS}"

    # Before pulling: the pull itself adds several GB to the home enroot cache.
    check_home_quota

    pull_images

    local first=1
    if [[ " ${NIGHTLY_RUNS} " == *" 1k "* ]]; then
        first=0
        echo ""
        echo "--- 1-node, 4-GPU, tpch-sf1000 ---"
        run_benchmark 1 4 1000 "${output_1k}" || true
        if [[ -f "${output_1k}/benchmark_result.json" ]]; then
            echo "Posting results for tpch-1k..."
            post_results "${output_1k}" "tpch-rs-1000" "${STORAGE_CONFIG_1K}" \
                || echo_warning "Failed to post tpch-1k results"
        else
            echo_warning "SF1000 benchmark produced no results — skipping result posting for tpch-1k"
        fi
    fi

    if [[ " ${NIGHTLY_RUNS} " == *" 3k "* ]]; then
        if [[ ${first} -eq 0 ]]; then
            echo ""
            echo "Waiting ${INTER_RUN_SLEEP}s for UCX ports to be released before next run..."
            sleep "${INTER_RUN_SLEEP}"
        fi
        echo ""
        echo "--- 2-node, 8-GPU (4/node), tpch-sf3000 ---"
        run_benchmark 2 4 3000 "${output_3k}" || true
        if [[ -f "${output_3k}/benchmark_result.json" ]]; then
            echo "Posting results for tpch-3k..."
            post_results "${output_3k}" "tpch-rs-3000" "${STORAGE_CONFIG_3K}" \
                || echo_warning "Failed to post tpch-3k results"
        else
            echo_warning "SF3000 benchmark produced no results — skipping result posting for tpch-3k"
        fi
    fi

    echo ""
    post_slack_summary || echo_warning "Failed to post Slack summary"

    echo ""
    echo_success "=== Nightly benchmark complete: ${DATE_TAG} ==="
}

# run_isolated() isolates a function in a sub-shell with errexit (-e) such that any error
# in the function causes it to return an error code, but will not cause the parent shell
# exit immediately.  Instead if the sub-shell errors out, we will run the cleanup function
# and then optionally run the failure function if an error occurred.
run_isolated() {
    local fn="$1" cleanup_fn="$2" failure_fn="$3"
    local exit_code=0
    set +e
    (set -euo pipefail; "${fn}")
    exit_code=$?
    "${cleanup_fn}" || true
    [[ ${exit_code} -eq 0 ]] || "${failure_fn}" "${exit_code}"
    set -e
}

warn_on_failure() {
    echo_warning "Nightly run FAILED (exit $1) — will retry tomorrow"
    post_slack_summary ":rotating_light: Nightly run aborted (exit $1) — see \`${LOG_FILE}\` on $(hostname)" --alert \
        || echo_warning "Failed to post Slack summary"
}

# ------------------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------------------
trap 'cleanup_images || true; exit 130' INT TERM
while true; do
    [[ "${RUN_NOW}" -eq 1 ]] || sleep_until_next_run
    RUN_NOW=0
    # Global so that warn_on_failure (outside run_nightly's sub-shell) can find the results.
    DATE_TAG=$(date -u +%Y%m%d)
    run_isolated run_nightly cleanup_images warn_on_failure
done
