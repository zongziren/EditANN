#!/usr/bin/env bash
# Run one experiment job whose commands are read from stdin (used by the job scripts in scripts/run/).
# Usage: scripts/common/run_job.sh <kind> <name> <<'EOT' ... EOT
#   <kind>  "timing" (single-thread measurements) or "build" (index construction, ground truth).
#   The job is saved as result/jobs/<kind>/<name>.sh and run from the repository root with
#   bash -euo pipefail; its output goes to result/jobs/<kind>/<name>.log.
# Environment:
#   PIN_TIMING / PIN_BUILD  command prefix for the jobs of that kind, e.g.
#                           PIN_TIMING="numactl --cpunodebind=0 --membind=0" (the paper's timing runs used one
#                           NUMA node on which nothing else ran; builds ran on the other node).
#   RUN_JOB_DRYRUN=1        only write the job file (to submit it with your own scheduler).
set -euo pipefail
cd "$(dirname "$0")/../.."
kind=$1; name=$2
dir=result/jobs/$kind; mkdir -p "$dir"
job=$dir/$name.sh; log=$dir/$name.log
{ echo '#!/usr/bin/env bash'; echo 'set -euo pipefail'; echo "cd \"$PWD\""; cat; } > "$job"
chmod +x "$job"
if [ "${RUN_JOB_DRYRUN:-0}" = 1 ]; then echo "written $job"; exit 0; fi
case $kind in timing) pin=${PIN_TIMING:-} ;; build) pin=${PIN_BUILD:-} ;; *) pin= ;; esac
echo "$(date '+%F %T') start $kind/$name" >&2
if $pin bash "$job" > "$log" 2>&1; then
  echo "$(date '+%F %T') done  $kind/$name" >&2
else
  echo "$(date '+%F %T') FAILED $kind/$name (see $log)" >&2; exit 1
fi
