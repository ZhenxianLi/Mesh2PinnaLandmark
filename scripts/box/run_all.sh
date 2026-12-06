#!/usr/bin/env bash
# Every phase of the runs on the rented machine, in order (scripts/box/jobs.py lists them). Rerunning resumes:
# scripts/box/queue.py skips the jobs whose marker exists. The CPU-only synthetic pools are built while the GPU
# trains the crop-pose groups and the prior-free members. Run it in the background and follow the log:
#   PUSH_RESULTS=1 nohup bash scripts/box/run_all.sh > /dev/null 2>&1 &
#   tail -f "$(python -c 'from pinna205.config import RUNS_DIR; print(RUNS_DIR / "logs")')/run_all.log"
# GPU_SLOTS (default 4) sets the number of trainings that share the GPU, IMAGE_SLOTS (default 1) that of the
# image trainings: one of them takes up to 14 GB of GPU memory and keeps a 24 GB card busy, and a second one
# beside it ran out of memory. CPUS (default: the CPU quota of the container, else nproc) and
# MEM_GB (default: its memory limit) set the CPU workers: one per CPU and at most one per 2 GB, an estimate for
# a stage-A registration or a synthetic ear (WORKERS overrides). With PUSH_RESULTS=1 the small results are
# pushed to the branch
# box-results after the main stages (scripts/box/push_results.sh), and with the logs under the label
# "stopped" when a phase fails; a failed push is logged and the runs go on.
# The phases can be shared between two machines: SKIP_PHASES leaves the named phases out, ONLY_PHASES runs
# only the named ones (space-separated names), e.g. the CPU-only phases on a second machine:
#   ONLY_PHASES="cache asm asm_collect learning_corr learning_stage_a"
# and SKIP_PHASES with the same names on the GPU machine. A phase itself can be shared: JOBS_KEEP, an extended
# regular expression, keeps only the jobs whose names match it, e.g. JOBS_KEEP='^surface_(pre|canon)_' on one
# machine and JOBS_KEEP='^surface_can(hm|pre)_' on the other.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
cd "$HERE"
PY=${PY:-python3}

# CPUs this container may use: a rented share of a larger machine sees all of its CPUs in nproc, while its
# cgroup quota allows fewer
cpus() {
  local n quota period
  n=$(nproc)
  if read -r quota period 2> /dev/null < /sys/fs/cgroup/cpu.max && [ "$quota" != max ]; then
    quota=$(( (quota + period - 1) / period ))
  elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
    period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "$quota" -gt 0 ] && quota=$(( (quota + period - 1) / period ))
  fi
  if [ "${quota:-0}" -gt 0 ] 2> /dev/null && [ "$quota" -lt "$n" ]; then n=$quota; fi
  echo "$n"
}
CPUS=${CPUS:-$(cpus)}

# memory of the container in GB: its cgroup limit when it has one, else that of the machine
mem_gb() {
  local lim
  lim=$(cat /sys/fs/cgroup/memory.max 2> /dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes \
        2> /dev/null || echo max)
  if [ "$lim" != max ] && [ "$lim" -lt $(( 1 << 50 )) ] 2> /dev/null; then
    echo $(( lim >> 30 ))
  else
    awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo
  fi
}
MEM_GB=${MEM_GB:-$(mem_gb)}
WORKERS=${WORKERS:-$(( CPUS < MEM_GB / 2 ? CPUS : MEM_GB / 2 ))}
[ "$WORKERS" -ge 1 ] || WORKERS=1
GPU_SLOTS=${GPU_SLOTS:-4}
IMAGE_SLOTS=${IMAGE_SLOTS:-1}
LOG=$($PY -c 'from pinna205.config import RUNS_DIR; print(RUNS_DIR / "logs")')
mkdir -p "$LOG"
exec >> "$LOG/run_all.log" 2>&1

wanted() {
  case " ${SKIP_PHASES:-} " in *" $1 "*) return 1 ;; esac
  [ -z "${ONLY_PHASES:-}" ] && return 0
  case " $ONLY_PHASES " in *" $1 "*) return 0 ;; esac
  return 1
}

# run PHASE SLOTS THREADS_PER_JOB
run() {
  if ! wanted "$1"; then
    echo "== $(date -u +%FT%TZ) phase $1 left out"
    return 0
  fi
  echo "== $(date -u +%FT%TZ) phase $1 ($2 slots, $3 threads per job)"
  $PY scripts/box/jobs.py "$1" --workers "$WORKERS" > "$LOG/jobs_$1.txt"
  if [ -n "${JOBS_KEEP:-}" ]; then
    awk -v re="$JOBS_KEEP" '/^#/ || $1 ~ re' "$LOG/jobs_$1.txt" > "$LOG/jobs_$1.txt.keep"
    mv "$LOG/jobs_$1.txt.keep" "$LOG/jobs_$1.txt"
  fi
  $PY scripts/box/queue.py "$LOG/jobs_$1.txt" --slots "$2" --threads "$3"
}

push() {
  if [ "${PUSH_RESULTS:-0}" = 1 ]; then
    bash scripts/box/push_results.sh "$1" || echo "push of $1 failed; the runs go on"
  fi
}

stopped() {
  local status=$?
  if [ "$status" -ne 0 ]; then
    echo "== $(date -u +%FT%TZ) stopped with status $status; see the job logs and queue_<phase>.json"
    push stopped
  fi
}
trap stopped EXIT

echo "== $(date -u +%FT%TZ) run_all on $(hostname): $CPUS CPUs, $MEM_GB GB, $WORKERS CPU workers," \
     "$GPU_SLOTS GPU slots ($IMAGE_SLOTS for images), left out: ${SKIP_PHASES:-none}, only: ${ONLY_PHASES:-all}"
GPU_THREADS=$(( CPUS / (GPU_SLOTS + 1) > 0 ? CPUS / (GPU_SLOTS + 1) : 1 ))
# synthetic ears next to the GPU trainings: the CPUs these leave, and the memory (about 4 GB per training)
SYNTH_SLOTS=$(( CPUS - GPU_SLOTS < (MEM_GB - 4 * GPU_SLOTS) / 2 ? CPUS - GPU_SLOTS : (MEM_GB - 4 * GPU_SLOTS) / 2 ))
[ "$SYNTH_SLOTS" -ge 1 ] || SYNTH_SLOTS=1
FOLD_SLOTS=$(( CPUS < 5 ? CPUS : 5 ))                 # CPU phases with one job per fold
FOLD_THREADS=$(( CPUS / FOLD_SLOTS ))
# the jobs of cache, prep and the stage-A learning curves spread over WORKERS processes, one BLAS thread each
run cache 1 1
run prep 1 1
push prep
run synthetic "$SYNTH_SLOTS" 1 &
SYNTH=$!
run image1 "$IMAGE_SLOTS" "$GPU_THREADS"
run surface1 "$GPU_SLOTS" "$GPU_THREADS"
wait "$SYNTH"
run image2a 1 "$CPUS"
run image2 "$IMAGE_SLOTS" "$GPU_THREADS"
run image3 1 "$CPUS"
run image1_alt "$IMAGE_SLOTS" "$GPU_THREADS"
run image2a_alt 1 "$CPUS"
run image2_alt "$IMAGE_SLOTS" "$GPU_THREADS"
run image3_alt 1 "$CPUS"
run image_adopt 1 "$CPUS"
run image_bundle 1 "$CPUS"
push image
run pretrain "$GPU_SLOTS" "$GPU_THREADS"
run repair 1 "$CPUS"
run surface2 "$GPU_SLOTS" "$GPU_THREADS"
run surface3 1 "$CPUS"
push surface
run fusion 1 "$CPUS"
push fusion
run pointnet "$GPU_SLOTS" "$GPU_THREADS"
run asm "$FOLD_SLOTS" "$FOLD_THREADS"
run pointnet_collect 1 "$CPUS"
run asm_collect 1 "$CPUS"
push baselines
run ablation "$GPU_SLOTS" "$GPU_THREADS"
run ablation_merge 1 "$CPUS"
run learning "$GPU_SLOTS" "$GPU_THREADS"
run learning_merge 1 "$CPUS"
run learning_corr 1 1
run learning_stage_a 1 1
push final
echo "== $(date -u +%FT%TZ) all phases done"
