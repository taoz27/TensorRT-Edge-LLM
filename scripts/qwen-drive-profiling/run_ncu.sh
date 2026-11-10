#!/bin/bash
# L3: hardware counters for one kernel family via Nsight Compute.
#
# usage: run_ncu.sh <tag> <kernel_regex> <launch_skip> <launch_count> <planner|perception>
#
#   tag            output file suffix ($P/l3_<component>/ncu_<tag>.csv)
#   kernel_regex   ncu --kernel-name regex, must match the whole demangled name
#   launch_skip    number of matching launches to skip (warmup / non-target variants)
#   launch_count   number of launches to replay
#   component      selects the engine set and request JSON
#
# Thor (GB10B) exposes no dram__* counters, so memory pressure is read from L2 request bytes
# (lts__t_bytes) plus the compute-memory pipeline throughput.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/prof_env.sh"

if [ $# -ne 5 ]; then
    sed -n '2,10p' "${BASH_SOURCE[0]}" >&2
    exit 2
fi

TAG=$1
KR=$2
SKIP=$3
CNT=$4
COMP=$5

case "$COMP" in
    planner | perception) ;;
    *)
        echo "run_ncu: component must be planner or perception, got '$COMP'" >&2
        exit 2
        ;;
esac

OUT=$P/l3_${COMP}
mkdir -p "$OUT"

M="sm__throughput.avg.pct_of_peak_sustained_elapsed"
M="$M,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
M="$M,sm__warps_active.avg.pct_of_peak_sustained_active"
M="$M,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
M="$M,smsp__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed"
M="$M,smsp__inst_executed_pipe_tensor.sum"
M="$M,lts__t_bytes.sum"
M="$M,gpu__time_duration.sum"
M="$M,launch__registers_per_thread"
M="$M,launch__waves_per_multiprocessor"
M="$M,launch__occupancy_limit_registers"
M="$M,launch__occupancy_limit_warps"
M="$M,launch__shared_mem_per_block_allocated"

if [ "$COMP" = "planner" ]; then
    ARGS="--engineDir $ENG/llm --multimodalEngineDir $ENG --inputFile $INPUT_PLANNER \
--outputFile $OUT/out_$TAG.json --encoderCacheBudgetBytes 0 --noiseSeed 5 --warmup 0"
else
    ARGS="--inputFile $INPUT_PERCEPTION --engineDir $ENG_PERC/llm --multimodalEngineDir $ENG_PERC \
--outputFile $OUT/out_$TAG.json --encoderCacheBudgetBytes 0 --warmup 0"
fi

# shellcheck disable=SC2086 # ARGS is a deliberately word-split flag list
"$NCU" --metrics "$M" --csv --page raw --log-file "$OUT/ncu_$TAG.csv" \
    --kernel-name regex:"$KR" --launch-skip "$SKIP" --launch-count "$CNT" \
    "$BIN" $ARGS > "$OUT/app_$TAG.log" 2> "$OUT/ncu_$TAG.err"
echo "$TAG RC=$?" >> "$OUT/ncu_$TAG.err"
sync
