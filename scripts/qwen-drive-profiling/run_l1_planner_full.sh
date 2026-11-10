#!/bin/bash
# L1 (planner): full nsys trace of a single request (warmup 0 so the NVTX window is the only work).
#
# Outputs:
#   $P/l1_planner.nsys-rep   raw trace (Nsight Systems GUI)
#   $P/l1_planner.sqlite     exported database (analyze_nsys.py / sql/nsys_queries.sql input)
#   $P/l1_planner_profile.json
#   $P/l1_planner.run_full.log
#
# --capture-range=nvtx is intentionally not used: on thor703 it drops CUPTI activity while keeping
# the NVTX markers. Trace everything and cut the window afterwards (analyze_nsys.py does this).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/prof_env.sh"

"$NSYS" profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=0 --force-overwrite=true \
    -o "$P/l1_planner" \
    "$BIN" --engineDir "$ENG/llm" --multimodalEngineDir "$ENG" \
    --inputFile "$INPUT_PLANNER" \
    --outputFile "$P/l1_planner_out.json" --profileOutputFile "$P/l1_planner_profile.json" \
    --encoderCacheBudgetBytes 0 --noiseSeed 5 --warmup 0 --dumpProfile \
    > "$P/l1_planner.run_full.log" 2>&1
rc=$?
echo "L1_PLANNER_FULL_RC=$rc" | tee -a "$P/l1_planner.run_full.log"
if [ $rc -eq 0 ]; then
    "$NSYS" export --type sqlite --force-overwrite=true -o "$P/l1_planner.sqlite" "$P/l1_planner.nsys-rep" \
        >> "$P/l1_planner.run_full.log" 2>&1
    echo "L1_PLANNER_SQLITE_RC=$?" | tee -a "$P/l1_planner.run_full.log"
fi
sync
exit $rc
