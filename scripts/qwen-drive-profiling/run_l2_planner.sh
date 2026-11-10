#!/bin/bash
# L2 (planner): single-request run that produces the cudaEvent stage profile and, with
# --enableLayerProfile, the TensorRT per-layer table.
#
# Outputs:
#   $P/l2_planner_profile.json             stage timings + peak memory
#   $P/l2_planner_profile.json.layer.txt   per-layer table (parse_l2.py input)
#   $P/l2_planner_out.json                 planner trajectories
#   $P/l2_planner.run.log                  engine / shape log
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/prof_env.sh"

"$BIN" --engineDir "$ENG/llm" --multimodalEngineDir "$ENG" \
    --inputFile "$INPUT_PLANNER" \
    --outputFile "$P/l2_planner_out.json" --profileOutputFile "$P/l2_planner_profile.json" \
    --encoderCacheBudgetBytes 0 --noiseSeed 5 --warmup 3 --dumpProfile --enableLayerProfile \
    > "$P/l2_planner.run.log" 2>&1
rc=$?
echo "L2_PLANNER_RC=$rc" | tee -a "$P/l2_planner.run.log"
sync
exit $rc
