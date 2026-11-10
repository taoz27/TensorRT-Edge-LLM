#!/bin/bash
# L2 (perception): single-request run against the fused perception engine.
#
# Outputs:
#   $P/l2_perception_profile.json             stage timings + peak memory
#   $P/l2_perception_profile.json.layer.txt   per-layer table (parse_l2.py input)
#   $P/l2_perception_out.json                 perception summary
#   $P/l2_perception_dump/                    raw BEV occupancy / map lattices
#   $P/l2_perception.run.log                  engine / shape log
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/prof_env.sh"

"$BIN" --inputFile "$INPUT_PERCEPTION" \
    --engineDir "$ENG_PERC/llm" --multimodalEngineDir "$ENG_PERC" \
    --outputFile "$P/l2_perception_out.json" --profileOutputFile "$P/l2_perception_profile.json" \
    --perceptionDumpDir "$P/l2_perception_dump" \
    --encoderCacheBudgetBytes 0 --warmup 3 --dumpProfile --enableLayerProfile \
    > "$P/l2_perception.run.log" 2>&1
rc=$?
echo "L2_PERCEPTION_RC=$rc" | tee -a "$P/l2_perception.run.log"
sync
exit $rc
