#!/bin/bash
# L1 (perception): full nsys trace of a single perception request.
#
# Outputs:
#   $P/l1_perception.nsys-rep / $P/l1_perception.sqlite
#   $P/l1_perception_profile.json
#   $P/l1_perception.run_full.log
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/prof_env.sh"

"$NSYS" profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=0 --force-overwrite=true \
    -o "$P/l1_perception" \
    "$BIN" --inputFile "$INPUT_PERCEPTION" \
    --engineDir "$ENG_PERC/llm" --multimodalEngineDir "$ENG_PERC" \
    --outputFile "$P/l1_perception_out.json" --profileOutputFile "$P/l1_perception_profile.json" \
    --perceptionDumpDir "$P/l1_perception_dump" \
    --encoderCacheBudgetBytes 0 --warmup 0 --dumpProfile \
    > "$P/l1_perception.run_full.log" 2>&1
rc=$?
echo "L1_PERCEPTION_FULL_RC=$rc" | tee -a "$P/l1_perception.run_full.log"
if [ $rc -eq 0 ]; then
    "$NSYS" export --type sqlite --force-overwrite=true -o "$P/l1_perception.sqlite" "$P/l1_perception.nsys-rep" \
        >> "$P/l1_perception.run_full.log" 2>&1
    echo "L1_PERCEPTION_SQLITE_RC=$?" | tee -a "$P/l1_perception.run_full.log"
fi
sync
exit $rc
