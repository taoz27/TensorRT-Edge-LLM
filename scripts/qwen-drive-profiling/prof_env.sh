#!/bin/bash
# Shared environment for the Qwen-Drive latency profiling scripts.
#
# Source this file from the other scripts; do not execute it directly.
#
# Required:
#   QD_TEST_DIR   Deployment bundle root on the target (holds build/, engine dirs and input JSONs).
#   QD_PROF_DIR   Output directory for all profiling artifacts. Created if missing.
#
# Optional (defaults are derived from QD_TEST_DIR; override when the bundle layout differs):
#   QD_ENGINE_PLANNER     planner engine set        default: $QD_TEST_DIR/engine_llm-fp8_vit-fp8_planner-bf16
#   QD_ENGINE_PERCEPTION  perception fusion engine  default: $QD_TEST_DIR/engine_fused_perception
#   QD_INPUT_PLANNER      planner request JSON      default: $QD_TEST_DIR/data/inputs/vb5_input_direct_board.json
#   QD_INPUT_PERCEPTION   perception request JSON   default: $QD_TEST_DIR/perception_test/input.json
#   QD_BIN                inference binary          default: $QD_TEST_DIR/build/examples/multimodal/action_inference
#   QD_PLUGIN             Edge-LLM plugin .so       default: $QD_TEST_DIR/build/libNvInfer_edgellm_plugin.so
#   QD_TRT_LIB_DIRS       extra colon-separated lib dirs prepended to LD_LIBRARY_PATH
#   QD_NSYS               nsys executable           default: nsys (from PATH)
#   QD_NCU                ncu executable            default: ncu  (Nsight Compute is not always on PATH)

if [ -z "${QD_TEST_DIR:-}" ] || [ -z "${QD_PROF_DIR:-}" ]; then
    echo "prof_env: QD_TEST_DIR and QD_PROF_DIR must be set" >&2
    exit 1
fi

export E=$QD_TEST_DIR
export P=$QD_PROF_DIR
export ENG=${QD_ENGINE_PLANNER:-$E/engine_llm-fp8_vit-fp8_planner-bf16}
export ENG_PERC=${QD_ENGINE_PERCEPTION:-$E/engine_fused_perception}
export INPUT_PLANNER=${QD_INPUT_PLANNER:-$E/data/inputs/vb5_input_direct_board.json}
export INPUT_PERCEPTION=${QD_INPUT_PERCEPTION:-$E/perception_test/input.json}
export BIN=${QD_BIN:-$E/build/examples/multimodal/action_inference}
export PLUGIN=${QD_PLUGIN:-$E/build/libNvInfer_edgellm_plugin.so}
export NSYS=${QD_NSYS:-nsys}
export NCU=${QD_NCU:-ncu}

export EDGELLM_PLUGIN_PATH=$PLUGIN
if [ -n "${QD_TRT_LIB_DIRS:-}" ]; then
    export LD_LIBRARY_PATH=$QD_TRT_LIB_DIRS:$LD_LIBRARY_PATH
fi

for f in "$BIN" "$PLUGIN"; do
    if [ ! -e "$f" ]; then
        echo "prof_env: missing $f" >&2
        exit 1
    fi
done

mkdir -p "$P"
