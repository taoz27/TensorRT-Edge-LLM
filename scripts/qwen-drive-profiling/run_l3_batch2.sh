#!/bin/bash
# L3 batch 2: the remaining families quoted in the report (TF32 xmma variant, the adaLN/Norm
# fusion body, and two perception layout kernels).
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_ncu.sh"

bash "$S" xmma_tf32 ".*sm80_xmma_gemm_f32f32_tf32f32.*" 5 2 planner
bash "$S" planner_bigfuse ".*AddSqrtDivMulMulCastTranSlic.*" 5 2 planner
bash "$S" percep_reshslic ".*ReshSlicReshMoveTranReshCast.*" 1 1 perception
bash "$S" percep_reshmean ".*ReshMean.*" 1 1 perception
echo BATCH2_DONE
