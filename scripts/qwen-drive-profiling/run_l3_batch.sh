#!/bin/bash
# L3 batch 1: the kernel families that dominate the planner and the fused perception engine.
# Each line is <tag> <kernel regex> <skip> <count> <component>; see run_ncu.sh.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_ncu.sh"

bash "$S" cast ".*SlicTranCastConcReshRepl.*" 5 2 planner
bash "$S" softmax ".*MulAddMaxrSubExpSumDivMul.*" 5 2 planner
bash "$S" tf32gemm ".*tf32gemm.*" 5 2 planner
bash "$S" bf16gemm ".*tensorop_s256x64x16gemm_bf16.*" 5 2 planner
bash "$S" gatherkv ".*gatherPagedKVToHeadMajorKernel.*" 1 2 planner
bash "$S" percep_divmul ".*DivMulReshTranReshCastConcReshMoveMulSumCastResh.*" 1 1 perception
bash "$S" voxelpool ".*voxelPoolKernel.*" 0 1 perception
bash "$S" percep_gemm ".*implicit_gemm_fprop_bf16.*" 5 2 perception
bash "$S" percep_grid ".*CastGrid.*" 1 1 perception
bash "$S" percep_gath ".*ConcGathCastSum.*" 1 1 perception
echo BATCH_DONE
