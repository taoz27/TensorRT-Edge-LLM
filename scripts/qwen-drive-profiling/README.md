# Qwen-Drive 延迟剖析工具链

把 Qwen-Drive（planner + 融合感知）的端到端延迟拆成三层证据，并生成一份自包含 HTML 报告：

| 层 | 工具 | 回答的问题 | 产物 |
|----|------|-----------|------|
| L1 | nsys + NVTX 窗口 | GPU 有没有闲着？时间花在哪些 kernel 族上？ | `l1_*.nsys-rep` / `.sqlite` / `l1_*_analysis.json` |
| L2 | TensorRT `IProfiler`（`LayerProfiler`） | 忙在哪个网络层？ | `l2_*_profile.json` + `.layer.txt` |
| L3 | ncu 硬件计数器 | 那一层为什么慢（算力/带宽/占用率）？ | `l3_*/ncu_<tag>.csv` |

报告由 `gen_report.py` 汇总生成，每个数字都标注来源工具。

## 前置条件

* **板端**：`nsys` 在 PATH 中；`ncu` 一般不在 PATH（本仓库默认用
  `/opt/nvidia/nsight-compute/2025.1.1/ncu`，可用 `QD_NCU` 覆盖）。
* **引擎**：planner 引擎集（`llm/` + `visual/` + `action.engine`）与感知融合引擎已按
  `docs/source/developer_guide/` 的流程构建完成。
* **二进制**：`examples/multimodal/action_inference` 需要开启 NVTX 编译，否则 L1 无法切窗口：

  ```bash
  cmake .. -DTRT_PACKAGE_DIR=$TRT_PACKAGE_DIR -DENABLE_NVTX_PROFILING=ON && make -j$(nproc)
  ```

* 逐层采集要传 `--enableLayerProfile`，该开关要求同时给 `--profileOutputFile`。

## 目录内容

| 文件 | 作用 |
|------|------|
| `prof_env.sh` | 校验并导出所有路径变量，其余脚本 `source` 它 |
| `run_l2_planner.sh` / `run_l2_perception.sh` | L2：单请求跑一遍，产出阶段计时 + 逐层表 |
| `run_l1_planner_full.sh` / `run_l1_perception_full.sh` | L1：全量 `nsys profile`，结尾自动 `nsys export --type sqlite` |
| `run_ncu.sh` | L3：单个 kernel 族的硬件计数器，参数 `<tag> <regex> <skip> <count> <planner\|perception>` |
| `run_l3_batch.sh` / `run_l3_batch2.sh` | L3：报告中引用的 14 组 kernel 族 |
| `analyze_nsys.py` | 从 sqlite 切 NVTX 窗口，输出 kernel/空隙/利用率/GPU Metrics |
| `parse_l2.py` | 逐层表 → 按算子类聚合 |
| `parse_l3.py` | 14 个 ncu CSV → 一份 JSON |
| `gen_report.py` | 生成自包含 HTML 报告 |
| `sql/nsys_queries.sql` | 手工排查用的 sqlite 查询清单 |

## 环境变量

只强制两个变量，其余由部署包布局推导，需要时再覆盖：

```bash
export QD_TEST_DIR=/opt/map/zhaotao/qwen_drive_test      # 部署包根目录（必填）
export QD_PROF_DIR=/opt/map/zhaotao/prof/20261110        # 产物目录（必填，自动创建）
```

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `QD_ENGINE_PLANNER` | `$QD_TEST_DIR/engine_llm-fp8_vit-fp8_planner-bf16` | planner 引擎集 |
| `QD_ENGINE_PERCEPTION` | `$QD_TEST_DIR/engine_fused_perception` | 感知融合引擎 |
| `QD_INPUT_PLANNER` | `$QD_TEST_DIR/data/inputs/vb5_input_direct_board.json` | planner 请求 |
| `QD_INPUT_PERCEPTION` | `$QD_TEST_DIR/perception_test/input.json` | 感知请求 |
| `QD_BIN` | `$QD_TEST_DIR/build/examples/multimodal/action_inference` | 推理二进制 |
| `QD_PLUGIN` | `$QD_TEST_DIR/build/libNvInfer_edgellm_plugin.so` | Edge-LLM 插件 |
| `QD_TRT_LIB_DIRS` | 空 | 追加到 `LD_LIBRARY_PATH` 的库目录（冒号分隔） |
| `QD_NSYS` / `QD_NCU` | `nsys` / `ncu` | 工具路径 |

## 流程

四个阶段互相独立，只通过 `$QD_PROF_DIR` 里的产物衔接。

### 1. L2：阶段计时与逐层归因

```bash
bash scripts/qwen-drive-profiling/run_l2_planner.sh
bash scripts/qwen-drive-profiling/run_l2_perception.sh
```

产物：`l2_{planner,perception}_profile.json`（cudaEvent 阶段耗时、显存峰值）与
`l2_{planner,perception}_profile.json.layer.txt`（逐层表）。

两个脚本都显式传 `--encoderCacheBudgetBytes 0`：关掉 encoder embedding cache，
让每次请求都真正跑 ViT，否则命中缓存时 `vision_encoder` 阶段会变成 0，阶段拆分失真。

### 2. L1：GPU 时间轴

```bash
bash scripts/qwen-drive-profiling/run_l1_planner_full.sh
bash scripts/qwen-drive-profiling/run_l1_perception_full.sh

python3 scripts/qwen-drive-profiling/analyze_nsys.py "$QD_PROF_DIR/l1_planner.sqlite" \
    --range 'QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]' -o "$QD_PROF_DIR/l1_planner_analysis.json"
python3 scripts/qwen-drive-profiling/analyze_nsys.py "$QD_PROF_DIR/l1_perception.sqlite" \
    --range QWEN_DRIVE_PERCEPTION -o "$QD_PROF_DIR/l1_perception_analysis.json"
```

`--warmup 0` 是有意的：窗口按 NVTX 区间切，warmup 只会把 trace 撑大。
脚本用「全量采集 + 事后切窗口」，而不是 `--capture-range=nvtx`——后者在本机 CUPTI 上
只保留 NVTX 标记、丢掉 kernel 活动。

`--range` 必须与二进制里的 NVTX 区间名一致：planner 是
`QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=<n>]`，感知是 `QWEN_DRIVE_PERCEPTION`。

### 3. L3：单 kernel 硬件计数器

```bash
bash scripts/qwen-drive-profiling/run_l3_batch.sh
bash scripts/qwen-drive-profiling/run_l3_batch2.sh

# 单独采某一族
bash scripts/qwen-drive-profiling/run_ncu.sh tf32gemm ".*tf32gemm.*" 5 2 planner
```

ncu 的 `--kernel-name regex:` 对**整个** demangled name 做匹配，所以正则两端都要 `.*`；
`launch-skip` 用来跳过 warmup 与前几个变体形状，`launch-count` 只 replay 代表性子集。

### 4. 汇总与报告

```bash
python3 scripts/qwen-drive-profiling/parse_l2.py \
    --planner "$QD_PROF_DIR/l2_planner_profile.json.layer.txt" \
    --perception "$QD_PROF_DIR/l2_perception_profile.json.layer.txt" \
    -o "$QD_PROF_DIR/l2_categorized.json"

python3 scripts/qwen-drive-profiling/parse_l3.py \
    "$QD_PROF_DIR/l3_planner" "$QD_PROF_DIR/l3_perception" \
    -o "$QD_PROF_DIR/l3_parsed.json"

python3 scripts/qwen-drive-profiling/gen_report.py --data-dir "$QD_PROF_DIR" -o report.html
```

`gen_report.py` 只从数据目录读取上面这些 JSON；`--output` 缺省写到
`<data-dir>/qwen-drive-latency-profiling-report.html`。

> **注意**：报告里的 kernel 族拆分（`FAM`）、阶段拆分（`STAGE`）与 L3 时间表
> （`L3_META` / `L3_TIME`）是 2026-11-10 在 thor703 上实测后写死的结论，不会随输入数据变化。
> 换设备或换引擎后要同步更新这几个常量，否则报告会新旧数据混排。

## 手工排查：sqlite 查询

`sqlite3` 可以直接查导出的库，`sql/nsys_queries.sql` 收录了报告中用到的全部查询：

```bash
sqlite3 -header -column "$QD_PROF_DIR/l1_planner.sqlite" \
  "select text, start, \"end\", (\"end\"-start)/1e6 as dur_ms from NVTX_EVENTS \
   where \"end\" is not null and text is not null order by start;"
```

常用 schema 提醒：

* kernel 名在 `StringIds`，`CUPTI_ACTIVITY_KIND_KERNEL.demangledName` 只是外键，必须 join。
* 拷贝表 `CUPTI_ACTIVITY_KIND_MEMCPY` 的列是 `bytes / copyKind / srcKind / dstKind`，没有 `kind`。
* GPU 采样在 `GPU_METRICS`，指标名要通过 `TARGET_INFO_GPU_METRICS` 映射。

## 度量口径

* **GPU busy 率**：窗口内所有 kernel 区间的并集时长 / 窗口时长。
* **空隙**：按 start 排序后相邻 kernel 的 `start[i+1] − end[i]`，默认阈值 0.5 ms。
* **L2 带宽（派生）**：`lts__t_bytes.sum / gpu__time_duration.sum`。Thor (GB10B)
  没有 `dram__*` 计数器，这是搬运量下界，不是 HBM 实测带宽。
* **逐层耗时**：`LayerProfiler` 跨迭代累加，表尾 `Stage Total` 是总和行，不是一层。
* 逐层采集会显著拖慢推理，**L2/L3 的耗时不能当作端到端基线**，基线用不带
  `--enableLayerProfile` 的 run。

## 已知限制

| 现象 | 原因 / 处理 |
|------|------------|
| `dram__bytes` 等指标报 "invalid or don't have suffixes" | Thor 不暴露 DRAM 计数器，改用 `lts__t_bytes` + `gpu__compute_memory_throughput` |
| `--capture-range=nvtx` 采不到 kernel | 改用全量 trace + 事后按 NVTX 切窗口 |
| ncu 采不到目标 kernel | regex 需要匹配完整名字；用 `nsys` 的 kernel 列表确认拼写后再调 `launch-skip` |
| 逐层表里两个引擎的数据混在一起 | `LayerProfiler` 是全局单例，一次进程只能跑一个引擎做归因 |
| 层名看不懂（`__myl_AddSqrtDivMul...`） | Myelin 把整段 pointwise 融成一个 kernel，名字是算子序列，只能按词推断语义 |
| 跨设备构建的 engine 慢 9–17% | TRT plan 与设备绑定；要拿最优数字必须在目标设备上重建引擎 |
