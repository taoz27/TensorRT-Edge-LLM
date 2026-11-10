-- nsys sqlite post-processing queries for the Qwen-Drive profiling funnel.
--
-- Prerequisite: nsys export --type sqlite -o <out>.sqlite <trace>.nsys-rep
-- Replace :t0 / :t1 with the window bounds (ns) taken from query 1, e.g.
--   sqlite3 l1_planner.sqlite "select start, end from NVTX_EVENTS
--     where text = 'QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=1]'"
--
-- Kernel activity lives in CUPTI_ACTIVITY_KIND_KERNEL. Its demangledName column is a
-- foreign key into StringIds, so every name lookup needs a join.

-- ---------------------------------------------------------------------------
-- 1. Candidate windows: every NVTX range the runtime emits.
--    planner: QWEN_DRIVE_SAMPLE_TRAJECTORY[BS=<n>]   perception: QWEN_DRIVE_PERCEPTION
-- ---------------------------------------------------------------------------
SELECT text, start, "end", ("end" - start) / 1e6 AS dur_ms
  FROM NVTX_EVENTS
 WHERE "end" IS NOT NULL AND text IS NOT NULL
 ORDER BY start;

-- ---------------------------------------------------------------------------
-- 2. Kernel family split inside a window (this is the source of the report's
--    "kernel 族拆分" table: myelin / tf32 gemm / cutlass / fc / other).
--    substr() keeps the fused Myelin prefixes readable without the whole name.
-- ---------------------------------------------------------------------------
SELECT substr(n.value, 1, 26) AS fam, COUNT(*) AS n, ROUND(SUM(k."end" - k.start) / 1e6, 3) AS ms
  FROM CUPTI_ACTIVITY_KIND_KERNEL k
  JOIN StringIds n ON n.id = k.demangledName
 WHERE k.start >= :t0 AND k."end" <= :t1
 GROUP BY fam
 ORDER BY ms DESC;

-- ---------------------------------------------------------------------------
-- 3. Top kernels by name inside a window.
-- ---------------------------------------------------------------------------
SELECT n.value AS kernel, COUNT(*) AS n, ROUND(SUM(k."end" - k.start) / 1e6, 3) AS ms
  FROM CUPTI_ACTIVITY_KIND_KERNEL k
  JOIN StringIds n ON n.id = k.demangledName
 WHERE k.start >= :t0 AND k."end" <= :t1
 GROUP BY kernel
 ORDER BY ms DESC
 LIMIT 30;

-- ---------------------------------------------------------------------------
-- 4. Gaps between consecutive kernels (the stall budget quoted in §3).
--    Only gaps >= 0.5 ms are reported; smaller ones are launch noise.
-- ---------------------------------------------------------------------------
SELECT (k2.start - k1."end") / 1e6 AS gap_ms,
       n1.value AS prev_kernel,
       n2.value AS next_kernel,
       (k1."end" - :t0) / 1e6 AS at_ms
  FROM CUPTI_ACTIVITY_KIND_KERNEL k1
  JOIN CUPTI_ACTIVITY_KIND_KERNEL k2
    ON k2.start = (SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= k1."end")
  JOIN StringIds n1 ON n1.id = k1.demangledName
  JOIN StringIds n2 ON n2.id = k2.demangledName
 WHERE k1.start >= :t0 AND k2."end" <= :t1 AND (k2.start - k1."end") > 500000
 ORDER BY gap_ms DESC;

-- ---------------------------------------------------------------------------
-- 5. Copies inside a window. The columns are bytes / copyKind / srcKind / dstKind;
--    there is no "kind" column, and copyKind 1 = HtoD, 2 = DtoH, 8 = DtoD on CUDA 12.
-- ---------------------------------------------------------------------------
SELECT copyKind, COUNT(*) AS n, ROUND(SUM(bytes) / 1e6, 3) AS mb
  FROM CUPTI_ACTIVITY_KIND_MEMCPY
 WHERE start >= :t0 AND "end" <= :t1
 GROUP BY copyKind;

-- ---------------------------------------------------------------------------
-- 6. GPU metric series available on this device, with the in-window mean.
--    Thor (GB10B) exposes no dram__* counters; the throttling / utilization series
--    are what the report uses as the Roofline axes proxies.
-- ---------------------------------------------------------------------------
SELECT m.metricName,
       COUNT(*) AS n,
       ROUND(AVG(g.value), 3) AS mean,
       ROUND(MAX(g.value), 3) AS max
  FROM GPU_METRICS g
  JOIN TARGET_INFO_GPU_METRICS m ON m.metricId = g.metricId
 WHERE g.timestamp >= :t0 AND g.timestamp <= :t1 AND g.value IS NOT NULL
 GROUP BY m.metricName
 ORDER BY m.metricName;

-- ---------------------------------------------------------------------------
-- 7. Utilisation timeline (kernel time per 10 ms bin) is NOT expressed in SQL:
--    clipping intervals per bin needs a join the analyser does in a few lines.
--    Use:  python3 analyze_nsys.py <db> --range <name> -o <out>.json --bin-ms 10
--    and read bins_util_pct from the result.
-- ---------------------------------------------------------------------------
