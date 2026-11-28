---
title: "GROUP BY and JOIN on a six-gigabyte consumer GPU: an in-memory and out-of-core performance study against a multi-threaded CPU engine"
short_title: "GROUP BY and JOIN on a consumer GPU"
keywords: GPU query processing; Grouped aggregation; Hash join; Out-of-core processing; CUDA streams; Performance evaluation
---

# Abstract

Most published measurements of GPU database operators use data-centre accelerators. We ask what an older consumer card can still deliver for the two operators that dominate analytical queries, grouped aggregation and equi-join, when the comparison is a multi-threaded CPU engine running on the same laptop. On an NVIDIA GTX 1660 Ti (6 GB, PCIe 3.0) we compare GPU implementations with DuckDB using 12 threads, from 1 to 100 million rows, and we separate end-to-end time, including host-device copies, from kernel-only time. For GROUP BY+SUM with 50,000 groups the GPU is {{m:gb50_tr_min}}-{{m:gb50_tr_max}} times faster end-to-end and {{m:gb50_co_min}}-{{m:gb50_co_max}} times faster on resident data; for a sort-merge JOIN the end-to-end gain is {{m:jn_str_min}}-{{m:jn_str_max}} times. The advantage shrinks with skewed keys ({{m:sk_co_min}}-{{m:sk_co_max}} times on resident data) and is lost for TPC-H Q1 with five separate aggregations; fusing them into one pass gives {{m:q1_fus_co_min}}-{{m:q1_fus_co_max}} times on resident data but {{m:q1_fus_tr_min}}-{{m:q1_fus_tr_max}} times end-to-end. For inputs larger than device memory, double-buffered CUDA kernels compiled at run time make GROUP BY+SUM over 440 million rows {{m:oog_vsduck}} times faster than DuckDB (three runs each; {{m:oog8_vsduck}}-{{m:oog4_vsduck}} across sessions) and a hash join over 900 million keys {{m:ooj_vsduck}} times faster, with zero result mismatches. We also document two measurement traps: a GPU clock that does not fully recover after phases without GPU work, which slowed kernels by up to {{m:clk_ratio}} times, and an unneeded ORDER BY that inflated the CPU baseline {{m:ob_ratio}} times. The operators are standard; the contribution is the measurement, its limits, and a public artefact.

# Introduction {#sec:intro}

Grouped aggregation and equi-join account for much of the work in analytical SQL. Both have been studied on GPUs for nearly two decades [@he2008joins; @he2009coprocessing; @kaldewey2012revisited], and recent work has pushed their performance on data-centre GPUs much further [@sioulas2019hashjoins; @lutz2022triton; @wu2025gpujoins]. At the same time, the analysis of whole relational workloads on modern GPUs has shown that the interconnect between host and device often decides the result [@kabic2025interconnect; @yuan2013yinyang].

Many readers who could use GPU acceleration for analytics do not own an A100 or an H100. They own a laptop or a desktop with a consumer card of a few gigabytes, attached over PCIe 3.0 or 4.0, next to a multi-core CPU that already runs a fast vectorised engine such as DuckDB [@raasveldt2019duckdb]. For that reader the question is not how close a GPU operator comes to its hardware peak, but whether moving a GROUP BY or a JOIN to the card is worth the copy, and when it stops being worth it. The studies we reviewed answer this only indirectly: many GPU operator papers compare against other GPU implementations or against CPU operator libraries on server-class machines, and the interconnect study of Kabić et al. [@kabic2025interconnect] varies GPUs and links but has no CPU engine as a baseline.

This paper reports a performance study on one such machine: an NVIDIA GeForce GTX 1660 Ti with 6 GB of memory on a PCIe 3.0 x16 link, inside a laptop whose 6-core, 12-thread CPU runs DuckDB. We measure GROUP BY+SUM and an equi-join from 1 to 100 million rows, vary the number of groups, add multi-key, skewed and TPC-H Q1 workloads, and then process inputs larger than device memory with chunked, double-buffered kernels. We report end-to-end times that include host-device copies separately from kernel-only times, check every GPU result against DuckDB or an independent oracle, and keep the runs in which the comparison went against the GPU.

We state the scope plainly. The in-memory GPU operators are built from standard primitives: a weighted `bincount` (scatter-add) from CuPy for aggregation, a binary-search sort-merge join, and an open-addressing hash join written as two short CUDA kernels. None of them is a new algorithm, and data-centre studies already show what optimised operators achieve [@wu2025gpujoins]. Our contributions are:

- an end-to-end and kernel-only comparison of a 2019 consumer GPU against a 12-thread CPU engine on the same machine, for GROUP BY+SUM and JOIN, across input size and number of groups (Sections @ref(sec:res-gb) and @ref(sec:res-join));
- evidence of where the advantage collapses: skewed keys, and a multi-aggregate TPC-H query, which gains nothing end-to-end even with its aggregates fused (Section @ref(sec:res-work));
- an out-of-core path for inputs larger than device memory, written against the CUDA Driver API with run-time compilation, whose overlap of copies and kernels is measured against a single-stream baseline and against DuckDB (Section @ref(sec:res-ooc));
- two measurement pitfalls that change reported speedups by factors of three to four on this class of machine, with the experiments that isolate them (Section @ref(sec:res-pitfalls)), and a public artefact with the scripts that regenerate every number in this paper.

# Background and related work {#sec:related}

**GPU joins and aggregation.** He et al. built early relational joins and a query co-processor on graphics hardware [@he2008joins; @he2009coprocessing]. Kaldewey et al. used a unified address space to run hash joins directly from CPU memory at PCIe speed [@kaldewey2012revisited], and Rui et al. re-evaluated GPU join algorithms seven years later and reported up to 20 times end-to-end speedup over an optimised CPU version [@rui2015joinrevisit]. Hardware-conscious radix-partitioned hash joins [@sioulas2019hashjoins] and joins whose state exceeds GPU memory over fast interconnects [@lutz2022triton] show how far the join can be tuned on server hardware; CPU counterparts follow the same tuning logic [@balkesen2013hashjoins]. Wu, Koutsoukos and Alonso revisit GPU joins and grouped aggregations on an A100, reduce random accesses, and optimise hash- and sort-based group-by implementations [@wu2025gpujoins]. Our hash join is a single-pass open-addressing table and our aggregation is a scatter-add; we use them as representative simple implementations, not as competitors to these designs.

**GPU versus CPU for analytics.** Yuan et al. studied data-warehousing queries on GPUs and framed the central problem as the gap between fast kernel execution and slow data transfer [@yuan2013yinyang]. Shanbhag et al. compared GPUs and CPUs with a model-based approach and the Crystal library, finding speedups near the memory-bandwidth ratio for selection, projection and sorting but smaller ones for joins [@shanbhag2020study]. Co-processor systems address operator placement and memory pressure on the device [@bress2016robust; @heimel2013ocelot] and fuse operators into single kernels to reduce data movement [@funke2018pipelined], and Cao et al. characterise complete GPU database systems, including the host-to-device transfer cost of cold execution [@cao2023gpudb]. Sirius integrates GPU execution into DuckDB and reports cost-efficiency gains over CPU-only DuckDB on TPC-H and ClickBench [@yogatama2026sirius], and Yong and Teh compare DuckDB with BlazingSQL and RAPIDS cuDF on 22 TPC-H queries using V100 and A10G GPUs [@yong2025icsima]. A GPU-versus-DuckDB comparison is therefore not new in itself. These systems target server GPUs; our study fixes the hardware at the low end and asks how much of the known behaviour survives there.

**Interconnects.** Kabić et al. measure TPC-H, H2O-G and ClickBench on four configurations (PCIe 3.0 with an A100, PCIe 5.0 with an H100, an NVLink-attached H200, and PCIe 4.0 with an RTX 3090) and model further GPU-link combinations [@kabic2025interconnect]. They report that data transfers dominate on slow links. Our study differs in three respects that we treat as its delimitation, not as novelty of the question: the GPU is an older 6 GB laptop part on PCIe 3.0; the baseline is a multi-threaded CPU engine on the same machine, which their study does not include; and we process inputs larger than device memory. For orientation only, their H2O-G query Q2 (10,000 groups over 10^8 rows) takes {{m:kab_q2_a100}} ms of compute on the A100 and {{m:kab_q2_3090}} ms on the RTX 3090; Section @ref(sec:res-gb) explains why our kernel-only time for a superficially similar aggregation cannot be compared with these numbers.

# Experimental setup {#sec:setup}

## Platform

Table @ref(tab:setup) lists the machine and software. The GPU and the CPU share one laptop, so the CPU engine and the GPU pipeline read the same input from the same host memory. GPU clocks were not locked, because locking requires administrator rights that we did not use; Section @ref(sec:res-pitfalls) shows why this matters.

::: table tab:setup | tables/tab_setup.tex
Hardware and software used for every experiment.
:::

## Data and queries

Synthetic inputs are generated with NumPy (`default_rng(42)`). For GROUP BY+SUM, keys are uniform 64-bit integers in [0, G) and values are uniform doubles; the query is `SELECT k, SUM(v) FROM t GROUP BY k`. The main sweep uses G = 50,000 groups at 1, 5, 20, 50 and 100 million rows; a second sweep uses G = 10,000, and a cardinality sweep at 20 million rows uses G = 1,000, 10,000, 50,000 and 500,000. Workload variants are a two-key GROUP BY (1,000 by 50 values, 50,000 combined groups), a Zipf-distributed key with exponent {{m:sk_s}} over 50,000 groups, in which the five most frequent groups carry {{m:sk_top5}}% of the probability mass, and TPC-H Q1 at scale factors 1 and 10, with `lineitem` generated by DuckDB's own `tpch` extension ({{m:q1_sf1_rows}} and {{m:q1_sf10_rows}} rows).

For JOIN, a dimension table holds 50,000 distinct sorted keys drawn from [0, 500,000) with an integer attribute; fact keys are drawn from the dimension keys. The query is a left join that returns, for every fact row, its row id and the matching attribute. A separate correctness set of {{m:jn_chk_n}} fact keys is drawn from the whole key space, so that most of them ({{m:jn_chk_unm}}) have no match.

## Engines

**CPU.** DuckDB {{m:env_duckdb}} runs with 12 threads in the same process. In the in-memory sweeps it reads a pandas data frame, and the timed interval covers query execution and fetching the result as NumPy arrays. TPC-H Q1 runs on DuckDB's own `lineitem` table, created by `CALL dbgen`, and its four result rows are fetched as Python tuples; the GPU side receives the same columns, fetched once as NumPy arrays outside the timed interval. The out-of-core aggregation reads NumPy arrays registered with DuckDB and fetches its result as NumPy arrays. The out-of-core join is the exception: its timed query materialises the row-level result as a temporary table inside DuckDB (`CREATE TEMP TABLE ... AS SELECT`) and fetches nothing, because fetching the 900-million-row result into a NumPy array beside the 7.2 GB input ran out of host memory. The timed JOIN query has no ORDER BY clause (Section @ref(sec:res-pitfalls)).

**GPU, in memory.** Aggregation calls CuPy's weighted `bincount`, which performs an atomic scatter-add into a G-element array. The sort-merge join locates each fact key in the sorted dimension keys with `searchsorted` and gathers the attribute. The hash join builds an open-addressing table (load factor 0.5, power-of-two size, multiplicative hashing, linear probing, 64-bit `atomicCAS` on insert) and probes it in a second kernel; both kernels are CUDA C++ compiled at run time through CuPy. A fused TPC-H Q1 kernel computes the four sums and the count in a single pass over `lineitem`, replacing five separate `bincount` calls and two element-wise kernels; the three averages of Q1 are not computed by either engine (Section @ref(sec:res-work)).

**GPU, out of core.** For inputs larger than device memory we bypass CuPy entirely. Kernels are compiled with NVRTC through `ctypes`, and memory, streams and launches are managed through the CUDA Driver API (`cuMemAlloc`, `cuMemHostAlloc`, `cuMemcpyHtoDAsync`, `cuStreamCreate`, `cuLaunchKernel`). The input is cut into chunks of {{m:oog_chunk_rows}} million rows. A one-stream variant copies and processes chunks strictly in sequence; a double-buffered variant uses two pinned host buffers, two device buffers and two streams, so that the copy of chunk i+1 overlaps the kernel on chunk i. For the join, which produces one output row per input row, both the input keys and the output are double-buffered. The aggregation input has 440 million rows (7.04 GB) in {{m:oog_chunks}} chunks; the join input has 900 million fact keys (7.2 GB) in {{m:ooj_chunks}} chunks, against a hash table of {{m:ooj_tableslots}} slots that stays resident. Both inputs exceed the 6 GB of device memory.

## Measurement protocol

Every sweep point runs in a fresh process; points are executed in random order. Each process performs one untimed warm-up of every engine, which also absorbs run-time compilation, followed by five timed repetitions (three for the out-of-core runs, on both engines). We report two GPU times. *End-to-end* time covers host-to-device copies of the inputs, the kernels, and the device-to-host copy of the result. *Kernel-only* time repeats the computation on data already resident on the device; it describes a pipeline in which a previous GPU operator produced the input. For the hash join the kernel-only time also rebuilds the hash table from the 50,000-row dimension arrays. Speedup is the DuckDB mean divided by the GPU mean. Reported standard deviations are population standard deviations (divisor n).

Correctness is checked in every repetition. Aggregation results are compared with DuckDB's result; differences are reported as the maximum absolute difference, which for floating-point sums reflects a different order of additions. Join results are compared, value and match flag, with a dictionary-based oracle that does not reuse the GPU logic.

## Use of AI tools

A large language model assistant (Claude, Anthropic) was used to help write benchmark and analysis scripts and to draft and check the manuscript text against the generated outputs. The authors reviewed the code and text, and every number in the paper is produced by the released scripts from the released run outputs.

# Results {#sec:results}

## GROUP BY+SUM in device memory {#sec:res-gb}

Table @ref(tab:groupby) and Figure @ref(fig:groupby) show the scale sweep. With 50,000 groups the GPU is {{m:gb50_tr_min}}-{{m:gb50_tr_max}} times faster than DuckDB end-to-end and {{m:gb50_co_min}}-{{m:gb50_co_max}} times faster kernel-only. The two numbers differ by an order of magnitude because the copy over PCIe 3.0 dominates the end-to-end time: at 100 million rows DuckDB needs {{m:gb50_100_duck}} ms, the GPU {{m:gb50_100_gputr}} ms end-to-end, and the kernel {{m:gb50_100_gpuco}} ms. The end-to-end advantage also falls as the input grows, from {{m:gb50_tr_max}} to {{m:gb50_tr_min}} times: DuckDB amortises its fixed costs better on large inputs, while the copy grows in proportion to the input. Kernel-only throughput reaches {{m:gb50_tp_max}} billion rows per second. The largest absolute difference from DuckDB's sums is ${{m:gb50_mad_max}}$.

::: table tab:groupby | tables/tab_groupby.tex
GROUP BY+SUM, mean times in ms (population standard deviation) over five repetitions for 50,000 groups, and speedups over DuckDB (end-to-end, e2e, and kernel-only) for 50,000 and 10,000 groups. The two group counts were measured in different sessions; the 20-million-row, 50,000-group point of the cardinality sweep (Figure @ref(fig:card)) comes from the 10,000-group session and differs slightly.
:::

::: figure fig:groupby | figures/fig_groupby_scale.pdf | 0.95
GROUP BY+SUM time against input size for 50,000 and 10,000 groups (log-log). Values are means of five repetitions.
:::

With 10,000 groups the picture changes: end-to-end speedups are only {{m:gb10_tr_min}}-{{m:gb10_tr_max}} and kernel-only speedups {{m:gb10_co_min}}-{{m:gb10_co_max}}. The GPU times are almost unchanged, while DuckDB is much faster with fewer groups. The cardinality sweep (Figure @ref(fig:card)) confirms that the ratio is shaped by the CPU side. At 20 million rows DuckDB needs {{m:card_1000_duck}} ms for 1,000 groups, {{m:card_10000_duck}} ms for 10,000, {{m:card_50000_duck}} ms for 50,000 and {{m:card_500000_duck}} ms for 500,000 groups, while the GPU kernel stays between {{m:card_10000_gpu}} and {{m:card_1000_gpu}} ms up to 50,000 groups and rises to {{m:card_500000_gpu}} ms at 500,000. Kernel-only speedups are therefore {{m:card_1000_co}}, {{m:card_10000_co}}, {{m:card_50000_co}} and {{m:card_500000_co}} times: the peak at 50,000 groups is a slow point of the CPU engine at this cardinality rather than a sweet spot of the GPU. The kernel is slowest at 1,000 groups among the first three settings, consistent with atomic contention when many threads update few counters. End-to-end, the GPU gains only {{m:card_1000_tr}} times at 1,000 groups.

::: figure fig:card | figures/fig_cardinality.pdf | 0.55
GROUP BY+SUM time against the number of groups at 20 million rows.
:::

At 100 million rows and 10,000 groups the kernel takes {{m:gb10_100_co}} ms ({{m:gb10_100_tp}} billion rows per second). This is lower than the {{m:kab_q2_a100}} ms reported for H2O-G Q2 on an A100 [@kabic2025interconnect], but the two numbers do not measure the same thing: Q2 groups by two string columns inside a full engine, whereas our kernel adds doubles into an array indexed by pre-encoded integer keys already in device memory. Operator times measured inside complete engines include work that a bare kernel omits, so the comparison does not show that the consumer card is faster than an A100. End-to-end, the same aggregation takes {{m:gb10_100_tr}} ms on our machine, against {{m:gb10_100_duck}} ms for DuckDB.

## JOIN in device memory {#sec:res-join}

Table @ref(tab:join) and Figure @ref(fig:join) report the join sweep. End-to-end, the sort-merge join is {{m:jn_str_min}}-{{m:jn_str_max}} times faster than DuckDB and the hash join {{m:jn_htr_min}}-{{m:jn_htr_max}} times; the hash join's end-to-end time includes building its table. Kernel-only, the speedups are {{m:jn_sco_min}}-{{m:jn_sco_max}} times for sort-merge and {{m:jn_hco_min}}-{{m:jn_hco_max}} times for the hash join. Both GPU joins returned zero mismatches against the oracle over all scales and repetitions, and in the separate check they reported exactly the {{m:jn_chk_unm}} unmatched keys of {{m:jn_chk_n}}.

::: table tab:join | tables/tab_join.tex
JOIN, mean times in ms over five repetitions (population standard deviation in parentheses) and speedups over DuckDB for the hash join and the sort-merge (SM) join.
:::

::: figure fig:join | figures/fig_join_scale.pdf | 0.55
JOIN time against the number of fact rows. The two outliers (hash join at 20 million rows, sort-merge at 100 million rows) are attributed to the GPU clock state discussed in Section @ref(sec:res-pitfalls).
:::

Two points in the sweep stand out, and both carry large standard deviations: the hash join at 20 million rows ({{m:jn20_hash}} ms, standard deviation {{m:jn20_hash_sd}} ms) and the sort-merge join at 100 million rows ({{m:jn100_sort}} ms, standard deviation {{m:jn100_sort_sd}} ms). At 100 million rows the hash join is {{m:jn100_ratio}} times faster than sort-merge in this sweep, which agrees with the O(1) expected probe cost against O(log n) binary search, but the size of the gap is inflated by the sort-merge outlier. Section @ref(sec:res-pitfalls) reproduces the same pattern in isolation, so both outliers are most likely caused by the GPU clock state rather than by the algorithms. With the outliers set aside, the two joins take similar time up to 50 million rows ({{m:jn1_hash}} against {{m:jn1_sort}} ms at 1 million rows, {{m:jn50_hash}} against {{m:jn50_sort}} ms at 50 million).

## Workloads beyond one key and one sum {#sec:res-work}

Table @ref(tab:work) summarises three departures from the uniform single-key benchmark. A two-key GROUP BY that encodes both keys into one combined key performs like the single-key case: kernel-only speedups are {{m:mk_co_min}}-{{m:mk_co_max}} times.

Skew changes the result. With Zipf-distributed keys the kernel-only advantage falls to {{m:sk_co_min}}-{{m:sk_co_max}} times and the end-to-end advantage to {{m:sk_tr_min}}-{{m:sk_tr_max}} times, against more than 60 times for uniform keys at the same cardinality. DuckDB becomes faster on skewed data, and the GPU kernel becomes slower, because thousands of threads issue atomic additions to the same few counters. A scatter-add aggregation without privatised partial results is therefore a poor fit for skewed keys on this card.

::: table tab:work | tables/tab_workload.tex
Workload variants: DuckDB time and kernel-only GPU time, mean (population standard deviation) in ms over five repetitions, and speedups (end-to-end and kernel-only). Rows within each TPC-H pair come from two sessions, so their DuckDB times differ; the fused rows come from the corrected re-run of Section @ref(sec:res-work).
:::

TPC-H Q1 filters `lineitem` by ship date and groups by two flag columns into four groups. The full query computes four sums, three averages and a count; our variant computes the four sums and the count on both engines and omits the three averages, and with them the sum of `l_discount` that only the average discount needs. Implemented as five separate `bincount` calls, the GPU loses to DuckDB at both scale factors: {{m:q1_sf1_unf_co}} times at SF 1 and {{m:q1_sf10_unf_co}} times at SF 10 kernel-only, and {{m:q1_sf1_unf_tr}} and {{m:q1_sf10_unf_tr}} times end-to-end. The ratio worsens with scale, so the loss is not a fixed start-up cost: each call reads the input again, while DuckDB computes all aggregates in one vectorised pass. A fused kernel that computes every aggregate in one pass is {{m:q1_sf1_fus_co}} times faster than DuckDB kernel-only at SF 1 and {{m:q1_sf10_fus_co}} times at SF 10, but end-to-end it does not gain ({{m:q1_sf1_fus_tr}} and {{m:q1_sf10_fus_tr}} times; one slow copy repetition decides the SF 1 value), because the copy of the six input columns dominates. The first measurement of the fused kernel reported identical end-to-end and kernel-only ratios at SF 1 ({{m:q1_sf1_fus0_tr}} and {{m:q1_sf1_fus0_co}} times); its kernel-only pass re-uploaded the inputs, so it still contained the copies. The fused rows of Table @ref(tab:work) come from a corrected re-run with the inputs resident, made while a virtual machine ran unrelated jobs (total CPU utilisation {{m:q1_bg_cpu_min}}-{{m:q1_bg_cpu_max}}%, Section @ref(sec:res-ooc)). An earlier corrected run under heavier load gave {{m:q1_sf1_fus8_co}} and {{m:q1_sf10_fus8_co}} times kernel-only and {{m:q1_sf1_fus8_tr}} and {{m:q1_sf10_fus8_tr}} times end-to-end. The SF 10 kernel time was stable within the session (coefficient of variation {{m:q1_sf10_fus_cv}}%) but differed between the two sessions, as the clock-state effect of Section @ref(sec:res-pitfalls) would predict, so the fused kernel-only ratios are not stable factors; the end-to-end ratios stay near one in both. Sums agree with DuckDB to within floating-point rounding.

## Inputs larger than device memory {#sec:res-ooc}

Table @ref(tab:ooc) and Figure @ref(fig:ooc) report the out-of-core runs. For GROUP BY+SUM over 440 million rows, the one-stream pipeline takes {{m:oog_nv}} s and the double-buffered pipeline {{m:oog_ov}} s, a {{m:oog_ovl}}-times gain from overlapping copies with kernels. DuckDB needs {{m:oog_duck}} s (standard deviation {{m:oog_duck_sd}} s over {{m:oog_duck_n}} runs) for the same query, so the overlapped GPU pipeline is {{m:oog_vsduck}} times faster, at {{m:oog_tp}} million rows per second including every copy; the ratios of the three index-matched repetitions have a mean of {{m:oog_vsduck_pmean}} and a standard deviation of {{m:oog_vsduck_psd}}. The machine was not completely idle: a virtual machine running unrelated jobs used {{m:oog_bg_wsl}} logical cores on average, and total CPU utilisation, including the benchmark's own data generation and DuckDB, averaged {{m:oog_bg_cpu}}%. Two other sessions bracket this result. On an otherwise idle machine, with a single DuckDB run, the ratio was {{m:oog4_vsduck}}; with heavier background load ({{m:oog8_bg_wsl}} logical cores), it fell to {{m:oog8_vsduck}}, mostly because the GPU pipeline slowed, which suggests that the host thread that issues the copies and launches is sensitive to CPU contention. The largest difference from DuckDB's sums is ${{m:oog_mad}}$, identical across the six GPU runs.

::: table tab:ooc | tables/tab_ooc.tex
Out-of-core runs: mean wall-clock times in seconds (standard deviation) over three repetitions on both engines, the gain from overlapping copies with kernels, and the speedup of the double-buffered pipeline over DuckDB. The GROUP BY+SUM row was measured with light background load (about {{m:oog_bg_wsl}} logical cores; Section @ref(sec:res-ooc)). The JOIN baseline materialises the full row-level result inside DuckDB.
:::

::: figure fig:ooc | figures/fig_ooc.pdf | 0.7
Out-of-core GROUP BY+SUM and hash JOIN: DuckDB against one-stream and double-buffered GPU pipelines (seconds).
:::

The join is a harder case for the GPU because it returns one output value per input key, so the device-to-host copy is as large as the input. The one-stream pipeline ({{m:ooj_nv}} s) is slower than DuckDB; double buffering of both input and output brings it to {{m:ooj_ov}} s, a {{m:ooj_ovl}}-times gain. Against DuckDB materialising the same row-level result in its own storage ({{m:ooj_duck}} s, standard deviation {{m:ooj_duck_sd}} s), the overlapped GPU join is {{m:ooj_vsduck}} times faster, and its slowest repetition ({{m:ooj_gpu_slowest}} s) is faster than DuckDB's fastest ({{m:ooj_duck_fastest}} s). The choice of baseline matters: if DuckDB only computes a count and a sum over the join result ({{m:ooj_agg}} s), the GPU pipeline, which still returns every row, is {{m:ooj_vsagg}} times as fast, that is, slower. We report the row-level comparison as the fair one because both sides produce the same output. All GPU join runs returned {{m:ooj_mism}} mismatches, including the sparse-key check.

## Measurement pitfalls {#sec:res-pitfalls}

**GPU clock recovery.** The outliers in the join sweep prompted two experiments. Running the 100-million-row sort-merge kernel {{m:clk_iso_n}} times back to back gave a mean of {{m:clk_iso_mean}} ms with a coefficient of variation of {{m:clk_iso_cv}}%, with the streaming-multiprocessor clock at {{m:clk_boost_mhz}} MHz throughout. Inserting a {{m:clk_slp_s}}-second idle pause before each of {{m:clk_slp_n}} kernel runs (the duration of one DuckDB call at this scale in our earlier protocol, whose query still contained the ORDER BY discussed below; without it the call takes {{m:jn100_duck}} s in the join sweep of Table @ref(tab:join)) dropped the clock to {{m:clk_slp_min_mhz}}-{{m:clk_slp_max_mhz}} MHz during the pause; it recovered only to {{m:clk_after_kernel_mhz}} MHz when the kernel ran, and the mean kernel time rose to {{m:clk_slp_mean}} ms, {{m:clk_ratio}} times slower. A second experiment reproduced the 20-million-row hash-join outlier: 15 isolated repetitions took {{m:a20_iso_min}}-{{m:a20_iso_max}} ms, while with a DuckDB join before each repetition the clock fell from the seventh repetition onward and the kernel took {{m:a20_slow_min}}-{{m:a20_slow_max}} ms. When the benchmark alternates CPU and GPU work, as a hybrid query pipeline does, the card's power management can therefore change kernel-only times by a factor of three or more. We did not correct the sweep data, because the alternation is the realistic usage pattern, but kernel-only speedups from such a protocol should be read with this variance in mind.

A local re-run on the day of writing confirmed the pattern. Re-running the 20-million-row, 50,000-group aggregation point, the first three kernel repetitions averaged {{m:rv_gb_fast_mean}} ms, within {{m:rv_gb_fast_dev}}% of the original {{m:rv_gb_orig}} ms, but the last two took {{m:rv_gb_slow_min}}-{{m:rv_gb_slow_max}} ms, so the five-repetition kernel-only speedup came out at {{m:rv_gb_co}} times instead of {{m:card_50000_co}}, while the end-to-end speedup was {{m:rv_gb_tr}} against {{m:card_50000_tr}} times. Both reference values come from the cardinality-sweep session (Figure @ref(fig:card)), not from Table @ref(tab:groupby), whose separate session gives {{m:gb50_20_co}} and {{m:gb50_20_tr}} times at this point. Re-running the 50-million-row join point gave sort-merge speedups of {{m:rv_jn_str}} times end-to-end and {{m:rv_jn_sco}} times kernel-only, against {{m:rv_jn_str_orig}} and {{m:rv_jn_sco_orig}} in the original sweep, again with {{m:rv_jn_mism}} mismatches.

**An unnecessary ORDER BY in the baseline.** An early version of our DuckDB join query ended with an ORDER BY on the fact row id, so that results could be compared row by row. A separate A/B timing check at 100 million rows, run in its own session, took {{m:ob_with}} s with the clause and {{m:ob_without}} s without it, a {{m:ob_ratio}}-times difference that would have been credited to the GPU; its time without the clause differs slightly from the {{m:jn100_duck}} s of the join sweep because the two were measured in different sessions. The comparison in Table @ref(tab:join) uses the query without the clause and sorts outside the timed interval for the correctness check. We report this because sorting for verification is an easy habit to carry into a timed baseline.

**Utilisation.** Without administrator rights, Nsight Compute counters were not available; `nvidia-smi dmon` sampling at one-second resolution is the only hardware view we have. During repeated 100-million-row kernels the streaming multiprocessors were {{m:dm_gb_sm}}% busy for aggregation and {{m:dm_jn_sm}}% for the sort-merge join (idle: {{m:dm_idle_sm}}%), while memory-controller utilisation was {{m:dm_gb_mem}}% and {{m:dm_jn_mem}}% respectively. This suggests that aggregation is closer to the bandwidth limit than the binary-search join, but these coarse counters cannot establish the bottleneck; a roofline analysis [@williams2009roofline] would need hardware counters.

# Discussion {#sec:discussion}

**When does the consumer GPU pay off?** On this machine the answer depends mostly on where the data are. If the input must first cross PCIe 3.0, GROUP BY+SUM with uniform keys gains {{m:card_1000_tr}}-{{m:gb50_tr_max}} times across our settings and the two joins {{m:jn_htr_min}}-{{m:jn_str_max}} times, and the gain shrinks as inputs grow because copy time grows with them. If the input is already on the device, the gains are an order of magnitude larger. A planner deciding whether to offload a single operator on such a machine should therefore reason with end-to-end figures, and reserve kernel-only figures for pipelines that keep intermediate results on the GPU, as co-processing systems try to do [@funke2018pipelined; @yogatama2026sirius].

**The CPU engine shapes the ratio.** Several of our speedups move because DuckDB's time moves, not the GPU's. The peak at 50,000 groups, the low ratio at 1,000 groups and the drop under skew are all, at least in part, properties of the CPU side. A study that reports only GPU throughput would miss this; a study that reports only speedups would attribute it to the GPU. Reporting the DuckDB time next to the GPU time and the speedup avoids both errors; Tables @ref(tab:groupby)-@ref(tab:ooc) do so for every configuration except the 10,000-group sweep, for which Table @ref(tab:groupby) lists speedups only and Figure @ref(fig:groupby) shows the times.

**Simple primitives have clear limits.** The scatter-add aggregation is fast with uniform keys but loses most of its advantage under skew, and a multi-aggregate query is slower on the GPU, even on resident data, until its aggregates are fused, and still gains nothing end-to-end after fusion. Both weaknesses have known remedies in the GPU literature, namely kernel fusion [@funke2018pipelined; @shanbhag2020study] and optimised hash- and sort-based group-by [@wu2025gpujoins], and our results show that on a small card they are not optional refinements: without them the GPU can lose to a 12-thread CPU engine.

**Out-of-core processing is where a 6 GB card is most constrained, and where overlap matters most.** Double buffering improved the aggregation by {{m:oog_ovl}} times and the join by {{m:ooj_ovl}} times. The aggregation, whose output is tiny, stays well ahead of DuckDB; the join, whose output is as large as its input, is only slightly faster and would lose without overlap. This matches the conclusion of Kabić et al. that the interconnect dominates on slow links [@kabic2025interconnect], measured here against a CPU engine rather than against faster GPUs. Reading the input directly from pinned host memory, as Kaldewey et al. did for joins [@kaldewey2012revisited], is an alternative to explicit chunking that we did not evaluate.

**Relation to Kabić et al.** Their study varies the GPU and the interconnect on server and workstation hardware and models the trade-off between them; ours fixes an older laptop GPU and asks when it beats the CPU beside it, including inputs that do not fit on the card. The two are complementary, and our numbers should not be used to place the GTX 1660 Ti relative to their GPUs, for the reasons given in Section @ref(sec:res-gb).

# Threats to validity {#sec:threats}

**One GPU, one machine.** All results come from one GTX 1660 Ti in one laptop under Windows, with unlocked clocks. Other consumer GPUs, a desktop power budget or Linux drivers may change the clock behaviour of Section @ref(sec:res-pitfalls) and the absolute ratios. We did not run the planned second, cloud-hosted GPU, because it required paid resources.

**Synthetic data and simple queries.** Except for TPC-H Q1, inputs are synthetic integer keys with double values; real data with strings, nulls and wider rows would add encoding and copy costs. The workloads isolate single operators and do not show how they compose inside a full query plan.

**Repetitions and variance.** Sweep points use five repetitions and out-of-core runs three on both engines. The repeated out-of-core aggregation and the corrected fused TPC-H Q1 runs were measured while unrelated jobs ran on the same laptop; across three sessions with different background load the out-of-core aggregation ratio ranged from {{m:oog8_vsduck}} to {{m:oog4_vsduck}} times. Section @ref(sec:res-pitfalls) shows that kernel-only times can change several-fold with the clock state, and the re-run of Section @ref(sec:res-pitfalls) halved one kernel-only ratio while moving the end-to-end ratios less. Tables @ref(tab:groupby)-@ref(tab:ooc) give the population standard deviation next to every reported time, except the 10,000-group sweep of Table @ref(tab:groupby), which lists speedups only; we do not claim significance tests.

**Reconstructed baselines.** The scripts of a first, exploratory version of the 50,000-group sweep were not kept. The numbers reported here come from a complete re-run with the harness of Section @ref(sec:setup); its kernel-only speedups at the largest inputs are lower than those of the first version, which we therefore do not use.

**Implementation choices.** The in-memory GPU operators use CuPy primitives and two short custom kernels, so our GPU numbers are a lower bound for what the card can do with optimised operators [@sioulas2019hashjoins; @wu2025gpujoins]. Conversely, DuckDB reads from a pandas data frame through its replacement scan, which may be slower than reading its native storage.

# Conclusion {#sec:conclusion}

A six-gigabyte consumer GPU from 2019 still accelerates GROUP BY+SUM and equi-join against a 12-thread CPU engine on the same laptop, but by much less than kernel-only numbers suggest once data must cross PCIe 3.0, by much less again for skewed keys, and not at all end-to-end for a multi-aggregate query, even with its aggregates fused. For inputs larger than device memory, overlapping copies and kernels makes the card useful for aggregation and marginally useful for joins. The largest practical risks to such measurements are not in the operators but in the protocol: GPU power management after phases without GPU work and a sort hidden in the CPU baseline each changed results by factors of three to four. The scripts and run outputs that produce every number in this paper are public.

# Declarations

## Funding

This research received no external funding.

## Competing interests

All authors declare that they have no conflicts of interest.

## Ethics approval and consent to participate

Not applicable; the study uses synthetic data and benchmark data generated locally and involves no human or animal participants.

## Data availability

The run outputs (JSON result files, logs, environment inventory and SHA-256 manifests) that support the findings, and the scripts that regenerate every number, table and figure of this paper, are publicly available at {{repo_url}} (commit {{repo_commit}}) under the Creative Commons Attribution 4.0 licence. Synthetic inputs are regenerated from the fixed seeds in the scripts; TPC-H data are not redistributed and are regenerated with DuckDB's `tpch` extension.

## Code availability

Source code is available at {{repo_url}} (commit {{repo_commit}}) under the MIT licence.

## Author contributions

All authors contributed equally to all stages of this work, including conceptualization, methodology, software, formal analysis, investigation, data curation, visualization, writing -- original draft, and writing -- review & editing. All authors read and approved the final manuscript.
