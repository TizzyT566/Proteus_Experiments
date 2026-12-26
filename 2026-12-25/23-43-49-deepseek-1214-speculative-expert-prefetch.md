# Speculative Expert Prefetch and Retention for DeepSeek V4.1 Flash 1214

**Run window** 2026-12-25 22:27:29 to 23:43:49 America/New_York (EST, UTC−05:00). The final timed reply finished at 23:43:18. The last vision check and configuration verification followed.

**Result** — Across 12 matched text requests per mode, prefetch and retention together reached **9.392 generated tokens/s**, compared with **9.159 tokens/s** for demand scheduling. The combined mode won 8 of 12 comparisons and reduced total decode time by 6.90 seconds. Prefetch alone reached 9.383 tokens/s and retention alone reached 9.373. Only 0.27 seconds of decode time separated the two fastest modes over 2,548 timed steps.

The combined mode used 76.03% of the experts it copied early. Those useful copies covered just 0.653% of the distinct expert decisions counted during the first eight requests. That difference between prediction precision and coverage helps explain why the speed gain was modest.

## Objective

Can a host-offloaded mixture-of-experts model run faster if it starts moving likely expert weights to the GPUs during speculative decoding? Does giving repeatedly selected experts more time in the cache add a measurable benefit?

The experiment varied two decisions independently. Prefetch chooses which weights to copy early. Retention changes which resident weights to evict. DeepSeek's native router selected the experts and their combination weights in every condition. DSpark proposed tokens in all four conditions, including the baseline.

## Checkpoints and runtime

| Component | Configuration |
|---|---|
| Target | DeepSeek V4.1 Flash 1214, NVFP4 GGUF text weights, separate per-layer embedding (PLE) table, 5,120 hidden dimensions |
| Native routing | 40 MoE layers, 384 routed experts per layer, six selected per token per layer, one shared expert per layer, 2,304 routed expert intermediate dimensions |
| Draft | DSpark DeepSeek V4.1 Flash 1214 Q8_0, three layers, 128 routed experts per layer, top three, anchor-first sampling, up to three proposed tokens, confidence cutoff 0.00 |
| Runtime | Customized llama.cpp based on `5acd922cd4bfe0322bdfb310bdab9cb07e5db035`, Windows AMD64, MSVC 19.44.35230.0, CUDA architectures 8.6 and 12.0 |
| Host | Dual Intel Xeon E5-2699 v4, 512 GiB system RAM, 16 inference threads, 16 batch threads, 20 logical processors on distinct physical cores selected in Windows processor group 0 |
| CUDA device 0 | RTX 5090, 32 GB VRAM, target layers 0–27, 453 expert cache slots |
| CUDA device 1 | RTX 3090, 24 GB VRAM, target layers 28–39, output head, vision projector, 206 expert cache slots |
| Context and attention | One 1,048,576-token slot, Flash Attention, NVFP4 keys and values for target and draft, batch and microbatch limits of 448 |
| Cache | 12,800 MiB expert cache budget, 659 resident slots across 15,360 routed experts, plus three staging slots per GPU totaling 56.95 MiB per GPU |
| Memory placement | Eager host loading for routed weights, pinned host memory for asynchronous copies, separate 99,612 MiB file-backed PLE mapping prefetched into system RAM, direct expert reads from disk disabled |

The layer split was 28:13 including the output head. Draft expert tensors in layers 1 and 2 were assigned to the 3090. The active vision projector used the 1214 NVFP4/F16 variant. The server reported the model ready 48 minutes 29 seconds after startup. All four modes used one model load, identical scratch capacity and the same CPU placement. Model loading and the vision checks were outside the timed text runs.

## Four scheduling conditions

| ID | Mode | Early copies | Retention boost |
|---:|---|:---:|:---:|
| 0 | Demand | Off | Off |
| 1 | Prefetch | On | Off |
| 2 | Retention | Off | On |
| 3 | Both | On | On |

### Demand scheduling

All modes used the existing host-side cache lookup and AVX2 CPU path. The scheduler evaluates a share of misses on the CPU while it uploads others to the GPU. The configured CPU share of 0.89 is a cost target for misses. The realized fraction of all routed work also depends on cache hits, repeated routes, and per-layer rounding.

For a full cache and a batch of up to eight tokens, the scheduler counts each pair of routes to the same missing expert as 1.25 single-route evaluations. An unpaired route costs one unit. It rounds 11% of that estimated work to an upload count for the layer. The highest-priority misses receive GPU slots, using decayed expert frequency weighted by route count in the batch. Additional GPU fills can be necessary when the CPU path runs out of distinct zero slots for a token.

### Predicting and staging weights

The draft and target have different layer and expert counts. The predictor uses **previous target selections for the same token ID**. It keeps a 512-entry table per target layer, indexed by token ID modulo 512, and checks the stored ID before using the entry. Each entry records the latest ordered native expert IDs. Collisions replace the previous entry. A new occurrence of a token can route differently because of its context.

1. During drafting, use the anchor token to predict one candidate per GPU. At the start of target verification, use the actual incoming token block, including proposed tokens, to fill available staging slots. Preserve the anchor forecast only if the first token still matches.
2. Require a full expert cache, pinned NVFP4 source weights, one sequence, and a token batch of at most eight. Exclude already resident experts, duplicate predictions, entries older than 384 layer tokens and candidates without a matching history. Skip layer 0 when starting a new verification-time copy to allow some lead time.
3. Keep the best eligible candidate for each layer and rank those candidates within each device. Admit scores of at least 13, subject to the copy-time estimate below.
4. Copy all three weight projections into separate scratch buffers on a nonblocking CUDA stream for each GPU. Record a completion event after the last projection.
5. At demand, check the native expert IDs and the event. A ready matching expert enters the normal cache through a device-to-device copy on the model stream. The ordinary demand path supplies its scales. A wrong or late forecast receives no cache slot. Misses remain eligible for the usual CPU or GPU schedule.

The candidate score used the following integer arithmetic.

```text
score = 16 + 10 × (uses − 1) + 2 × frequency_class
           − 2 × rank − floor(age / 32) + min(4, floor(last_cpu / 3))
```

Here `uses` counts the current occurrence plus later tokens in the block whose recorded routes also contain the expert. `rank` starts at zero in the saved top-six list. `age` uses the layer's token clock. `last_cpu` counts distinct experts assigned to the CPU at the preceding eligible lookup of that layer. The frequency class is the base-two logarithm of the decayed use count, rounded down and capped at seven. The frequency half-life is 128 tokens.

For candidate position `i` starting at zero, the estimated copy cost in microseconds was `floor((i + 1) × expert_bytes / 11000)`. The available lead time was 250 microseconds per previous CPU expert over up to five preceding layers, plus 3,000 microseconds during drafting. A copy qualified when estimated cost fit within that lead time. These constants are scheduling assumptions. The benchmark did not measure instantaneous spare PCIe bandwidth.

If fewer than four of the last 32 evaluated forecasts were useful, the predictor suspended draft-time copies and probed one slot every fourth verification step. A wrong prediction can still consume bandwidth. The separate staging buffers prevent it from directly evicting an expert.

### Retaining reused experts

The underlying cache uses a least-recently-used list per frequency class. It normally chooses a victim by comparing age divided by two raised to the class across the oldest eligible entries. Retention promotes an expert by one eviction class, capped at seven, when at least two tokens in the current small batch select it and its updated decayed use count is at least 1.5. The promotion changes eviction priority only. It leaves the frequency count and router scores unchanged.

## Evaluation protocol

The workload contained **eight distinct prompt texts**. Four coding prompts were each run at two output limits. This produced 12 request configurations per mode, 48 timed replies and 10,240 generated tokens. There was one pass per configuration and mode. No model training or held-out dataset split was involved. Route history and expert cache contents carried forward across requests.

The four repeated tasks asked for a repair to a Python sensor-history class, an LRU cache using OrderedDict, Node tests for a TypeScript progress reducer, and a half-open binary search for a lower bound. The remaining tasks covered a bounded Go work queue, merging two sorted iterators without duplicates, estimating rainfall volume, and detecting cycles in a directed graph.

Every request used identical messages and generation settings across modes, non-streaming chat completion, seed 1, temperature zero and prompt caching disabled. The server reported zero reused prompt tokens for every measured request. The Go queue and rainfall prompts used the model's default reasoning behavior. The other ten configurations explicitly disabled thinking.

| Stage | Procedure |
|---|---|
| Warm-up | One 32-token request in demand mode and a 72-token binary-search request with both features. Excluded from the timing tables. |
| Eight-request comparison | Each of eight prompts ran in all four modes. The orders were 0–1–3–2, 1–2–0–3, 2–3–1–0 and 3–0–2–1, then repeated. Each mode occupied each position twice. |
| Longer coding comparison | Both and retention ranked first and second in the initial comparison. They ran the four 320-token requests in orders 3–2, 2–3, 2–3, 3–2. Demand and prefetch then completed the same requests in a later block in orders 0–1, 1–0, 1–0, 0–1. |
| Checks | The controller checked the active mode, draft cutoff, prompt reuse and timings. Two separate image checks verified the selected mode after each longer block. |

## Throughput

Each mode processed 2,151 prompt tokens and generated 2,560 tokens. Every response reached its specified limit. The server charged the first generated token of each reply to prompt time. **Decode rate** is the sum of output counts minus one per request, divided by total decode seconds. This leaves 2,548 timed generation steps per mode. **Prompt rate** is the total prompt count divided by total prompt seconds. **Wall time** sums the client's elapsed time for the twelve requests. **Draft acceptance** divides accepted proposals by all proposals.

| Mode | Decode tok/s | vs demand | Decode s | Prompt tok/s | Prompt s | Wall s | Accepted drafts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Demand | 9.159 | +0.00% | 278.195 | 20.48 | 105.004 | 383.505 | 1,740/2,406 (72.32%) |
| Prefetch | 9.383 | +2.44% | 271.562 | 20.85 | 103.155 | 375.078 | 1,752/2,371 (73.89%) |
| Retention | 9.373 | +2.34% | 271.841 | 20.73 | 103.787 | 375.883 | 1,752/2,367 (74.02%) |
| Both | 9.392 | +2.54% | 271.296 | 20.84 | 103.200 | 374.739 | 1,754/2,366 (74.13%) |

Both features together saved 8.77 seconds of wall time across the 12 requests compared with demand scheduling. Prefetch alone saved 8.43 seconds. The combined mode had the highest pooled generation rate, while prefetch alone had the highest pooled prompt rate.

### Paired comparisons

A win means the first mode had a higher generation rate for the same request. Overall change uses the unrounded pooled rates. Median change is the median of the 12 individual percentage changes. Reply identity compares the entire returned assistant message, including reasoning when present.

| Comparison | Overall change | Wins | Median change | Identical replies |
|---|---:|---:|---:|---:|
| Prefetch vs demand | +2.44% | 7/12 | +2.35% | 1/12 |
| Retention vs demand | +2.34% | 6/12 | -0.91% | 3/12 |
| Both vs demand | +2.54% | 8/12 | +3.03% | 3/12 |
| Both vs prefetch | +0.10% | 7/12 | +0.21% | 3/12 |
| Both vs retention | +0.20% | 6/12 | +0.65% | 3/12 |

### Results by workload

All speeds are pooled generated tokens per second. Rows overlap. The repeated coding subset contains just the four tasks tested at both limits.

| Subset | Requests per mode | Timed steps per mode | Demand | Prefetch | Retention | Both | Both vs demand |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128-token coding | 4 | 508 | 9.830 | 9.650 | 9.981 | 9.971 | +1.44% |
| 192-token tasks | 4 | 764 | 8.042 | 8.511 | 8.396 | 8.547 | +6.27% |
| First eight requests | 8 | 1,272 | 8.672 | 8.932 | 8.965 | 9.064 | +4.52% |
| 320-token coding | 4 | 1,276 | 9.702 | 9.880 | 9.819 | 9.744 | +0.42% |
| Repeated coding tasks, both lengths | 8 | 1,784 | 9.738 | 9.813 | 9.865 | 9.807 | +0.71% |
| Reasoning left at default | 2 | 382 | 7.220 | 7.954 | 7.985 | 7.720 | +6.92% |
| Reasoning disabled | 10 | 2,166 | 9.614 | 9.690 | 9.670 | 9.765 | +1.57% |

### Individual requests

Each speed is in generated tokens per second. Bold identifies the highest rate for that row. The last four rows repeat the first four prompt texts at the longer output limit in reverse order.

| Task | Prompt tokens | Output tokens | Reasoning | Demand | Prefetch | Retention | Both |
|---|---:|---:|---|---:|---:|---:|---:|
| Python sensor history repair | 420 | 128 | Off | 9.2025 | 9.5115 | **10.9760** | 10.8665 |
| Python LRU cache | 45 | 128 | Off | **11.6370** | 10.7743 | 11.2523 | 11.4027 |
| TypeScript reducer tests | 440 | 128 | Off | 9.8183 | 9.5025 | 9.3692 | **10.1581** |
| Python lower bound | 71 | 128 | Off | **9.0510** | 8.9833 | 8.7683 | 8.1313 |
| Go work queue | 60 | 192 | Default | 7.0256 | 8.1875 | **8.3844** | 7.6851 |
| Merge sorted iterators | 41 | 192 | Off | 10.2917 | 9.6047 | 9.6655 | **10.5596** |
| Rainfall volume | 63 | 192 | Default | 7.4264 | 7.7332 | 7.6222 | **7.7552** |
| Directed cycle detection | 35 | 192 | Off | 8.1150 | 8.7407 | 8.1654 | **8.7526** |
| Python lower bound | 71 | 320 | Off | 8.8755 | 9.2632 | **9.6494** | 9.2598 |
| TypeScript reducer tests | 440 | 320 | Off | 9.3243 | **9.4732** | 9.1269 | 9.1072 |
| Python LRU cache | 45 | 320 | Off | **10.8720** | 10.6372 | 10.6268 | 10.7976 |
| Python sensor history repair | 420 | 320 | Off | 9.9628 | **10.2721** | 9.9925 | 9.9884 |

Of the three output limits, the 192-token group showed the largest aggregate gain for the combined mode. At 320 tokens, prefetch alone led at 9.880 tokens/s. Retention alone led across the eight repeated coding requests. On the short lower-bound task, combining both changes reduced throughput from 9.051 to 8.131 tokens/s. The ranking depended on the workload.

## Expert transfers and CPU work

The counters below cover the **first 32 measured requests** only. They exclude both warm-ups and the 320-token trials. Each distinct expert selected within one eligible layer and small batch counts as one decision, even if multiple tokens use it. The counters can include short prompt batches and verification of draft tokens that the model subsequently rejects.

A useful copy completed in time and matched a selected, still-missing expert. Precision divides useful copies by issued copies. Coverage divides useful copies by all counted distinct expert decisions. The CPU column gives the fraction of these decisions handled by the CPU, including cache hits in the denominator.

| Mode | Issued during draft | Issued at verification | Useful of issued | Precision | Coverage | CPU decisions / total |
|---|---:|---:|---:|---:|---:|---:|
| Demand | 0 | 0 | 0 of 0 | n/a | 0.000% | 147,384/294,808 (49.993%) |
| Prefetch | 605 | 1,857 | 1,836 of 2,462 | 74.57% | 0.636% | 142,429/288,883 (49.303%) |
| Retention | 0 | 0 | 0 of 0 | n/a | 0.000% | 143,605/287,165 (50.008%) |
| Both | 621 | 1,815 | 1,852 of 2,436 | 76.03% | 0.653% | 141,558/283,667 (49.903%) |

| Mode | GPU | During draft | At verification | Useful | Unused | Precision |
|---|---|---:|---:|---:|---:|---:|
| Prefetch | RTX 5090 | 316 | 956 | 991 | 281 | 77.91% |
| Prefetch | RTX 3090 | 289 | 901 | 845 | 345 | 71.01% |
| Both | RTX 5090 | 323 | 933 | 1,010 | 246 | 80.41% |
| Both | RTX 3090 | 298 | 882 | 842 | 338 | 71.36% |

Neither prefetch condition recorded a matching expert that was still in flight at demand. With both features enabled, 584 of 2,436 issued copies went unused. The CPU share of distinct decisions moved from 49.993% for demand to 49.903% for both features. Different continuations and draft acceptance counts changed the total number of decisions. The difference in raw CPU counts cannot be attributed entirely to prefetched weights.

## Correctness checks

An eight-layer synthetic NVFP4 model exercised two GPUs with 64 experts per layer and six selected per token. Each mode ran 150 decode steps with varying batch sizes. With both features disabled, all 39,000 recorded logits matched the previous tuned build exactly. The maximum absolute difference and the number of changes in the highest-logit token below use that build as the reference.

| Mode | Maximum absolute logit difference | Top token changed | Promoted experts checked byte for byte |
|---|---:|---:|---:|
| Demand | 0 | 0/150 | 0 |
| Prefetch | 0.03754428 | 0/150 | 41 |
| Retention | 0.03754431 | 0/150 | 0 |
| Both | 0.03762256 | 1/150 | 44 |

The audit compared all three promoted projections and their scales against the host originals. All 85 promoted experts matched. The audit was disabled during the 1214 timing run. The GPU cache suite passed 36 tests and the CPU NVFP4 suite passed 97.

A separate CPU replay used older DeepSeek 1017 traces to check scheduling invariants. With the changes off, all 217,600 layer plans matched the reference including every routed slot. A stress replay checked 55,634 matching stages and 46,916 unrelated candidates. Unrelated candidates stayed out of the resident cache. These replays tested placement logic. All throughput tables above use the full 1214 model.

Both full-model vision checks recovered the expected headline, “A Powdery Surface Is Closely Explored,” after normalizing punctuation, whitespace and case.

## Interpretation and limitations

The data support a modest improvement over demand scheduling on this workload. The combined mode was selected by its aggregate rate. Its 0.10% lead over prefetch alone and 0.20% lead over retention alone are too small to establish a repeatable advantage over either feature separately.

- The four modes shared one warmed model instance. Disabling prompt reuse left expert residency and token-to-expert history intact. Repeated prompts could benefit from earlier observations. The longer requests ran in two successive blocks, so system load and cache state could also influence the ordering.
- Moving individual experts between CPU and GPU can change floating-point rounding. Only three of the twelve combined-mode replies matched the corresponding demand-mode assistant messages exactly. Different draft acceptance rates and continuations affect speed. The experiment did not score code correctness or answer quality.
- Each condition ran once per request. The paired win counts and median changes describe these requests. There are no independent repetitions from which to estimate run-to-run variance.
- The longest measured text prompt contained 440 tokens. The one-million-token context setting was verified at startup. Performance near that limit, concurrent users, and other hardware remain unmeasured.
