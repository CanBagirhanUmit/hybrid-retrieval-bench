# BM25, dense, hybrid and reranked retrieval on SciFact and FiQA

Every measured number in this report is taken from the JSON files in [`reports/data/`](data/). After `pip install -e ".[neural,analysis]"`, `python scripts/analyze_results.py` regenerates those files and the figures from the saved runs. "Delta" always means the first system minus the second. "p_adj" is a Holm-Bonferroni adjusted p-value, and "significant" means p_adj < 0.05.

## 1. Key findings

1. **Tuned linear fusion has the best NDCG@10 on both test sets.** `hybrid_linear_bge_base` reaches 0.7565 on SciFact and 0.4169 on FiQA. Its gain over `dense_bge_base` is small: +0.0106 on FiQA (p_adj = 0.0052) and +0.0161 on SciFact, where the result is borderline (p_adj = 0.0512).
2. **The value of dense retrieval depends on the corpus.** `dense_bge_base` beats BM25 by +0.1548 NDCG@10 on FiQA (p_adj = 0.0052) but only by +0.0541 on SciFact (p_adj = 0.0144). `dense_bge_small` is not significantly better than BM25 on SciFact (p_adj = 0.3823).
3. **Unweighted RRF hurts when one retriever is much weaker.** On FiQA it loses 0.0381 NDCG@10 against the dense retriever it contains (p_adj = 0.0052).
4. **The MiniLM cross-encoder does not pay off.** On every split, both reranked systems are slower than `dense_bge_small` and have a lower NDCG@10 point estimate. For `bm25_rerank` the deficit is statistically significant only on FiQA (p_adj = 0.0052), not on SciFact (p_adj = 0.2839). `hybrid_rrf_bge_base_rerank` was not tested against `dense_bge_small`. Truncation at 512 tokens affects 7.9% to 14.7% of the reranked pairs and does not explain the gap.
5. **The larger encoder buys recall, not a proven NDCG@10 gain.** From `bge-small` to `bge-base`, Recall@50 rises significantly on both test sets. NDCG@10 shows no detectable change on FiQA (p_adj = 1.0000), and the SciFact gain of +0.0275 does not survive correction (p_adj = 0.0560).

![NDCG@10 against p95 latency](figures/pareto_ndcg_latency.png)

The frontier uses measured p95 latency without any tolerance. On SciFact it therefore includes `hybrid_rrf_bge_base`, which is 1.0 ms faster at p95 than `dense_bge_base`. That difference is noise (section 4.4): the hybrid runs the same encoder plus BM25 and cannot be systematically faster. For the same reason, the hollow marker of `dense_bge_small` does not show that the smaller model is slower.

## 2. Experimental design, data integrity and leakage controls

**Corpora.** The two BEIR datasets were chosen for contrast.

| | SciFact | FiQA |
|---|---|---|
| Content | scientific claims against paper abstracts | finance questions against forum answers |
| Documents | 5,183 | 57,638 |
| Median document length (words) | 213 | 95 |
| Median query length (words) | 12 | 11 |
| Queries used for tuning | none | 500 (validation) |
| Test queries | 300 | 648 |
| Relevant pairs in test | 339 | 1,706 |

**Pinned revisions.** Models and datasets are fixed to Hub commits. The analysis script refuses a run whose data or model configuration differs from `configs/experiments.yaml`, and it recomputes all metrics from the stored rankings.

| Component | Repository | Revision |
|---|---|---|
| SciFact corpus | `BeIR/scifact` | `b3b5335604bf5ee3c4447671af975ea25143d4f5` |
| SciFact judgments | `BeIR/scifact-qrels` | `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029` |
| FiQA corpus | `BeIR/fiqa` | `979c07a7cb5ccc6ca009792241fa1250b98055dd` |
| FiQA judgments | `BeIR/fiqa-qrels` | `252958f2d646e22cab6d0c72dd3f0d5de6d0655a` |
| `dense_bge_small` | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| `dense_bge_base` | `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |

**Systems.** BM25 uses `k1 = 1.5` and `b = 0.75`, the library defaults, with a short English stopword list and stemming. Dense retrieval is exact cosine search over the full embedding matrix. An approximate index such as FAISS HNSW or Qdrant would mix its own recall error into the comparison of model quality, and with at most 57,638 documents exact search is fast enough not to need one. Fusion combines the top 100 of BM25 and of the dense retriever, either by RRF with `k = 60` or as `alpha * dense + (1 - alpha) * bm25` over min-max normalized scores. Rerankers rescore the top 50 of their first stage.

**Leakage controls.**

- `alpha` was chosen on FiQA validation only and then frozen at 0.80. The configuration schema does not accept a test split for tuning. FiQA test is in-domain held-out data. SciFact test is an out-of-domain transfer.
- 2 SciFact query texts occur in both train and test. No SciFact training data is used anywhere, so this cannot affect the results. Anyone who fine-tunes on this split should remove them.
- FiQA splits share no query IDs and no query texts.
- We did not audit the pretraining data of the public checkpoints for overlap with either corpus.

**Empty documents.** 38 FiQA documents have no title or text. They stay in the index so that scores remain comparable with other BEIR results. No empty document appears in the top 10 of any system on any split, nor in the top 100. 1 of the FiQA test judgments points to an empty document and cannot be retrieved from its text.

**Statistics.** Systems are compared per query with a paired bootstrap (5,000 resamples, seed 42, two-sided). The 13 comparisons on each test split form one Holm-Bonferroni family. The smallest raw p-value this setup can produce is 0.0004, which becomes 0.0052 after correction, so p_adj = 0.0052 means "at the resolution limit". Confidence intervals are not adjusted. An interval can therefore exclude zero while p_adj is above 0.05.

## 3. Main results and statistical significance

Latency is for one query at a time on a laptop (NVIDIA GeForce RTX 3060 Laptop GPU; BM25 runs on the CPU). "Index" is the memory of the index without model weights. For dense systems, the embeddings are held in GPU memory. "Build" is the indexing time. Bold marks the best value of each quality metric.

**SciFact test (n = 300)**

| System | NDCG@10 | MRR@10 | Recall@10 | Recall@50 | p50 ms | p95 ms | Index MiB | Peak VRAM MiB | Build s |
|---|---|---|---|---|---|---|---|---|---|
| `bm25` | 0.6863 | 0.6492 | 0.8187 | 0.8852 | 0.31 | 0.45 | 7.2 | 0 | 1.3 |
| `dense_bge_small` | 0.7129 | 0.6824 | 0.8362 | 0.9250 | 13.81 | 17.95 | 7.9 | 553 | 8.2 |
| `dense_bge_base` | 0.7404 | 0.7034 | 0.8742 | 0.9477 | 11.14 | 12.75 | 15.5 | 1253 | 19.2 |
| `hybrid_rrf_bge_small` | 0.7237 | 0.6885 | 0.8554 | 0.9443 | 11.13 | 15.64 | 15.1 | 553 | 9.5 |
| `hybrid_rrf_bge_base` | 0.7293 | 0.6934 | 0.8641 | **0.9583** | 10.85 | 11.77 | 22.7 | 1253 | 20.5 |
| `hybrid_linear_bge_base` | **0.7565** | **0.7225** | **0.8826** | 0.9510 | 10.97 | 15.75 | 22.7 | 1253 | 20.5 |
| `bm25_rerank` | 0.6853 | 0.6570 | 0.8044 | 0.8852 | 69.98 | 72.21 | 7.2 | 384 | 1.3 |
| `hybrid_rrf_bge_base_rerank` | 0.6951 | 0.6623 | 0.8256 | **0.9583** | 81.93 | 90.57 | 22.7 | 1253 | 20.5 |

**FiQA test (n = 648)**

| System | NDCG@10 | MRR@10 | Recall@10 | Recall@50 | p50 ms | p95 ms | Index MiB | Peak VRAM MiB | Build s |
|---|---|---|---|---|---|---|---|---|---|
| `bm25` | 0.2514 | 0.3075 | 0.3178 | 0.4786 | 0.39 | 0.62 | 37.9 | 0 | 7.2 |
| `dense_bge_small` | 0.4035 | 0.4879 | 0.4639 | 0.6211 | 10.96 | 12.27 | 87.9 | 556 | 46.0 |
| `dense_bge_base` | 0.4062 | 0.4854 | 0.4814 | **0.6655** | 11.05 | 11.84 | 172.4 | 1259 | 110.7 |
| `hybrid_rrf_bge_small` | 0.3652 | 0.4374 | 0.4393 | 0.6358 | 11.80 | 13.18 | 125.8 | 556 | 53.2 |
| `hybrid_rrf_bge_base` | 0.3681 | 0.4407 | 0.4502 | 0.6461 | 11.90 | 14.18 | 210.2 | 1259 | 117.9 |
| `hybrid_linear_bge_base` | **0.4169** | **0.4951** | **0.4958** | **0.6655** | 11.82 | 13.17 | 210.2 | 1259 | 117.9 |
| `bm25_rerank` | 0.3370 | 0.4112 | 0.3963 | 0.4786 | 69.16 | 71.56 | 37.9 | 384 | 7.2 |
| `hybrid_rrf_bge_base_rerank` | 0.3732 | 0.4427 | 0.4537 | 0.6461 | 81.73 | 86.64 | 210.2 | 1259 | 117.9 |

**FiQA validation (n = 500), tuning split.** `alpha` was selected on these queries, so the `hybrid_linear_bge_base` row is optimistic by construction and is not evidence for that system.

| System | NDCG@10 | MRR@10 | Recall@10 | Recall@50 | p50 ms | p95 ms | Index MiB | Peak VRAM MiB | Build s |
|---|---|---|---|---|---|---|---|---|---|
| `bm25` | 0.2592 | 0.3162 | 0.3143 | 0.4709 | 0.51 | 0.93 | 37.9 | 0 | 7.2 |
| `dense_bge_small` | 0.4095 | 0.4880 | 0.4767 | 0.6473 | 11.81 | 13.33 | 87.9 | 556 | 46.0 |
| `dense_bge_base` | 0.4224 | 0.4942 | 0.4988 | 0.6750 | 15.75 | 20.33 | 172.4 | 1259 | 110.7 |
| `hybrid_rrf_bge_small` | 0.3739 | 0.4513 | 0.4376 | 0.6494 | 15.27 | 18.81 | 125.8 | 556 | 53.2 |
| `hybrid_rrf_bge_base` | 0.3700 | 0.4424 | 0.4360 | 0.6597 | 15.08 | 19.61 | 210.2 | 1259 | 117.9 |
| `hybrid_linear_bge_base` | **0.4288** | **0.4958** | **0.5125** | **0.6810** | 15.06 | 16.30 | 210.2 | 1259 | 117.9 |
| `bm25_rerank` | 0.3517 | 0.4354 | 0.3991 | 0.4709 | 75.75 | 80.94 | 37.9 | 384 | 7.2 |
| `hybrid_rrf_bge_base_rerank` | 0.3776 | 0.4464 | 0.4553 | 0.6597 | 88.03 | 100.34 | 210.2 | 1259 | 117.9 |

Reranked rankings contain at most 50 documents. Their Recall@50 equals that of the first stage by design, and any metric beyond rank 50, such as Recall@100, is capped by this depth.

**GPU memory while serving.** "Peak VRAM" in the tables is the larger of the indexing and the query-time peak. For most systems that is indexing, so a deployment that only answers queries needs far less:

| Peak VRAM in MiB | SciFact, indexing | SciFact, queries | FiQA, indexing | FiQA, queries |
|---|---|---|---|---|
| `dense_bge_small` | 553 | 143 | 556 | 220 |
| `dense_bge_base` | 1253 | 442 | 1259 | 596 |
| `bm25_rerank` | 0 | 384 | 0 | 384 |
| `hybrid_rrf_bge_base_rerank` | 1253 | 820 | 1259 | 972 |

The hybrids without reranking match their dense retriever. FiQA needs more at query time because its larger embedding matrix stays in GPU memory.

### External validity check

Our own PyTorch encoding and exact search reproduce the NDCG@10 published in the BGE v1.5 model cards to within 0.0003, which makes an error in pooling, query prefix, normalization or evaluation unlikely.

| NDCG@10 | SciFact, ours | SciFact, published | FiQA, ours | FiQA, published | Source |
|---|---|---|---|---|---|
| `dense_bge_small` | 0.7129 | 0.7128 | 0.4035 | 0.4034 | [model card](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md) |
| `dense_bge_base` | 0.7404 | 0.7404 | 0.4062 | 0.4065 | [model card](https://huggingface.co/BAAI/bge-base-en-v1.5/blob/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/README.md) |
| `bm25` | 0.6863 | 0.665 | 0.2514 | 0.236 | [BEIR paper](https://arxiv.org/abs/2104.08663), Table 2 |

The published values come from the cited sources, not from `reports/data/`. The BM25 rows are not a like-for-like reproduction. The paper used Anserini with `k1 = 0.9`, `b = 0.4` and separate title and text fields. We use `k1 = 1.5`, `b = 0.75`, one combined field and a different stemmer (Snowball English; Anserini defaults to Porter). We did not isolate which of these explains the higher scores.

### Significance on the test splits

![Paired NDCG@10 differences](figures/delta_vs_dense_ci.png)

**SciFact test**

| System | Baseline | Delta NDCG@10 | 95% CI | p_raw | p_adj | Win / tie / loss |
|---|---|---|---|---|---|---|
| `dense_bge_small` | `bm25` | +0.0266 | [-0.0044, +0.0569] | 0.0956 | 0.3823 | 70 / 181 / 49 |
| `dense_bge_base` | `bm25` | +0.0541 | [+0.0224, +0.0853] | 0.0016 | **0.0144** | 85 / 172 / 43 |
| `hybrid_rrf_bge_small` | `bm25` | +0.0374 | [+0.0164, +0.0577] | 0.0008 | **0.0088** | 70 / 207 / 23 |
| `hybrid_rrf_bge_base` | `bm25` | +0.0430 | [+0.0215, +0.0638] | 0.0008 | **0.0088** | 79 / 200 / 21 |
| `hybrid_linear_bge_base` | `bm25` | +0.0702 | [+0.0409, +0.0989] | 0.0004 | **0.0052** | 87 / 182 / 31 |
| `bm25_rerank` | `bm25` | -0.0010 | [-0.0279, +0.0256] | 0.9270 | 1.0000 | 50 / 201 / 49 |
| `hybrid_rrf_bge_base_rerank` | `bm25` | +0.0088 | [-0.0213, +0.0381] | 0.5779 | 1.0000 | 57 / 190 / 53 |
| `dense_bge_base` | `dense_bge_small` | +0.0275 | [+0.0071, +0.0476] | 0.0080 | 0.0560 | 65 / 196 / 39 |
| `hybrid_rrf_bge_base` | `dense_bge_base` | -0.0111 | [-0.0325, +0.0095] | 0.2987 | 0.8962 | 51 / 199 / 50 |
| `hybrid_linear_bge_base` | `dense_bge_base` | +0.0161 | [+0.0045, +0.0283] | 0.0064 | 0.0512 | 43 / 239 / 18 |
| `bm25_rerank` | `dense_bge_small` | -0.0276 | [-0.0569, +0.0009] | 0.0568 | 0.2839 | 49 / 183 / 68 |
| `hybrid_rrf_bge_base_rerank` | `hybrid_rrf_bge_base` | -0.0342 | [-0.0634, -0.0051] | 0.0228 | 0.1368 | 48 / 181 / 71 |
| `hybrid_rrf_bge_base_rerank` | `hybrid_linear_bge_base` | -0.0614 | [-0.0913, -0.0329] | 0.0004 | **0.0052** | 37 / 181 / 82 |

Bold: p_adj < 0.05.

**FiQA test**

| System | Baseline | Delta NDCG@10 | 95% CI | p_raw | p_adj | Win / tie / loss |
|---|---|---|---|---|---|---|
| `dense_bge_small` | `bm25` | +0.1521 | [+0.1284, +0.1772] | 0.0004 | **0.0052** | 317 / 246 / 85 |
| `dense_bge_base` | `bm25` | +0.1548 | [+0.1322, +0.1773] | 0.0004 | **0.0052** | 332 / 234 / 82 |
| `hybrid_rrf_bge_small` | `bm25` | +0.1138 | [+0.0982, +0.1294] | 0.0004 | **0.0052** | 310 / 292 / 46 |
| `hybrid_rrf_bge_base` | `bm25` | +0.1167 | [+0.1018, +0.1312] | 0.0004 | **0.0052** | 314 / 301 / 33 |
| `hybrid_linear_bge_base` | `bm25` | +0.1655 | [+0.1445, +0.1864] | 0.0004 | **0.0052** | 339 / 243 / 66 |
| `bm25_rerank` | `bm25` | +0.0856 | [+0.0688, +0.1026] | 0.0004 | **0.0052** | 230 / 337 / 81 |
| `hybrid_rrf_bge_base_rerank` | `bm25` | +0.1218 | [+0.1027, +0.1409] | 0.0004 | **0.0052** | 286 / 279 / 83 |
| `dense_bge_base` | `dense_bge_small` | +0.0028 | [-0.0129, +0.0181] | 0.7387 | 1.0000 | 174 / 314 / 160 |
| `hybrid_rrf_bge_base` | `dense_bge_base` | -0.0381 | [-0.0548, -0.0223] | 0.0004 | **0.0052** | 155 / 282 / 211 |
| `hybrid_linear_bge_base` | `dense_bge_base` | +0.0106 | [+0.0050, +0.0164] | 0.0004 | **0.0052** | 122 / 433 / 93 |
| `bm25_rerank` | `dense_bge_small` | -0.0665 | [-0.0877, -0.0468] | 0.0004 | **0.0052** | 130 / 273 / 245 |
| `hybrid_rrf_bge_base_rerank` | `hybrid_rrf_bge_base` | +0.0051 | [-0.0111, +0.0216] | 0.5223 | 1.0000 | 187 / 284 / 177 |
| `hybrid_rrf_bge_base_rerank` | `hybrid_linear_bge_base` | -0.0436 | [-0.0604, -0.0269] | 0.0004 | **0.0052** | 135 / 285 / 228 |

Bold: p_adj < 0.05.

**Two SciFact results are borderline.** With 50,000 resamples, `hybrid_linear_bge_base` vs `dense_bge_base` moves from p_adj = 0.0512 to 0.0394, and `dense_bge_base` vs `dense_bge_small` moves from 0.0560 to 0.0518. We keep the configured 5,000 resamples as the reported result and treat both comparisons as inconclusive: neither a confirmed gain nor evidence of no effect. No other conclusion in either family changes.

### Sensitivity to alpha

![FiQA validation NDCG@10 by alpha](figures/alpha_sensitivity.png)

NDCG@10 on FiQA validation varies by only 0.0027 for `alpha` between 0.70 and 0.95. The exact choice of 0.80 does not matter. A dense-heavy weight does.

The validation score is higher than the test score (0.4288 vs 0.4169), but this is mostly not overfitting of `alpha`. The untuned systems drop as well: `dense_bge_base` goes from 0.4224 to 0.4062 and BM25 from 0.2592 to 0.2514. The gain over `dense_bge_base` is +0.0065 on validation, with a 95% CI of [-0.0006, +0.0139] that includes zero, and +0.0106 [+0.0050, +0.0164] on the held-out test set.

## 4. Four negative and non-obvious findings

### 4.1 Unweighted RRF degrades a strong dense retriever

RRF scores -0.0381 against `dense_bge_base` on FiQA (p_adj = 0.0052). On SciFact it does not beat it either (-0.0111, p_adj = 0.8962).

RRF uses ranks only and gives both lists the same vote. With `k = 60`, a document at rank 61 in both lists still outscores a document ranked first in only one. Agreement therefore beats confidence, which is harmful when one of the voters is weak. On FiQA, BM25 reaches 0.2514 NDCG@10 against 0.4062 for the dense retriever, and their top-10 lists share 2.3 documents on average.

| Relevant documents in the top 10 | SciFact test | FiQA test |
|---|---|---|
| Found by `dense_bge_base` | 296 | 728 |
| RRF: lost / gained | 17 / 11 | 158 / 100 |
| Linear fusion: lost / gained | 1 / 4 | 16 / 37 |

Of the 158 relevant documents that RRF pushes out of the FiQA top 10, 124 are not among BM25's 100 candidates at all. Linear fusion with a dense-heavy weight loses 16.

RRF is not useless. It beats BM25 on both test sets, and on SciFact it has the highest Recall@50 (0.9583 vs 0.9477 for `dense_bge_base`; this difference was not tested). It is a reasonable default without validation data and with retrievers of similar strength.

### 4.2 The MiniLM cross-encoder does not pay off, and truncation is not the main reason

`ms-marco-MiniLM-L-6-v2` has 22.7M parameters. Reranking the RRF candidates costs 91 ms (SciFact) and 87 ms (FiQA) at p95 and is significantly worse than `hybrid_linear_bge_base` on both test sets (-0.0614 and -0.0436, both p_adj = 0.0052). Against its own first stage it gains nothing: -0.0342 on SciFact (p_adj = 0.1368) and +0.0051 on FiQA (p_adj = 1.0000).

**Is the input cut off?** We tokenized every reranked (query, document) pair with the cross-encoder's own tokenizer.

| Reranked candidates | Pairs | Over 512 tokens | Tokens lost in those pairs (mean) | Relevant pairs over 512 |
|---|---|---|---|---|
| SciFact test, top 50 of `bm25` | 15,000 | 2,031 (13.5%) | 15.7% | 53 of 300 (17.7%) |
| SciFact test, top 50 of `hybrid_rrf_bge_base` | 15,000 | 2,202 (14.7%) | 15.3% | 56 of 326 (17.2%) |
| FiQA test, top 50 of `bm25` | 32,400 | 2,550 (7.9%) | 23.1% | 65 of 719 (9.0%) |
| FiQA test, top 50 of `hybrid_rrf_bge_base` | 32,400 | 2,669 (8.2%) | 23.6% | 91 of 1,020 (8.9%) |

Three observations argue against truncation as the main cause:

- Most pairs fit. The median pair has 369 tokens on SciFact and 197 on FiQA.
- The deficit remains when every relevant candidate fits into 512 tokens. On those queries `hybrid_rrf_bge_base_rerank` still trails `dense_bge_base` by 0.0315 on FiQA (n = 566, p_adj = 0.0096) and by 0.0472 on SciFact (n = 247, p_adj = 0.0720, not significant on its own). The deficits on all queries are 0.0330 and 0.0453.
- The bi-encoders have the same 512-token limit and truncate 8.8% of SciFact and 4.2% of FiQA documents.

The stricter subset, with no truncated candidate at all, contains only 15 SciFact and 17 FiQA queries for the RRF candidates. That is too few to conclude anything. On SciFact the reranker even has a positive but very uncertain delta there against its first stage (+0.1049, 95% CI [-0.028, +0.237]). We therefore cannot rule out that truncation contributes.

The candidates are not the limit either. A perfect ordering of the RRF candidates would reach 0.959 on SciFact and 0.691 on FiQA, against the 0.695 and 0.373 achieved.

This leaves model capacity and domain shift. The reranker was trained on MS MARCO web search. It improves BM25 on FiQA questions by +0.0856 (p_adj = 0.0052) and does nothing for SciFact claims (-0.0010, p_adj = 1.0000). That pattern fits domain shift, but with a single reranker we cannot separate the two causes. The finding concerns this model, not cross-encoders in general.

### 4.3 A larger encoder improves recall, not clearly NDCG@10

`bge-base` has 109.5M parameters and 768 dimensions, `bge-small` 33.4M and 384. On FiQA the larger model needs 2.0x the index memory and 2.4x the indexing time.

| `dense_bge_base` minus `dense_bge_small` | Delta | 95% CI | p_raw | p_adj |
|---|---|---|---|---|
| SciFact test, NDCG@10 | +0.0275 | [+0.0071, +0.0476] | 0.0080 | 0.0560 |
| SciFact test, Recall@50 | +0.0227 | [+0.0053, +0.0427] | 0.0084 | 0.0084 |
| FiQA test, NDCG@10 | +0.0028 | [-0.0129, +0.0181] | 0.7387 | 1.0000 |
| FiQA test, Recall@50 | +0.0444 | [+0.0230, +0.0663] | 0.0004 | 0.0008 |

The Recall@50 rows form a separate family of 2. On FiQA most of the extra relevant documents land below rank 10, where NDCG@10 does not see them: Recall@10 rises by only 0.0175 (not tested). The larger model is worth more if a later stage consumes the top 50 than if users read the top 10. The FiQA interval makes an NDCG@10 gain much above 0.018 unlikely.

The SciFact NDCG@10 gain has a raw p-value of 0.0080 and would have been reported as significant without the correction. After it, the evidence is suggestive only.

### 4.4 Encoder latencies cannot be told apart on this hardware

| p50 / p95 in ms | SciFact test | FiQA validation | FiQA test |
|---|---|---|---|
| `bm25` | 0.3 / 0.4 | 0.5 / 0.9 | 0.4 / 0.6 |
| `dense_bge_small` | 13.8 / 17.9 | 11.8 / 13.3 | 11.0 / 12.3 |
| `dense_bge_base` | 11.1 / 12.8 | 15.8 / 20.3 | 11.0 / 11.8 |
| `hybrid_linear_bge_base` | 11.0 / 15.8 | 15.1 / 16.3 | 11.8 / 13.2 |
| `bm25_rerank` | 70.0 / 72.2 | 75.7 / 80.9 | 69.2 / 71.6 |
| `hybrid_rrf_bge_base_rerank` | 81.9 / 90.6 | 88.0 / 100.3 | 81.7 / 86.6 |

`dense_bge_small` is slower than `dense_bge_base` on SciFact at both percentiles, although it has less than a third of the parameters. On FiQA validation the order is reversed. The same `dense_bge_base` index on the same corpus has a p95 of 20.3 ms on FiQA validation and 11.8 ms on FiQA test. Differences of a few milliseconds between encoder systems are therefore not findings. Plausible causes are fixed kernel-launch overhead that hides the model size at batch size 1, and GPU clock changes on a laptop. We did not profile either.

The differences between regimes are far larger than this noise. Over all splits, p95 ranges are:

- BM25 on the CPU: 0.4 to 0.9 ms
- one encoder pass, with or without fusion: 11.8 to 20.3 ms
- cross-encoder reranking: 71.6 to 100.3 ms

## 5. Query slices and concrete error cases

### Lexical overlap

Overlap is the share of a query's BM25 terms that occur in its best-matching relevant document. Queries are split at the median, which is 0.60 on both test sets. Values equal to the median count as low. The slice uses the relevance judgments, so it explains results but cannot route live queries.

![NDCG@10 by lexical overlap](figures/query_slices_comparison.png)

| NDCG@10 [95% CI] | n | `bm25` | `dense_bge_base` | `hybrid_linear_bge_base` | `bm25_rerank` |
|---|---|---|---|---|---|
| SciFact test, low overlap | 162 | 0.4916 [0.431, 0.555] | 0.6011 [0.542, 0.658] | 0.6149 [0.556, 0.672] | 0.4905 [0.427, 0.554] |
| SciFact test, high overlap | 138 | 0.9148 [0.882, 0.944] | 0.9039 [0.863, 0.940] | 0.9227 [0.886, 0.954] | 0.9140 [0.879, 0.945] |
| FiQA test, low overlap | 349 | 0.1557 [0.128, 0.185] | 0.3254 [0.290, 0.363] | 0.3305 [0.295, 0.368] | 0.2345 [0.202, 0.269] |
| FiQA test, high overlap | 299 | 0.3631 [0.326, 0.400] | 0.5005 [0.460, 0.540] | 0.5176 [0.478, 0.557] | 0.4565 [0.418, 0.496] |

The slice comparisons below are exploratory. Holm-Bonferroni covers all 18 slice comparisons of a dataset.

| Slice | `dense_bge_base` vs `bm25` | p_adj | `hybrid_linear_bge_base` vs `dense_bge_base` | p_adj |
|---|---|---|---|---|
| SciFact test, low overlap | +0.1095 | 0.0072 | +0.0138 | 1.0000 |
| SciFact test, high overlap | -0.0109 | 1.0000 | +0.0188 | 0.0072 |
| FiQA test, low overlap | +0.1698 | 0.0072 | +0.0050 | 0.3487 |
| FiQA test, high overlap | +0.1374 | 0.0072 | +0.0171 | 0.0072 |

- On SciFact the entire dense advantage comes from low-overlap queries. With high overlap, BM25 and `dense_bge_base` do not differ significantly.
- On FiQA the dense retriever wins in both halves. Shared vocabulary alone is not enough there. A likely reason is that many terms of finance questions are common in the corpus and discriminate poorly.
- Fusion over `dense_bge_base` has a significant gain in the high-overlap half of both datasets, where BM25 is strongest, but not in the low-overlap half. This does not show that fusion helps mainly at high overlap. On SciFact the two gains are similar (+0.0138 and +0.0188), and a bootstrap that resamples each half independently finds no significant difference between them.

### Query length and numbers

| Slice | n | `bm25` | `dense_bge_base` | `hybrid_linear_bge_base` | dense vs `bm25` | p_adj |
|---|---|---|---|---|---|---|
| SciFact test, short | 163 | 0.7057 | 0.7316 | 0.7525 | +0.0259 | 1.0000 |
| SciFact test, long | 137 | 0.6632 | 0.7509 | 0.7612 | +0.0877 | 0.0072 |
| SciFact test, numeric | 114 | 0.6867 | 0.7834 | 0.7858 | +0.0966 | 0.0072 |
| SciFact test, verbal | 186 | 0.6860 | 0.7141 | 0.7385 | +0.0280 | 1.0000 |
| FiQA test, short | 363 | 0.2501 | 0.3964 | 0.4072 | +0.1463 | 0.0072 |
| FiQA test, long | 285 | 0.2530 | 0.4188 | 0.4291 | +0.1658 | 0.0072 |
| FiQA test, numeric | 75 | 0.2197 | 0.4092 | 0.4102 | +0.1895 | 0.0072 |
| FiQA test, verbal | 573 | 0.2555 | 0.4058 | 0.4177 | +0.1503 | 0.0072 |

Short means at most 12 words on SciFact and 11 on FiQA. Numeric means that the query contains a digit or a percent sign, which includes names such as "IL-6" or "401k".

The common advice that BM25 is the safer choice for queries with numbers and identifiers is not supported here. The dense advantage is larger on numeric queries than on verbal ones in both datasets. We did not test that difference between slices, and FiQA has only 75 numeric queries.

### Concrete cases

The cases are chosen by a fixed rule, the largest NDCG@10 margin or rank drop, so they are clear examples and not typical queries. The three clearest cases per category, where that many exist, are in [`error_cases.json`](data/error_cases.json).

| | SciFact test | FiQA test |
|---|---|---|
| Queries where `bm25` beats `dense_bge_base` | 43 | 82 |
| - mean lexical overlap | 0.60 | 0.72 |
| Queries where `dense_bge_base` beats `bm25` | 85 | 332 |
| - mean lexical overlap | 0.45 | 0.60 |
| Queries where `hybrid_linear_bge_base` beats both | 16 | 75 |

**BM25 wins on rare exact terms (SciFact 1024).** "Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes." The relevant abstract on 3D chromosome structure contains "CTCF", which occurs in 9 documents. BM25 ranks it 1, `dense_bge_base` 41. The dense top result is about repeat instability, which is related to mutations but misses the entity.

**Dense wins when the surface form differs (SciFact 1200).** "The binding orientation of the ML-SA1 activator at hTRPML2 is different from the binding orientation of the ML-SA1 activator at hTRPML1." The relevant document writes "TRPML1", so the query's "hTRPML1" matches 0 documents. BM25 does not retrieve it in its top 100. `dense_bge_base` ranks it 1. This is an identifier query that favours the dense retriever.

**Fusion combines partial evidence (FiQA 9644).** "If early exercise is a bad idea, why American option is more expensive than European [duplicate]" BM25 ranks the relevant answer 7, `dense_bge_base` 2. Each has different wrong documents above it, and linear fusion puts the answer first.

**The reranker drops a correct first result (SciFact 70).** "Activation of PPM1D suppresses p53 function." Dense and RRF both rank a relevant abstract on PPM1D mutations first. The cross-encoder moves it to rank 31 and prefers an abstract on p53 and HER-2/neu, matching the common gene and missing the rare one. The pair has 436 tokens, so nothing was cut off. On FiQA 2264 ("Personal Tax Return software for Linux?") a correct answer falls from rank 1 to 15 with a pair of only 47 tokens.

Falls this deep are rare. Of the relevant documents that dense and RRF both rank first, the reranker keeps 139 of 163 in first place on SciFact and 127 of 165 on FiQA. Only 2 per dataset leave the top 10. Collapses like these are too few to explain the average deficit on SciFact by themselves.

**Some errors are probably missing labels.** For FiQA 6849 ("What do the points in a stock market index epresent?"), the first dense result begins "Points are the units of measurement of the index." It looks relevant, but it has no judgment and counts as wrong. FiQA has 2.6 relevant documents per test query, so its absolute scores probably understate all systems.

## 6. Recommendations and limitations

| Situation | Choice | Evidence |
|---|---|---|
| No GPU, sub-millisecond latency, or queries that reuse the wording of the documents | `bm25` | p95 below 1 ms on all splits. On high-overlap SciFact queries it scores 0.915 against 0.904 for `dense_bge_base`. A poor choice for FiQA-like questions (0.251). |
| Limited index memory or frequent re-indexing, top-10 quality matters | `dense_bge_small` | NDCG@10 on FiQA within 0.003 of `dense_bge_base` at about half the index memory. On SciFact it did not significantly beat BM25. |
| Best quality, and a validation set for `alpha` | `hybrid_linear_bge_base` | Highest NDCG@10 on both test sets. Adds 38 MiB of BM25 index on FiQA and less latency than the measurement noise. |
| Two retrievers of similar strength, no validation data | `hybrid_rrf_*` | Not when one retriever is much weaker, as on FiQA. |
| Adding `ms-marco-MiniLM-L-6-v2` as a reranker | not recommended | Slower than `dense_bge_small`, with lower NDCG@10 point estimates on all splits. For `bm25_rerank` the deficit is significant only on FiQA (SciFact: p_adj = 0.2839). It does improve plain BM25 on FiQA. |

`alpha = 0.80` transferred from FiQA to SciFact without retuning. Two datasets are not enough to call it a universal default.

**Limitations**

- Two English datasets. The corpora differ in domain, length and size at once, so differences between them cannot be attributed to one factor.
- One small reranker was tested, at a depth of 50. Larger or domain-adapted cross-encoders may behave differently.
- BM25 runs with default `k1` and `b`. Tuning could narrow its gap to the dense systems.
- Latency was measured once per split, with batch size 1, on a consumer laptop GPU. It does not predict server throughput or batched serving.
- Exact search was used throughout. Approximate indexes trade recall for speed and were not evaluated.
- SciFact has 300 test queries. Its two borderline effects (+0.0161 and +0.0275 NDCG@10) are at the edge of what this sample can resolve after correction.
- The p-values cover query sampling only. They do not cover label noise, training randomness or the choice of datasets.
- Holm-Bonferroni is applied within each family, not across datasets, slices and diagnostics together.

## References

- **BEIR:** N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks Track. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
- **SciFact:** D. Wadden, S. Lin, K. Lo, L. L. Wang, M. van Zuylen, A. Cohan, H. Hajishirzi. *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020. [arXiv:2004.14974](https://arxiv.org/abs/2004.14974)
- **FiQA:** M. Maia, S. Handschuh, A. Freitas, B. Davis, R. McDermott, M. Zarrouk, A. Balahur. *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.* Companion of The Web Conference 2018. [doi:10.1145/3184558.3192301](https://doi.org/10.1145/3184558.3192301)
- **BGE v1.5:** S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, J.-Y. Nie. *C-Pack: Packed Resources For General Chinese Embeddings.* SIGIR 2024. [arXiv:2309.07597](https://arxiv.org/abs/2309.07597). Model cards: [`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), [`bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5)
- **RRF:** G. V. Cormack, C. L. A. Clarke, S. Buettcher. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
- **MS MARCO:** P. Bajaj et al. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* 2016. [arXiv:1611.09268](https://arxiv.org/abs/1611.09268). Reranker trained on its passage ranking task: [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)

**Dataset attribution.** The queries and short, truncated document excerpts in [`error_cases.json`](data/error_cases.json) and in section 5 come from [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) and [`BeIR/fiqa`](https://huggingface.co/datasets/BeIR/fiqa). The BEIR authors distribute both under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the excerpts remain under that license. The MIT License of this repository does not apply to them.
