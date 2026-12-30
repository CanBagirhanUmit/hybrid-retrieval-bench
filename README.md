# hybrid-retrieval-bench

[![CI](https://github.com/CanBagirhanUmit/hybrid-retrieval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/CanBagirhanUmit/hybrid-retrieval-bench/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## What This Project Does (In Plain English)

There are two common ways to build a search engine:

- **Keyword search** looks for the exact words you typed. It is fast and cheap, but it misses synonyms and rephrased questions.
- **AI-based semantic search** tries to understand what you mean. It copes better with everyday phrasing, but it is slower and needs far more memory, and usually a GPU.

Many teams now combine the two, or add a second AI model that re-sorts the results. This project puts eight such setups through the same test, using real scientific claims and real finance questions.

**The question:** is AI search actually worth the extra cost, or do popular "plug-and-play" AI upgrades sometimes make search worse?

**The short answer:** both. It depends on what people search for and on how the pieces are combined.

- **Keyword search still holds its own when people use the same words as the documents.** On scientific queries that reused the documents' wording it did about as well as AI search, and it answered in under a millisecond without a GPU.
- **AI search wins clearly when people ask in their own words.** On finance questions it scored 0.41 out of 1, against 0.25 for keyword search. Blending the two, with most of the weight on the AI, gave the best score in both tests, though the extra gain was small.
- **Two popular shortcuts backfired.** Giving both engines an equal vote (a method called RRF) let the weaker one drag down the stronger one on finance questions. Adding a small "reranker" model made the best equal-vote setup at least six times slower, with no measurable improvement.

---

## Headline Results

Eight systems, two public [BEIR](https://github.com/beir-cellar/beir) datasets, one query at a time on a laptop with an RTX 3060 GPU. Bold marks the best value. New to these metrics? See the [glossary](#metric-glossary).

**SciFact test** (300 scientific claims, 5,183 paper abstracts)

| System | NDCG@10 | MRR@10 | Recall@50 | p95 ms | Index MiB | Peak VRAM MiB |
|---|---|---|---|---|---|---|
| `bm25` (keyword) | 0.6863 | 0.6492 | 0.8852 | **0.45** | **7.2** | **0** |
| `dense_bge_small` (AI, small) | 0.7129 | 0.6824 | 0.9250 | 17.95 | 7.9 | 553 |
| `dense_bge_base` (AI, larger) | 0.7404 | 0.7034 | 0.9477 | 12.75 | 15.5 | 1253 |
| `hybrid_rrf_bge_small` | 0.7237 | 0.6885 | 0.9443 | 15.64 | 15.1 | 553 |
| `hybrid_rrf_bge_base` | 0.7293 | 0.6934 | **0.9583** | 11.77 | 22.7 | 1253 |
| `hybrid_linear_bge_base` | **0.7565** | **0.7225** | 0.9510 | 15.75 | 22.7 | 1253 |
| `bm25_rerank` | 0.6853 | 0.6570 | 0.8852 | 72.21 | **7.2** | 384 |
| `hybrid_rrf_bge_base_rerank` | 0.6951 | 0.6623 | **0.9583** | 90.57 | 22.7 | 1253 |

**FiQA test** (648 finance questions, 57,638 forum answers)

| System | NDCG@10 | MRR@10 | Recall@50 | p95 ms | Index MiB | Peak VRAM MiB |
|---|---|---|---|---|---|---|
| `bm25` (keyword) | 0.2514 | 0.3075 | 0.4786 | **0.62** | **37.9** | **0** |
| `dense_bge_small` (AI, small) | 0.4035 | 0.4879 | 0.6211 | 12.27 | 87.9 | 556 |
| `dense_bge_base` (AI, larger) | 0.4062 | 0.4854 | **0.6655** | 11.84 | 172.4 | 1259 |
| `hybrid_rrf_bge_small` | 0.3652 | 0.4374 | 0.6358 | 13.18 | 125.8 | 556 |
| `hybrid_rrf_bge_base` | 0.3681 | 0.4407 | 0.6461 | 14.18 | 210.2 | 1259 |
| `hybrid_linear_bge_base` | **0.4169** | **0.4951** | **0.6655** | 13.17 | 210.2 | 1259 |
| `bm25_rerank` | 0.3370 | 0.4112 | 0.4786 | 71.56 | **37.9** | 384 |
| `hybrid_rrf_bge_base_rerank` | 0.3732 | 0.4427 | 0.6461 | 86.64 | 210.2 | 1259 |

"Index" is the memory of the search index without model weights. Dense embeddings are held in GPU memory. "Peak VRAM" includes building the index, which is the expensive part: answering queries on SciFact peaks at 442 MiB with `dense_bge_base` and 820 MiB when its RRF hybrid is reranked, against 1,253 MiB for indexing. On FiQA the same figures are 596, 972 and 1,259 MiB.

**How far to trust these numbers** (significant means p_adj < 0.05 after Holm-Bonferroni correction):

- **Linear fusion vs. `dense_bge_base`:** significant on FiQA (+0.0106 NDCG@10, p_adj = 0.0052) but only **borderline on SciFact** (+0.0161, p_adj = 0.0512), which we treat as inconclusive. With 50,000 instead of 5,000 resamples the SciFact value becomes p_adj = 0.0394. A verdict that depends on the number of resamples is not a confirmed gain, so it stays inconclusive.
- **`dense_bge_base` vs. `dense_bge_small`:** the SciFact gain (+0.0275) is **not significant** (p_adj = 0.0560). On FiQA there is no detectable difference (+0.0028, p_adj = 1.0000).
- **Latency:** differences of a few milliseconds between GPU encoder systems are noise. The same `dense_bge_base` index had a p95 of 20.3 ms on one FiQA split and 11.8 ms on another. Only the gaps between keyword search, one encoder pass and reranking are meaningful.

**External validity check.** Our own PyTorch encoding and exact search reproduce the published BGE v1.5 scores to within 0.0003:

| NDCG@10 | SciFact, ours | SciFact, published | FiQA, ours | FiQA, published | Source |
|---|---|---|---|---|---|
| `dense_bge_small` | 0.7129 | 0.7128 | 0.4035 | 0.4034 | [model card](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md) |
| `dense_bge_base` | 0.7404 | 0.7404 | 0.4062 | 0.4065 | [model card](https://huggingface.co/BAAI/bge-base-en-v1.5/blob/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a/README.md) |
| `bm25` | 0.6863 | 0.665 | 0.2514 | 0.236 | [BEIR paper](https://arxiv.org/abs/2104.08663), Table 2 |

The BM25 rows are not a like-for-like reproduction. The paper used Anserini with `k1 = 0.9`, `b = 0.4` and separate title and text fields. We use `k1 = 1.5`, `b = 0.75`, one combined field and a different stemmer (Snowball English; Anserini defaults to Porter).

## Key Negative and Non-Obvious Findings

The full evidence is in [`reports/ANALYSIS.md`](reports/ANALYSIS.md).

- **[Equal-weight RRF can hurt a strong retriever.](reports/ANALYSIS.md#41-unweighted-rrf-degrades-a-strong-dense-retriever)** On FiQA it loses 0.0381 NDCG@10 against the dense retriever it contains (p_adj = 0.0052). On SciFact the difference is not significant (-0.0111, p_adj = 0.8962).
- **[The lightweight reranker does not pay off.](reports/ANALYSIS.md#42-the-minilm-cross-encoder-does-not-pay-off-and-truncation-is-not-the-main-reason)** Both reranked systems are slower than `dense_bge_small` and have lower NDCG@10 point estimates on both datasets. For `bm25_rerank` the deficit is statistically significant only on FiQA (-0.0665, p_adj = 0.0052), not on SciFact (-0.0276, p_adj = 0.2839). `hybrid_rrf_bge_base_rerank` was not tested against `dense_bge_small`. Reranking the RRF results brings no significant change on SciFact (-0.0342, p_adj = 0.1368) or FiQA (+0.0051, p_adj = 1.0000). It does improve plain BM25 on FiQA (+0.0856, p_adj = 0.0052).
- **[A larger encoder buys recall, not a proven top-10 gain.](reports/ANALYSIS.md#43-a-larger-encoder-improves-recall-not-clearly-ndcg10)** Recall@50 rises significantly on SciFact (+0.0227, p_adj = 0.0084) and FiQA (+0.0444, p_adj = 0.0008), but NDCG@10 does not.
- **[Dense retrieval pays off when wording differs.](reports/ANALYSIS.md#5-query-slices-and-concrete-error-cases)** On SciFact queries that share few words with the relevant document it beats BM25 by 0.1095 (p_adj = 0.0072). On high-overlap queries the two do not differ significantly (0.9039 vs. 0.9148, p_adj = 1.0000).

## Figures

![NDCG@10 against p95 latency for all eight systems](reports/figures/pareto_ndcg_latency.png)

*Quality against speed: keyword search is by far the fastest, the weighted hybrid is the most accurate, and the rerankers (triangles) are slower and score below plain AI search.*

![NDCG@10 by lexical overlap between query and relevant document](reports/figures/query_slices_comparison.png)

*When a query shares few words with the right document (left group in each panel), AI search helps most. When it shares many, keyword search catches up on SciFact but not on FiQA.*

![NDCG@10 on FiQA validation by fusion weight alpha](reports/figures/alpha_sensitivity.png)

*How much to trust the AI side of the blend: anything between 70% and 95% works about equally well, while an equal split is clearly worse.*

## Metric Glossary

- **NDCG@10:** how good the first ten results are, from 0 to 1, with more credit for relevant results near the top.
- **MRR@10:** how high the first relevant result appears: 1 if it is first, 0.5 if second, 0 if it is not in the top ten, averaged over all queries.
- **Recall@50:** the share of all relevant documents that appear in the first fifty results.
- **p95 latency:** the time within which 95% of queries finish, so it shows the slow cases that an average hides.
- **Paired Bootstrap + Holm-Bonferroni:** checks whether a difference could be luck by resampling the same queries many times, then raises the bar because many comparisons are made at once.

## Architecture and Repo Layout

```text
query ─┬─> BM25 (CPU) ─────────────┐
       │                           ├─> fusion: RRF or weighted linear ──> optional cross-encoder ──> top k
       └─> BGE encoder + cosine ───┘
```

```text
configs/experiments.yaml     Pinned datasets and models, and every system definition
src/retrieval_bench/
  data/                      Download, normalization and integrity checks
  retrievers/                BM25, dense, hybrid fusion and cross-encoder reranking
  eval/                      IR metrics, significance tests and query slices
  api/                       FastAPI service: search, compare and benchmark summary
scripts/                     Prepare data, run the benchmark, analyze the results
reports/                     ANALYSIS.md, figures and the JSON behind every number
tests/                       Offline tests on synthetic data
Dockerfile, docker-compose.yml
```

## Quickstart

### One-command Docker demo

Needs no Python setup, dataset or GPU:

```bash
docker compose up --build
```

Interactive docs are at <http://localhost:8000/docs>. A fresh clone starts in **demo mode**: 18 built-in passages, a real BM25 index, and a character n-gram retriever that stands in for the neural one and is labelled `demo_`. Demo rankings only show how the API works. The benchmark results above are served by `/benchmark/summary`.

```bash
curl -s http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"query": "how can I stop getting a stroke from hypertension", "systems": ["bm25", "demo_hybrid_rrf"], "top_k": 3}'
```

BM25 puts a passage about mRNA vaccines first because it shares the word "how". Fusion moves the right passage up (response shortened):

```json
{
  "mode": "demo",
  "baseline": "bm25",
  "results": [
    {"system": "bm25", "results": [{"rank": 1, "doc_id": "sci-05", "title": "How mRNA vaccines train the immune system"}]},
    {"system": "demo_hybrid_rrf", "results": [{"rank": 1, "doc_id": "sci-02", "title": "Lowering high blood pressure protects the brain"}]}
  ],
  "comparisons": [
    {
      "baseline": "bm25", "system": "demo_hybrid_rrf", "jaccard_at_k": 1.0, "n_shared": 3,
      "documents": [
        {"doc_id": "sci-02", "baseline_rank": 2, "system_rank": 1, "rank_delta": 1, "change": "moved_up"},
        {"doc_id": "sci-01", "baseline_rank": 3, "system_rank": 2, "rank_delta": 1, "change": "moved_up"},
        {"doc_id": "sci-05", "baseline_rank": 1, "system_rank": 3, "rank_delta": -2, "change": "moved_down"}
      ]
    }
  ]
}
```

To serve real indexes from Docker, build them first (see below) and uncomment the volumes in [`docker-compose.yml`](docker-compose.yml). The default image serves BM25 only. Setting `INSTALL_NEURAL=1` before `docker compose up --build` adds CPU-only PyTorch for the dense and hybrid systems.

### Local install and tests

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,neural,api,analysis]"
pytest
```

For a GPU on Windows, install `torch` first from the matching [PyTorch index](https://pytorch.org/get-started/locally/). The default wheel there is CPU-only.

### Reproduce the benchmark and the analysis

```bash
python scripts/prepare_data.py
python scripts/run_benchmark.py --dataset fiqa --split validation --all   # tunes alpha
python scripts/run_benchmark.py --dataset fiqa --split test --all
python scripts/run_benchmark.py --dataset scifact --split test --all
python scripts/analyze_results.py
```

This downloads the pinned datasets and models, builds the indexes under `artifacts/`, and rewrites `reports/data/` and `reports/figures/`. Latencies will differ on other hardware.

### Run the API locally

```bash
uvicorn retrieval_bench.api.main:app
```

By default the service loads the real SciFact data once `data/processed/` has been prepared, and the demo corpus before that. `/health` and every search response state the active `mode`. Environment variables change what is served:

| Variable | Values | Default |
|---|---|---|
| `RETRIEVAL_MODE` | `auto`, `artifacts`, `demo` | `auto` |
| `RETRIEVAL_DATASET` | `scifact`, `fiqa` | `scifact` |
| `RETRIEVAL_SYSTEMS` | comma-separated names from the tables above | BM25, both dense and both `bge_base` hybrid systems |

```bash
# Demo corpus, even if real data is present
RETRIEVAL_MODE=demo uvicorn retrieval_bench.api.main:app

# Real FiQA indexes with three systems
RETRIEVAL_DATASET=fiqa RETRIEVAL_SYSTEMS=bm25,dense_bge_base,hybrid_linear_bge_base uvicorn retrieval_bench.api.main:app
```

In PowerShell, set variables first, for example `$env:RETRIEVAL_MODE = "demo"`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Active mode, dataset, corpus size, loaded and skipped systems |
| `GET /systems` | Type, settings and memory of each loaded system |
| `POST /search` | Ranked results from one system, with latency |
| `POST /compare` | 2 to 4 systems side by side, with overlap and rank changes against the first |
| `GET /benchmark/summary` | The offline results in this README, optionally with `?dataset=scifact` or `?dataset=fiqa` |

## Methodology, Data Integrity and Limitations

**Method**

- Datasets and models are pinned to exact revisions, and every metric is recomputed from saved rankings.
- The fusion weight `alpha = 0.80` was tuned on FiQA validation only and then frozen. SciFact never influenced it.
- Dense search is exact: every query is scored against every document. With at most 57,638 documents this takes milliseconds, and an approximate index such as FAISS HNSW or Qdrant would mix its own recall error into the comparison of model quality.
- Systems are compared per query with a paired bootstrap (5,000 resamples). Holm-Bonferroni covers the 13 comparisons on each test set.

**Data quirks found and handled**

- 2 SciFact query texts appear in both the train and the test split. No training data is used here, so the results are unaffected, but anyone fine-tuning on SciFact should remove them.
- 38 FiQA documents are empty. They stay in the index for comparability with other BEIR results, and none reaches the top 100 of any system.

**Limitations**

- Two English datasets cannot show that the findings hold in other domains or languages.
- One lightweight reranker (`ms-marco-MiniLM-L-6-v2`) was tested. Larger or domain-adapted ones may do better.
- BM25 uses untuned default settings (`k1 = 1.5`, `b = 0.75`). Tuning could narrow its gap.
- Latency was measured with one query at a time on a consumer laptop GPU. It does not predict server throughput.

## References

- **BEIR:** N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks Track. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
- **SciFact:** D. Wadden, S. Lin, K. Lo, L. L. Wang, M. van Zuylen, A. Cohan, H. Hajishirzi. *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020. [arXiv:2004.14974](https://arxiv.org/abs/2004.14974)
- **FiQA:** M. Maia, S. Handschuh, A. Freitas, B. Davis, R. McDermott, M. Zarrouk, A. Balahur. *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering.* Companion of The Web Conference 2018. [doi:10.1145/3184558.3192301](https://doi.org/10.1145/3184558.3192301)
- **BGE v1.5:** S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, J.-Y. Nie. *C-Pack: Packed Resources For General Chinese Embeddings.* SIGIR 2024. [arXiv:2309.07597](https://arxiv.org/abs/2309.07597). Model cards: [`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), [`bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5)
- **RRF:** G. V. Cormack, C. L. A. Clarke, S. Buettcher. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
- **MS MARCO:** P. Bajaj et al. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* 2016. [arXiv:1611.09268](https://arxiv.org/abs/1611.09268). Reranker trained on its passage ranking task: [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)

## License and Dataset Attribution

The code is released under the [MIT License](LICENSE).

The MIT License does not cover the benchmark text. [`reports/data/error_cases.json`](reports/data/error_cases.json) and the examples in [`reports/ANALYSIS.md`](reports/ANALYSIS.md) contain queries and short, truncated document excerpts from [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) and [`BeIR/fiqa`](https://huggingface.co/datasets/BeIR/fiqa). The BEIR authors distribute both under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the excerpts remain under that license. The underlying datasets are by Wadden et al. (SciFact) and Maia et al. (FiQA), cited above.
