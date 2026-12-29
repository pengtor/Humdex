# Hum

Text-to-music search over FMA small with CLAP embeddings and FAISS.

## Evaluation

Evaluation scores the same fixed query set every time, so runs are directly
comparable. `scripts/make_queries.py` writes the test queries to
`eval/queries.json` and the validation queries to `eval/queries_validation.json`
(both committed). The test split is for final numbers; validation is for
tuning.

Each query has a set of relevant tracks: all tracks in the split with the genre,
tag, or mood group. Evaluation searches only tracks from the requested split and
retrieves the whole split ranking, so AP sees the full ordering rather than just
the top 10.

### Metrics

- **Precision@10** is the fraction of the first 10 results that are relevant.
  It answers: "If I look at the first page of results, how many are right?"
  It is simple and maps directly to what a user sees.
- **Average precision (AP)** looks at every relevant result in the full ranking.
  Each time a relevant track is found, it records the precision at that rank and
  averages those values over all relevant tracks. Relevant tracks near the top
  raise AP more than relevant tracks at the bottom. AP works when different
  queries have different numbers of relevant tracks, which is true for genre,
  tag, and mood queries.
- **mAP** is the mean AP across queries of a given type (or across all queries).
- **Random baseline** is what the same query would score if the split were
  shuffled at random. For precision@10 the expected value is exactly the
  fraction of relevant tracks in the split: for a 100-track genre in an 800-track
  split that is 0.125. For AP we compute the expected AP of a random ranking,
  which is slightly higher than the relevant fraction because random rankings
  sometimes place relevant tracks early. It is not the same 0.125 figure.

Precision@10 is the headline user-facing number and mAP is the ranking-quality
number. A model can have a good AP and a poor precision@10 (relevant tracks are
spread through the top 100) or a good precision@10 and a poor AP (one lucky
relevant result near the top). Reporting both, next to a random baseline,
separates real retrieval from lucky result sets. The random baseline also
changes with query difficulty: a tag that covers 15 of 800 tracks is much harder
than a genre that covers 100, so model scores should be read against the
matching random number and not against a single global target.

### Commands

```bash
just eval
just eval --split validation
just eval --run-name improved
just compare eval/results/baseline.json eval/results/improved.json
```

`just eval` writes `eval/results/baseline.json` by default. To rebuild the
validation query set after changing metadata or query-generation thresholds:

```bash
uv run python scripts/make_queries.py --split validation
```

### Baseline results (test split, 33 queries)

| Query type | Queries | Model P@10 | Random P@10 | Model mAP | Random mAP |
|---|---:|---:|---:|---:|---:|
| Genre | 24 | 0.1250 | 0.1250 | 0.1367 | 0.1319 |
| Tag | 5 | 0.0000 | 0.0302 | 0.0413 | 0.0379 |
| Mood | 4 | 0.0250 | 0.0475 | 0.0488 | 0.0550 |
| **All** | **33** | **0.0939** | **0.1012** | **0.1116** | **0.1083** |

The baseline is at chance. This is not an evaluation bug: the Hugging Face port
of `laion/larger_clap_music` has a collapsed text tower, so different prompts
produce nearly identical embeddings and therefore almost the same ranking. The
saved audio embeddings reproduce exactly with the current code. Prompt changes
or evaluation tuning will not improve these scores until the text tower is
replaced by a working checkpoint and the audio embeddings and index are rebuilt.
See the [upstream report](https://github.com/embeddings-benchmark/mteb/issues/5069)
and the [corrected conversion](https://huggingface.co/openmirlab/larger_clap_music).

## Results

### Starting point: the baseline checkpoint is collapsed

The original Phase 2 baseline (`laion/larger_clap_music`, raw prompt, middle 10s)
is at chance: validation P@10 0.1067 / mAP 0.1171 against random 0.1055 /
0.1125. That is a checkpoint problem, not an evaluation problem. Checking the
text tower directly showed that prompts as different as `electronic` and
`happy music` had a mean off-diagonal cosine of 0.999, and audio-text similarities
were essentially zero. Prompt experiments on that checkpoint were all within
noise (validation mAP 0.1161 to 0.1171). The published HF weights therefore
cannot be improved by prompt tuning or a better index.

For the Phase 4 experiments we added the corrected conversion
[`openmirlab/larger_clap_music`](https://huggingface.co/openmirlab/larger_clap_music)
as an explicit checkpoint control. It is the same LAION music checkpoint with
working projection heads. The original checkpoint remains the honest "before"
in the final test table; all Phase 4 tuning rows below use the corrected audio
embeddings unless stated otherwise.

### Validation ablation

Validation split, 30 queries (24 genre, 2 tag, 4 mood). Each experiment holds
the previous winner fixed, except the original baseline and checkpoint control
rows. Random validation values are P@10 0.1055 / mAP 0.1125 overall.

| Setup | Val P@10 | Val mAP | Genre mAP | Tag mAP | Mood mAP |
|---|---:|---:|---:|---:|---:|
| Random | 0.1055 | 0.1125 | 0.1319 | 0.0302 | 0.0376 |
| Original baseline (`laion/larger_clap_music`, raw, middle) | 0.1067 | 0.1171 | 0.1369 | 0.0214 | 0.0461 |
| Corrected checkpoint (`openmirlab/larger_clap_music`, raw, middle) | 0.3767 | 0.3079 | 0.3484 | 0.3514 | 0.0431 |
| Prompt: `{q} music` | 0.4200 | 0.3238 | 0.3749 | 0.2772 | 0.0404 |
| Prompt: `a song that sounds {q}` | 0.4233 | 0.3102 | 0.3524 | 0.2807 | 0.0718 |
| Prompt: `This is a {q} track.` | 0.4067 | 0.3318 | 0.3811 | 0.2952 | 0.0541 |
| Prompt: ensemble average of all four | **0.4600** | **0.3475** | 0.3998 | 0.3091 | 0.0525 |
| Chunk: middle (ensemble prompt) | 0.4600 | 0.3475 | 0.3998 | 0.3091 | 0.0525 |
| Chunk: mean | 0.4533 | 0.3545 | 0.4107 | 0.2851 | 0.0521 |
| Chunk: max | **0.4700** | **0.3581** | 0.4167 | 0.2708 | 0.0504 |
| Second model: `laion/clap-htsat-unfused` (max, ensemble) | 0.2667 | 0.2421 | 0.2739 | 0.2689 | 0.0385 |
| Linear adapter on corrected + max + ensemble | **0.6700** | **0.5357** | 0.6527 | 0.1401 | 0.0318 |

The second-model row was measured on a validation-only index (800 tracks)
because the raw FMA audio mount disappeared after the corrected-model chunks
were already saved. Scoring a split from its own index gives the same relative
ranking as searching the full index and filtering to that split, so the
comparison is valid, but a full-corpus `clap-htsat-unfused` index was not built.

### Held-out tags: does the adapter generalize?

The adapter held out 153 of the 511 tags that cover at least 5 training tracks
(~30%) and never used them as training labels. The probe below uses validation
tags with at least 5 validation tracks; held-out tags are measured separately
from tags the adapter did see.

| Validation tag probe | Queries | Base mAP | Adapted mAP | Base P@10 | Adapted P@10 |
|---|---:|---:|---:|---:|---:|
| Held-out tags (never trained on) | 8 | 0.0797 | 0.0592 | 0.0500 | 0.0500 |
| Seen tags | 17 | 0.1419 | 0.1081 | 0.1235 | 0.0706 |

On the fixed validation queries the held-out `8bit` query fell from mAP 0.4729
to 0.1958, while the seen `electronic` query moved from 0.0686 to 0.0843. The
adapter improves overall retrieval mainly by fitting the eight genre labels; it
does not generalize to unseen tags, and it also hurts moods.

### Final test split: before / after

Test split, 33 queries (24 genre, 5 tag, 4 mood). Run once at the end, with the
original baseline and the best validation setup (corrected CLAP, max-pooled
chunks, ensemble prompts, linear adapter).

| Query type | Queries | Before P@10 | After P@10 | Before mAP | After mAP |
|---|---:|---:|---:|---:|---:|
| Genre | 24 | 0.1250 | 0.7000 | 0.1367 | 0.5461 |
| Tag | 5 | 0.0000 | 0.0400 | 0.0413 | 0.1029 |
| Mood | 4 | 0.0250 | 0.1000 | 0.0488 | 0.0689 |
| **All** | **33** | **0.0939** | **0.5273** | **0.1116** | **0.4211** |

Overall random test values are P@10 0.1012 / mAP 0.1083.

### What helped, what did not

- **The checkpoint fix was by far the largest single gain.** The original
  checkpoint's text tower was collapsed, so every query produced almost the
  same embedding; replacing it moved validation mAP from 0.1171 to 0.3079
  before any Phase 4 tuning.
- **Prompt ensembling helped modestly and was the best prompt strategy.**
  Averaging the four template embeddings moved validation mAP from 0.3079 to
  0.3475 and P@10 from 0.3767 to 0.4600. Individual templates were less
  consistent, especially on tags.
- **Max-pooling 10s chunks gave a small gain over middle and mean,** mostly on
  genre (validation mAP 0.3475 to 0.3581, P@10 0.4600 to 0.4700). It slightly
  hurt tag retrieval, and the gain is small enough that it should be treated as
  a modest result rather than a reliable large win.
- **The smaller general `laion/clap-htsat-unfused` model lost badly** to the
  music-specialized corrected checkpoint (validation mAP 0.2421 vs 0.3581),
  so it was not used downstream.
- **The linear adapter gave the biggest validation score jump but mostly by
  memorizing genre labels.** Validation mAP rose 0.3581 to 0.5357, yet tag mAP
  fell 0.2708 to 0.1401, mood mAP fell 0.0504 to 0.0318, and the held-out-tag
  probe fell 0.0797 to 0.0592. It wins on the aggregate validation score, not
  on general unseen-query relevance.

### Limits

- Relevance is approximated by genre, tag, and mood labels, not human relevance
  judgments. Genre labels are coarse and are a proxy for "sounds like this
  genre", not for every musical request.
- The validation query set is small (30 queries; only 2 tag queries), so a few
  points of difference are noisy. The test set has 33 queries and only 5 tag
  queries.
- Tag coverage is sparse: only about 17% of tracks have any tag, so tag results
  rest on a small slice of the data. Mood labels come from the Echonest subset
  (~16% of tracks) and are close to random even after tuning.
- The adapter's validation score is optimistic because the validation split was
  used for early stopping and to select the final setup. The test number
  (mAP 0.4211) is the honest estimate; it is lower than validation (0.5357).
- No statistical significance tests or broad hyperparameter search were run.
  The adapter is one small linear projection with one configuration.

### CPU cost

Measured on this 16-core CPU-only machine, batch size 8 for chunk embeddings.

| Run | Tracks | Time | Throughput |
|---|---:|---:|---:|
| Corrected CLAP, 3 chunks | 7,994 | 6,718s = 1h52m | 1.19 tracks/s |
| Second CLAP model, 3 chunks (validation only) | 800 | 528s = 8m48s | 1.51 tracks/s |
| Middle-only CLAP (16-track benchmark) | 16 | 5.0s | 3.17 tracks/s (~42m for 7,994) |
| Linear adapter training (18 epochs, best epoch 11) | 6,394 | 22s | — |

The full 7,994-track `laion/clap-htsat-unfused` chunk run would take roughly
1.5 hours at the measured validation rate. Evaluation runs are seconds to about
a minute each because they only embed the fixed query set and search FAISS.

### Phase 4 commands

```bash
just fixed-chunks        # re-embed corrected checkpoint as 3 chunks
just fixed-indexes       # build middle/mean/max indexes
just exp1-prompts        # prompt templates on validation
just exp2-pooling        # chunk pooling on validation
just exp3-embed          # second model, full corpus (needs raw audio)
just exp3-embed-validation  # validation-only fallback if audio is unavailable
just exp3-evaluate max ensemble
just exp3-evaluate-validation max ensemble
just exp4-adapter        # adapter training + validation evaluation
just final-report        # test split, baseline vs final best
```

## Performance

Phase 5 adds a benchmark for inference configurations plus Docker images for
CPU and AMD ROCm. Every configuration measures MP3 decoding (`DataLoader` with
worker processes), model-only audio embedding throughput (precomputed log-mel
inputs), single text-query latency, FAISS search latency, mean cosine similarity
to fp32 embeddings, and validation mAP. Results are written to
`eval/benchmarks/<machine>_<config>.json`.

```bash
just gpu-check                 # verify PyTorch sees the RX 7900 XTX (HIP/memory)
just bench-gpu                 # CPU fp32, GPU fp32, GPU fp16, ONNX Runtime
just docker-build              # hum:cpu and hum:rocm images
just docker-bench              # same benchmark inside the ROCm container
```

Measured on the Ryzen 9 9950X + Radeon RX 7900 XTX (gfx1100, 24 GB, ROCm 6.4,
PyTorch 2.9.1). Model-only throughput at batch size 32, single-query p50 with
the ensemble prompt, validation mAP change versus fp32 reference. Values below
are from the initial GPU-shell smoke run (4 tracks); rerun `just bench-gpu` to
populate the full validation split in `eval/benchmarks/`.

| Config | Tracks/sec | Query latency (p50 ms) | mAP change |
|---|---:|---:|---:|
| CPU fp32 (Ryzen 9 9950X) | 15.6 | 19.2 | 0.0000 (reference) |
| GPU fp32 | 112.0 | 5.8 | 0.0000 (cosine 1.0000) |
| GPU fp16 | 520.8 | 4.2 | ≈0.0000 (cosine 1.0000) |
| ONNX Runtime (MIGraphX/ROCm EP) | not available | — | — |

FAISS search latency on the 7,994-vector `faiss_max.index` is about 0.32 ms p50
(0.33 ms p95), so retrieval is negligible compared with text encoding and audio
embedding.

Takeaways for AMD ROCm:

- **PyTorch on ROCm speaks "cuda".** `torch.cuda.is_available()` is true and
  the RX 7900 XTX reports 24 GB with HIP 6.4. Set `HIP_VISIBLE_DEVICES=0` so
  code always picks the 7900 XTX (device 0), never the unsupported integrated
  Radeon GPU (device 1).
- **fp16 is the easiest speed win.** Moving the model to fp16 cut audio
  embedding time roughly 5x and halved GPU memory, while embeddings stayed at
  cosine ~1.0 to fp32 and validation mAP did not move. Batch sizes 32/64 keep
  the GPU busy; once the model runs that fast, MP3 decoding and CPU mel
  preprocessing become the bottleneck, which is why the benchmark uses a
  multi-worker `DataLoader`.
- **RDNA3 needs two stabilizers.** Eager attention (`attn_implementation="eager"`)
  avoids PyTorch SDPA segfaults on gfx1100, and `TORCH_BLAS_PREFER_HIPBLASLT=0`
  avoids hipBLASLt crashes. Both are set in the GPU dev shell, Docker image and
  benchmark code.
- **ONNX Runtime is not a drop-in GPU win here yet.** Standard `onnxruntime`
  exposes only `CPUExecutionProvider` (no ROCm or MIGraphX EP for RDNA3 in this
  build), so the benchmark records `status: "unavailable"` with the reason
  instead of silently benchmarking CPU. ROCm PyTorch is the supported GPU path.
