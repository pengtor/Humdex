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
