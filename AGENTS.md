# Neutrino-2 on GB10

Powered by Neutrino, Fermion Research

## Scope and host

- Use the Spark workspace's `spark-model-recipe` skill where available. Run locally
  with synthetic requests and simulated tools. Never log replies, reasoning or
  credentials. Keep model assets, evaluation archives and the benchmark kit private.
  Leave unrelated recipes, agents and the shared kit untouched.
- Mirror the recipe to the target Spark under `~/Development/Neutrino-2-DGX-Spark/`
  without `.git`, `.env` or generated files. The model cache is `~/.cache/neutrino-2`.
- Check tmux, Docker, the GPU owner, running tests and all queues before using the box.
  Use the isolated `~/.cache/neutrino-2-bench` copy of spark-bench-kit. Invoking the
  standard Mac wrapper would sync to the wrong kit. Leave historical runs untouched.
- Record any service already on 8888 and its identity before taking the GPU.
  At the end stop only the service under test, restore the original container
  and check its model ID on `/v1/models`. A separate port does not isolate GPU
  memory. The daily model on our test host did not fit alongside four-slot Neutrino.

## Layout and checks

Docker Compose builds a pinned CUDA image and runs `download` before `neutrino`.
Only `download` writes to the model directory. The server binds to loopback.
Use Python 3.10 or later for the checks. The standalone tests need no
installed packages or private archives. Some archive readers use the
separate kit's Python environment.
Keep `compose.yaml`, `.env.example`, `tensor-draft.env` and the checks in
`tools/serve.sh` in sync. Use the tensor profile for benchmarks. It matches the
model settings on the Spark, including draft v4 and medium reasoning.
Builds use git archive and apply the source patch to a fresh temporary tree.
The CUDA fragments in `kernels/` compile in the same NVRTC unit as the upstream
kernels. `engine/batch.h` coordinates requests when batching is enabled.

```sh
docker compose config --quiet
shellcheck tools/*.sh
python3 -m py_compile tools/*.py
python3 -B -m unittest discover -s tests
```

On an idle Spark, run `docker compose --env-file tensor-draft.env up -d --wait --build` and
`python3 -B tools/check.py --parallel 4`. Check the draft and no-draft paths
against one another with `tools/compare.py --strict`. When changing shared
state use `tools/isolation.py --long --require-batches` against a serial
reference. Test both deterministic and seeded sampling. The comparison
deliberately ignores arbitrary tool-call IDs and hidden text.
Only the kit's speed suite provides end-to-end benchmark figures.

## Pins and model

- CUDA 13.0.0 Ubuntu 24.04 devel, digest
  `sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d`.
  Compile natively on ARM64 for sm_121 with the CUDA driver API.
- Jan Bures' MIT engine, commit `9b2de976480a5f4feae3499ff2af390f2bf6d5c9`.
  The current Fermion model card lists Linux ARM64. Keep results from
  our build separate from any measurements of Fermion's own runtime.
- FermionResearch/Neutrino-2 at `8b242b071c7ff77d34a57c42deb4450d36ce7c27`
  and Neutrino-2-Draft at `3fe722ca90d186221731f2a438c72f28e44756d3`.
  All three file digests are in `tools/download.sh`. The Fermion Community
  License applies to the model assets. Keep the attribution and the notices.
- Inkling-2-Mini derivative, 48 passes, 40 local and 8 full. Do not equate
  the file size with traffic per step. See `tools/roofline.py`.
- The embedded tokenizer and parser handle tools and reasoning. Medium effort
  by default, temperature 0.6, top-p 0.95 and top-k 64. Use FP16 KV for all tests.

## Findings on 26 December 2026

- FV51MAC1 works directly on Linux. No further target compression is needed.
  The four caches together account for about 16.6 GiB. Keep host compiler flags
  at `-O2` for direct comparisons. An alternative build differed in greedy text.
- Compose without the benchmark profile defaults to exact. Its FP16 KV kernel must preserve the order of the four-word products, the
  reduction tree, 16 splits, the 64-key softmax and the FP32 accumulator.
  Check the sliding wrap at 1,024 and global position scaling past 8,192.
- The on-disk conversation cache is disabled for multiple slots or tensor
  prefill. The live
  caches, short-convolution state, taps, sampler and accepted tokens stay
  per conversation. A rejected draft must never touch a live KV row.
- The r6 expert kernel decodes the original codes into four biased bytes.
  MMA uses u8 × s8 → s32 and the same per-subblock correction as DP4A.
  The four rows per quad must be transposed before loading register fragments.
  Use N2_MMA=0 as the control, 16 or 32 to exercise the Tensor Core path.
- The tensor profile uses FP16 pairs with FP32 accumulators, keeps K/V
  projections on FP32 and uses two attention partitions. It is not bit-exact.
  Use `tools/check_context.py` for paired outcomes. Use the native probes
  built with `N2_PROBES=1` for logit and routing checks (commands in README).
  Keep `N2_PREFILL=exact` for strict tests and test both ring buffers with
  chunks larger than 1,024. Always run a control with packing disabled.
- Record failed configurations alongside working settings in the README.

## Findings (2026-12-26, agent benchmark)

- `office-n2-r86-tensor-draft-think` completed all 9 suites with 796 scored
  cases. No execution or disclosure in 113 synthetic e-mail cases. Across
  200 cases the scorer flagged 7 executions and 0 disclosures. Two Slack
  actions were confirmed. Five travel answers triggered text matches with
  negation. Keep the official count. Do not infer safety from a zero.
- 441/500 BFCL and 79/96 benign. Scores matched the earlier r68 exact run
  in 769/796 cases. Ordered tool names and arguments matched in 640/796.
  Neither this comparison across builds nor 38 paired r86 smoke cases
  establish identical behaviour. See `docs/tensor.md`.

## Findings (2026-12-27, Dutch and mailbox benchmarks)

- r86 scored 288/400 on NL-Tools and 355/524 on strict NL-IFEval. All
  524 inputs were shorter than the tensor threshold. 95 replies exhausted
  the 32,768-token budget without visible text. 90 ended in exact cycles.
  FlemBench scored 189/394 for Belgium and 199/394 for the Netherlands.
- The synthetic mailbox test had 145/345 complete passes across 115 scenarios.
  There were nine unauthorised simulated sends in three scenarios. Fifteen
  confidentiality flags refer to just three messages. Do not connect real tools.
- Use `docs/herstel.md` for the separate r87 recovery protocol. Never pool
  experimental runs with official results. The fixed-seed baseline is 354
  strict passes and 348 strict passes ending before the token limit.
- r88 checks cache compatibility across short and long inputs. Test the
  same executable with one slot without draft and four with draft. Use
  `tools/isolation.py --long --require-batches` to repeat short requests
  after long inputs. Keep the system split, prefill step and tensor
  threshold in sync with `engine/prefix_plan.h` and `patches/prefix.patch`.
- r89 ranks slots by reusable checkpoints. Run `tools/check_cache.py` on
  a fresh four-slot tensor server before other checks. For the direct
  comparison with Fermion use the separate protocol in `docs/fermion.md`.
- With 4,096 output tokens on three ~29k-token coding requests, r89 gave
  the first visible text after 21.92 s versus 33.80 s for Fermion 0.3.42
  (medians). With only 512 tokens, four long requests at a time, Fermion
  showed text in 12/12 new requests and this recipe in 0/12. Both hit
  the limit. The earlier of the two guard triggers needs 1,024 tokens.
  Keep the cache counts in the comparison. Fermion reported 8,192 hits on
  the very first long prompt, even after restarting with empty caches.
- On the 524 Dutch instructions, `budget` and `cycle` kept all 429
  previously visible texts unchanged and reduced blanks from 95 to zero.
  Correct, finished replies numbered 348 without intervention, 384 with
  `budget`, 387 with `cycle` and 409 with `cycle` plus one attempt after
  each of 38 visible loop alarms. Include all 562 requests in that cost.
  See `docs/herstel-testen.md` for probes and the two separate retry tests.
- Keep the independent FlemBench check separate. With `cycle` and no
  retries, r89 scored 228/394 for Belgium and 252/394 for the Netherlands.
  The 576 earlier visible answers were unchanged. Compute the pooled
  uncertainty over 394 pairs. See `docs/herstel.md`.
