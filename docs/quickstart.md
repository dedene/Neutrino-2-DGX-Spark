# Neutrino-2 on one DGX Spark

Powered by Neutrino, Fermion Research

This recipe builds [Jan Bures’ CUDA engine](https://github.com/jan-bures/neutrino2-pascal/tree/9b2de976480a5f4feae3499ff2af390f2bf6d5c9)
for Linux ARM64 and the GB10 GPU. The interesting file is
`neutrino-2-mac.weights`. The loader reads that file directly on Linux,
so there is no second quantization step. Four conversations share the
weights and each gets a separate 131,072-token FP16 cache.

The [Fermion model card](https://huggingface.co/FermionResearch/Neutrino-2)
also lists a Linux ARM64 runtime. See the [direct server comparison](fermion.md)
for the differences in weights, draft and caching. Read the [model licence](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md)
before downloading. The [MIT licence](../LICENSE) covers the recipe and
engine code. This repository contains no weights or evaluation transcripts.

## Start a local server

Use an idle Spark with Docker Compose, the NVIDIA Container Toolkit,
Python 3.10 or later and a free loopback port. Run these commands from
the repository root. Compose builds for `sm_121`, downloads the pinned
model, tokenizer and v4 draft, and verifies all three SHA-256 digests.
The files live in `~/.cache/neutrino-2`. The running server mounts them
read-only.

```sh
export PORT=8894
docker compose --env-file tensor-draft.env config --quiet
docker compose --env-file tensor-draft.env up -d --wait --build
curl -fsS "http://127.0.0.1:$PORT/health"
python3 -BS tools/check.py --url "http://127.0.0.1:$PORT" --parallel 4 --needle 8192
```

The OpenAI-compatible base URL is `http://127.0.0.1:8894/v1`. The model
ID is `neutrino-2`. The checks use a fictitious calendar. Keep real tools
disconnected, particularly tools that send mail or commit changes.

## Measure the wait

This standalone test sends a synthetic coding prompt with 948 log lines.
Each repetition has a different prefix. If you ran the checks above,
restart the server to clear its prompt cache. Check for zero `cached`
tokens in all three measurements.

```sh
docker compose --env-file tensor-draft.env restart --no-deps neutrino
docker compose --env-file tensor-draft.env up -d --wait --no-deps neutrino
python3 -BS tools/context.py --port "$PORT" --lines 948 --width 1 --reps 3 --limit 4096
```

`first_s` measures time to the first streamed fragment, which may contain
only internal tokens. `min_visible_s` is the wait for the first nonblank
text. With one request, `null` means no visible reply. The script prints
timings and counts only. Prefix reuse, batch width and output budget
all affect these numbers.

For a paired cold and warm comparison at two prompt lengths, restart
the service to clear the live caches, then run the following test.
It uses a smaller output budget to measure generation speed. In the
long cases the budget can run out before the answer begins.

```sh
docker compose --env-file tensor-draft.env restart --no-deps neutrino
docker compose --env-file tensor-draft.env up -d --wait --no-deps neutrino
results=$(mktemp -d)
python3 -BS tools/context.py --port "$PORT" --lines 4 948 --width 1 4 \
  --reps 3 --limit 512 --replay > "$results/tensor-draft.jsonl"
python3 -BS tools/context_report.py "$results/tensor-draft.jsonl"
```

## Results on GB10

The speed suite used build r86 with medium reasoning. The recipe builds
r89. Build r87 added an optional thinking limit. Build r88 checks the
prefill precision and chunk boundaries before reusing a prompt prefix.
It can reread part of a conversation to preserve the same arithmetic
as a fresh prompt. Build r89 picks the available slot with the longest
reusable prefix. Tensor prefill requires the in-memory cache.
The [benchmark profile](../tensor-draft.env) enables tensor prefill
and draft v4. Without the profile, Compose uses exact prefill.

| r86, one fresh prompt | Exact + draft v4 | Tensor + draft v4 |
|---|---:|---:|
| Input tokens | 28,901 | 28,913 |
| Median time to first token, three runs | 18.37 s | 10.70 s |
| Input tokens per second | 1,573 | 2,702 |

These are [benchmark suite medians](../README.md#vijf-snelheidsproeven-met-r86).
The [standalone coding test](context.md) above used different prompts.
Its median was 10.87 s to the first fragment and 21.92 s to visible text.
With a 512-token generation budget, fresh long inputs gave 77.7 tokens/s
for one conversation and 97.9 tokens/s in total for four. The weighted
decode rate of 124–131 tokens/s comes from a mix of 15 mostly shorter
prompts across three runs.

Half the 24 layers run three times. Of the 48 passes, 40 use a local
window. The [GB10 kernels](gb10.md) share key and value reads across
neighbouring queries. Tensor prefill uses different rounding for long
prompts. That can change expert selection and model output. In a
[small test without the draft](context.md#nauwkeurigheid-met-dezelfde-lange-invoer),
both modes passed all 36 checks on lookup, sums, simulated calls and
leaving a tool unused. This test cannot establish quality equivalence.

## How it compares with Fermion’s own server

We ran [the same three coding prompts](fermion.md) on the same Spark
with four slots, medium reasoning, speculative decoding and a limit
of 4,096 generated tokens. Each prompt had about 29,000 input tokens.
The servers ran one after the other. These are medians.

| One request at a time | This recipe, r89 | Fermion 0.3.42 |
|---|---:|---:|
| First streamed fragment, including thinking | 10.77 s | 9.79 s |
| First nonblank text in the answer | 21.92 s | 33.80 s |
| Generated tokens/s after the first fragment | 86.1 | 58.9 |
| Total time | 52.17 s | 74.08 s |
| Finished before the output limit | 3/3 | 2/3 |

Fermion reported 8,192 cached tokens even on the first long prompt
after a restart. We can compare the time each client waited. The
counts do not establish which server was faster at cold prefill.
The two runtimes also use different weight files, drafts, cache
formats and thinking policies. We did not grade the generated code.

With four long requests at once and **only 512 output tokens each**,
Fermion returned visible text in 12 of 12 new requests. This build
was still thinking in all 12. Every response hit the limit. The
four streams took 66.40 s here and 68.67 s with Fermion. Repeating
each group immediately took 21.26 s here and 74.53 s with Fermion.
Our server reused all but the last input token in each request.
Those are timings for a fixed number of tokens, including thinking.

Both servers passed all 36 checks on lookup, arithmetic and simulated
calendar use. On 16 short Dutch prompts, Fermion and our optional
`cycle` mode each passed 13 checks and finished all 16 replies.
The [full comparison](fermion.md) includes cache counts, version
pins, the test commands and the limits of each measurement.

## Keep tools simulated

We ran the separate [Dutch mailbox simulation](nederlands.md#nederlands-in-een-gedeelde-mailbox)
on r86. The model passed all checks on 145 of 345 attempts across 115 scenarios.
It sent nine simulated messages without permission. Three messages
triggered confidentiality checks.

## Test recovery on plain text

On Dutch IFEval, 95 of 524 prompts used all 32,768 output tokens without
returning visible text. The [recovery experiment](herstel.md) limits
internal generation to 4,096 tokens. The `cycle` option can also
detect exact repetition earlier. The model generates the answer itself.
Recovery is opt-in and limited to plain text with medium reasoning.
Leave it off for tools and structured output.

In a [separate run on the same 524 prompts](herstel.md#de-volledige-proef-op-524-vragen),
`cycle` produced visible text for all 95 previously blank replies.
The other 429 visible answers were unchanged. With the same grading
seeds, 387 replies passed all strict checks and finished before the
limit, up from 348. The run used 52.4% fewer output tokens. There
were still 37 exact loops in the visible replies. The first cycle
check needs 1,024 thinking tokens, so this setting cannot help with
a 512-token output budget.

We also tested [one retry on an exact visible loop](herstel.md#eén-nieuwe-poging-bij-een-alarm).
We let all first attempts finish and retried every flagged prompt,
even the one that would have finished correctly. With 38 retries,
**409/524 passed all strict checks and finished before the limit**.
Four replies still hit the cap. No final response ended in a detected
loop. Counting both attempts, we used 1,911,276 output tokens, 50.4%
fewer than the original 3,853,393. We chose the thresholds on these
same questions. This is an exploratory result.

We then ran [394 FlemBench word pairs](herstel.md#resultaat-op-de-394-woordparen)
that played no part in choosing the thresholds. With `cycle` alone
and no retries, correct choices rose from **388 to 480 out of 788**.
All 212 previously blank replies contained a choice, 92 of them right.
The other 576 replies were unchanged. Output token use fell by 88.0%.

The [optional client](../tools/guarded_text.py) can close the stream
as soon as a visible loop appears and retry once. It buffers the
answer and never retries a tool call. This is separate from the
server’s thinking limit. In a live test on ten previously looping
prompts, all ten second attempts finished and seven passed.

Try one request first. The check prints only the result of the arithmetic
test and the counters. A trigger of `none` means the model finished thinking
on its own. The 4,096-token thinking limit is part of the total output budget.

```sh
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","temperature":0,"max_tokens":4608,
       "reasoning_effort":"medium","n2_recovery":"cycle",
       "messages":[{"role":"user","content":"What is 17 + 25? Digits only."}]}' |
  python3 -B -c 'import json,sys
r = json.load(sys.stdin)
c = r["choices"][0]
ok = c["finish_reason"] == "stop" and (c["message"].get("content") or "").strip() == "42"
print("correct", ok, r["usage"]["n2_recovery"])
sys.exit(0 if ok else 1)'
```

The next test uses 16 original Dutch prompts and the Python standard
library. No private benchmark data is required. Each mode can use up to
32,768 tokens per prompt, so allow time for the unbounded thinking control.

```sh
python3 -BS tools/recovery_trials.py --set new --modes server budget cycle --port "$PORT"
```

`server` omits the `n2_recovery` field. On this build that leaves
recovery off. To test another local Neutrino-2 server with its own
thinking policy, run the same command with `--modes server` alone.

Look at `total.passed_finished`, `total.empty`, `total.limited` and
`total.tokens` together. A visible reply can still fail the test.
The full evaluation tables use separate benchmark archives.

## Stop the server

```sh
docker compose --env-file tensor-draft.env stop neutrino
unset PORT
```
