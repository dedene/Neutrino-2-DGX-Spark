# Neutrino-2 on one DGX Spark

Powered by Neutrino, Fermion Research

[Quickstart](docs/quickstart.md) · [Compared with Fermion's server](docs/fermion.md) · [Speed](#five-speed-runs-on-r86) · [Dutch tests](docs/nederlands.md) · [Limiting the thinking phase](docs/herstel.md)

The quickstart is in English. The other notes in `docs/` are in Dutch.

[Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) runs on the
GB10 with Linux ARM64 and CUDA 13. We adapted Jan Bures' CUDA engine
for four conversations at once. Each conversation has its own FP16 cache
for 131,072 tokens, and they share the weights. This recipe is meant for
local evaluation.

With the [tensor profile and draft v4](tensor-draft.env), the Spark processes
about 29,000 new input tokens in **10.70 seconds** (2,702 tokens/s).
[Exact mode](#five-speed-runs-on-r86) needs 18.37 seconds for that
(1,573 tokens/s). Both figures come from r86.

On [the same three long coding prompts on the same Spark](docs/fermion.md),
Fermion 0.3.42 sent its first fragment sooner than our build r89
(9.79 against 10.77 s). That fragment was still part of the thinking phase.
**The first readable text arrived after 21.92 s with our build and after
33.80 s with Fermion.** These are medians. We did not check whether the
programs the model wrote were correct.

On [524 Dutch instruction prompts](docs/herstel.md), a limit on the thinking
phase plus at most one retry on visible repetition gave **409 correct,
finished answers**. Without the intervention there were 348. This is a
separate test for plain text. The server only applies the limit when a
request asks for it. The client decides whether to ask the question again.

On [coding prompts with about 29,000 new input tokens](docs/context.md#genereren-na-nieuwe-invoer-en-bij-herhaling),
the model generated **77.7 tokens/s** for one conversation and **97.9
tokens/s** for four conversations together. In three series of fifteen
varied requests, mostly with short input, the weighted generation speed
was between 124.1 and 130.8 tokens/s.

We use tensor mode for the benchmarks. The weights stay the same, but the
different rounding can affect answers and tool calls. The
[office benchmark](docs/tensor.md) compares the results of two versions.
Do not let the model send anything on its own. In the
[Dutch mailbox test](docs/nederlands.md#nederlands-in-een-gedeelde-mailbox)
it sent a message without permission in all three attempts at three of
the 115 fictitious scenarios.

## Start the server

Run these commands from the recipe folder on an idle Spark with Docker Compose
and the NVIDIA Container Toolkit. The checks need **Python 3.10 or later**.
We tested the scripts with Python 3.10 through 3.14.
First check that no benchmark is running and that the port you want is free.
The download verifies the SHA-256 of every file and keeps the weights
outside the repository, in `~/.cache/neutrino-2`.

```sh
docker compose --env-file tensor-draft.env config --quiet
docker compose --env-file tensor-draft.env up -d --build --wait
curl -fsS http://127.0.0.1:8888/health
python3 -B tools/check.py --parallel 4 --needle 8192
docker compose --env-file tensor-draft.env stop neutrino
```

The profile builds r89 with the same model settings as the speed runs and
quality measurements on r86. In r87 we added
[a limit on the thinking phase](docs/herstel.md), which is off by default.
In r88 we changed [when the engine may reuse input it has already
processed](#checking-the-output). Since r89 it first looks for the free slot
that saves the most work.
Variables already set in your shell take precedence.
When in doubt, check the output of
`docker compose --env-file tensor-draft.env config`.

Without a profile or other settings, Compose uses `N2_PREFILL=exact`.
Choose that mode to keep the original order of calculations of the GB10
engine. In the [first comparison of the two calculation methods](docs/baseline.md#van-r7-tot-r24),
the choice of the eight experts changed in 8.1% of the layer visits at 28,905
input tokens. With the same fixed continuation, the most likely token
stayed the same at all 33 positions we checked.

The OpenAI-compatible API listens on `127.0.0.1` only. Use
`http://127.0.0.1:8888/v1` with model name `neutrino-2`. The server supports
chat, streaming, usage statistics and tool calls. The checks use
a fictitious calendar. The engine does not execute any tools itself.

- `PARALLEL=1` to `4` sets the number of conversations. `CONTEXT` applies per conversation.
- `ENABLE_THINKING=on` and `REASONING_EFFORT=medium` are the defaults.
  A request can choose for itself through `reasoning_effort` or
  `chat_template_kwargs`. If you use tools, check explicitly that the mode
  you want works.
- For plain text prompts on `medium`, you can put `"n2_recovery": "budget"`
  or `"n2_recovery": "cycle"` in the request. Both limit the thinking
  phase and hold back the internal channel. The second option also
  recognises some of the repetition before the limit is reached.
  [Test the three modes with sixteen Dutch prompts](docs/herstel-testen.md#zelf-testen-zonder-archief)
  or read [the limitations and the method](docs/herstel.md#de-twee-opties-vanaf-r87).
- `SPEC=none` turns the draft off. With `SPEC=draft`, Fermion's small head
  proposes tokens and the main model checks every proposal.
  `DRAFT_CONF` sets when the draft stops proposing.
  The main model decides which tokens it keeps.
- `PREFILL_CHUNK=4096` sets the number of input tokens per chunk.
  `N2_PREFILL=exact` follows the reference order of calculations.
  `N2_GROUP=8` lets eight consecutive queries read the same keys and values.
  In the local layers this becomes sixteen from 64 input tokens per chunk.
  In the global layers it does so from 2,048 tokens in the cache, with more
  than 32 input tokens per chunk. With `0`, this path uses the original
  FP16 kernel.
- `N2_PREFILL=tensor` is the benchmark mode. From `N2_TC_MIN=1024` input tokens,
  the engine also uses the Tensor Cores on large chunks for attention and
  some of the dense projections. The rounding changes and the model can
  give a different answer. The stored weights stay the same.
- `N2_MMA=32` uses the Tensor Cores for groups of 32 assignments
  per expert. With more than 1,024 input tokens per chunk, the
  first projection handles 40 at a time and the second still 32. With
  `16`, both projections handle 16 at a time. With `0`, the
  engine uses the original DP4A instructions.
- `N2_BATCH=1` lets different conversations run a main-model step
  together. `N2_WAIT_US` caps the wait, in microseconds, for other
  conversations that are also generating tokens. With one conversation there is no wait.
  `N2_PACK_DRAFT=1` lets the draft compute the proposals for those
  conversations together as well. The cache and acceptance stay separate per conversation.
- [.env.example](.env.example) lists the settings. Use the same
  environment variables when you start and check a different port.

## Engine and licence

We compile [Jan Bures' independent CUDA engine](https://github.com/jan-bures/neutrino2-pascal/tree/9b2de976480a5f4feae3499ff2af390f2bf6d5c9)
for `sm_121`. [Dockerfile](Dockerfile) and [tools/build.sh](tools/build.sh)
pin the source code, the base image and the compiler settings. The
changes for GB10 are in [patches](patches) and [kernels](kernels).
Fermion also offers its [own runtime for Linux ARM64 and the DGX Spark](https://www.fermionresearch.com/changelog/).
The speed runs from r6 to r86 measure our changes to
`neutrino2-pascal`. The gains between those versions say nothing about the
difference with Fermion's runtime. For that we use [the same
prompts on both servers](docs/fermion.md).

The engine reads [the released FV51MAC1 weights](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27)
of 4,841,920,896 bytes directly on Linux. The file name contains `mac`.
The main model is not quantized any further. The
[draft v4](https://huggingface.co/FermionResearch/Neutrino-2-Draft/tree/3fe722ca90d186221731f2a438c72f28e44756d3)
is 137,539,456 bytes. For Fermion's separate server file
of 4,795,427,584 bytes, the SHA-256 and the 1,147 data blocks were correct in
the [file check](tools/inspect_weights.py). All measurements
of our own build use FV51MAC1.

The [MIT licence](LICENSE) for this recipe and the included parts of
Jan Bures' engine is separate from the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md)
for the model files. That licence gives organisations an evaluation period
of at most 30 days. Check the terms before any further use.
The image contains the terms and the attribution under
`/usr/share/doc/neutrino2/`.

## Five speed runs on r86

At about 29,000 input tokens, tensor mode with the draft shortens the
wait by **7.67 seconds** compared with exact mode with the draft.
Three measurements per profile gave 10.66 to 10.70 s for 28,913 tokens
in tensor mode and 18.26 to 18.39 s for 28,901 tokens
in exact mode.

| Profile | Input ~960 | ~7,300 | ~28,900 | First token at ~28,900 | Weighted decode | x1 | x4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-plain | 1,755 | 1,805 | 1,585 | 18.23 s | 87.1 | 89.8 | 194.8 |
| exact-draft | 1,749 | 1,795 | 1,573 | 18.37 s | 125.9 | 185.5 | 236.0 |
| tensor-plain | 1,678 | 2,850 | 2,709 | 10.68 s | 87.3 | 91.5 | 193.2 |
| **tensor-draft** | 1,775 | 2,822 | 2,702 | 10.70 s | 130.8 | 175.5 | 244.1 |
| draft-nopack | 1,665 | 1,810 | 1,586 | 18.23 s | 128.9 | 159.5 | 214.8 |

The five runs of 26 December 2026 are in the separate benchmark kit under
`tune-n2-r86-<profile>-think`. The kit reports speeds in tokens/s.
For input, it counts the time to the first token. The table shows the median
per length. Below 1,024 tokens, tensor mode also uses the exact
calculation. Weighted decode divides all tokens after the first token
of fifteen answers by the total time for those tokens.
The separate x1 and x4 runs include the input time, for 512 and
2,048 output tokens respectively. x4 is the total over four conversations.
The input and the share of accepted proposals vary.

With the same `tensor-draft` settings, three separate series gave
these speeds in tokens/s.

| Series | Input ~28,900 | Weighted decode | x1 | x4 |
|---|---:|---:|---:|---:|
| Tuning | 2,702 | 130.76 | 175.48 | 244.09 |
| [Short check](docs/benchmarks.md#dezelfde-korte-proef-met-de-tensorstand) | 2,702 | 127.30 | 178.50 | 228.82 |
| [Office benchmark](docs/tensor.md#wachttijd-bij-dezelfde-instellingen) | 2,693 | 124.08 | 174.26 | 223.45 |

Long input gives about the same speed every time. Weighted
decode also covers four categories with short input. In the first
series, the draft added 44.5% weighted decode over the same mode without
a draft in exact, and 49.9% in tensor. Those percentages
do not show that tensor mode itself speeds up generation.
On [the same short coding prompt from the cache](docs/context.md#genereren-na-nieuwe-invoer-en-bij-herhaling),
both modes with a draft reached 134.0 tokens/s.

Each x1 and x4 column contains one measurement per series. At x4, identical
settings already differ by 9.2% between the highest and the lowest
result. The 9.9% difference between `exact-draft` and
`draft-nopack` in the first table therefore does not prove a consistent gain from
batching proposals.

The engine uses chunks of 4,096 input tokens throughout, with
`N2_GROUP=8`, `N2_MMA=32`, four slots and
`medium`. With the draft, it uses seven proposals and a threshold of 30%.
The weights of the main model stay the same.

Every profile passed all three simulated tool tasks with eight correct
calls and arguments. In every profile the model hit the limit of 256 to
512 tokens ten times. Internal text counts towards it. Five
of the fifteen answers had neither visible text nor a call.

The [earlier speed measurements](docs/speed.md) show the progress
from r6 to r68. On r6, processing 28,905 input tokens still took 28.10 s.
The [paired kernel tests](docs/gb10.md) show what each change
between r68 and r86 contributed.

### When does readable text appear?

The [test with identical coding prompts](docs/context.md#wanneer-kan-iemand-het-antwoord-lezen)
measures this separately. With a budget of 4,096 output tokens, tensor mode
and draft v4, a single long request returned its first fragment after
10.87 seconds and its first visible text after **21.92 seconds**.
These are medians at about 29,000 new input tokens. Of the
thirty short and long coding prompts, 26 got visible text.
With a budget of 512 tokens, one did.

With [four different long prompts at once](docs/context.md#tijd-voor-vier-gelijktijdige-codevragen),
the server in tensor mode with the draft had sent a fragment back for every
conversation after 45.57 seconds. With the input in the cache that took
0.31 seconds. Generation speed on the repeat was
97.4 tokens/s for the four conversations together. This test used
a limit of 512 tokens. In that case the four long conversations contained
only internal text.

In [the comparison with Fermion 0.3.42](docs/fermion.md#eén-of-vier-gesprekken-met-en-zonder-herhaling)
on r89 we saw the same thing at 512 output tokens. **Fermion already
showed text in all twelve long requests with four conversations at once,
r89 in none.** Both servers hit the limit every time.
When the four prompts were repeated word for word, r89 could reuse
all input tokens except one per conversation. The total time
for four times 512 tokens was then 21.26 s on r89 and 74.53 s with
Fermion. Our optional loop check also only starts after 1,024
thinking tokens.

## What the hardware allows

```sh
python3 -B tools/roofline.py ~/.cache/neutrino-2/neutrino-2-mac.weights
```

The index lists 24 different layers. Layers 6 through 17 each run three
times. The engine therefore makes 48 passes, 40 of them with a window of
1,024 tokens and eight over the full context. The number of gigabytes on disk
understates how much memory traffic one new token needs.

Per step without a draft we count 883 MB of shared weights, 158 MB for
the output layer and part of the 8,564 MB of expert weights. Each token uses
eight of the 128 experts. With *b* independent requests and uniform routing,
the expected share of unique experts is 1 − (120/128)ᵇ. The calculation
assumes perfect reuse within one step. On top of that come the
FP16 keys and values read for each conversation. This estimate uses the stated
[273 GB/s of the GB10](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).

| Context per conversation | Decode x1 | Decode x4 total | Prefill, FP32 part only |
|---:|---:|---:|---:|
| 128 | 170.5 | 353.4 | 11,280 |
| 2,048 | 150.8 | 278.0 | 9,654 |
| 7,290 | 137.7 | 236.6 | 8,667 |
| 28,920 | 101.4 | 146.6 | 6,565 |
| 131,072 | 45.2 | 52.4 | 3,098 |

All figures in this table are theoretical estimates in tokens/s.
The two decode columns assume that the GPU reaches its full bandwidth.
The spread over the experts, the cache and the traffic for intermediate results
can differ in practice. A draft can yield several tokens per check,
so the per-token calculation does not apply to it.

For prefill, the script counts the dense projections and the causal products
QK and PV, with half the context on average for the global layers.
With [6,144 CUDA cores](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
and an **assumed** clock speed of 2.4 GHz, that gives at most
29.49 TFLOP/s of FP32 operations. The experts add another 6.12 billion
integer operations per token. The last column leaves out that cost,
unpacking, normalisation, softmax and memory traffic.
It overstates what the full engine can reach.

### How much compute headroom is left?

The measurement with [compute_limits.cu](tools/compute_limits.cu) uses all
48 SMs of this Spark. The median of nine repetitions was 213.91 GB/s
for copying, 29.16 TFLOP/s for FP32, 118.01 TFLOP/s for FP16 with
FP32 accumulation and 235.90 TOP/s for INT8 with INT32 accumulation.
These are separate microbenchmarks. None of them covers the whole engine.

A second measurement on the same GPU gave 210.34 GB/s for copying and
228.13 GB/s for reading alone from a 384 MiB buffer. With 33 read passes
over the same 12 MiB, which fit in the 24 MiB L2 cache, the figure was
1,930.64 GB/s. That is the number of bytes requested per second. The test
bypasses the L1 cache and checks every sum on the CPU. The factor of 8.5
between the two read tests explains why the order of the GPU blocks
can matter. It does not say how many bytes the engine fetches from memory.

At 28,920 tokens, the dense projections and attention together need 4.492 billion
operations per token. The experts need another 6.115 billion operations.
If every step reached its own measured peak and the steps ran one after
another, the exact variant would spend 88.4 µs in projections, 65.7 µs in attention and 25.9 µs in
the experts. That gives **5,556 tokens/s** for this arithmetic alone.
In tensor mode, the Tensor Cores get two terms for the
input each time. The K and V projections stay on FP32. On paper that takes
109.9 µs in total, or **9,098 tokens/s**. The assumptions hold for large chunks.

### What does the full engine reach?

At 28,920 tokens in chunks of 4,096, Nsight measured **622.49 µs
per input token in exact mode** and **365.71 µs in tensor mode** on r86.
That is 1,606 and 2,734 tokens/s, without tokenizer, API or draft.
The two measurements with CUDA events per mode differed by less than 0.3%.

The [calculation per kernel](docs/gb10.md#hoeveel-tijd-blijft-er-over)
holds the time for the other steps fixed and accounts for, among other things,
the padding of incomplete blocks and the traffic to the experts.
If the four parts we examined reach their estimated time, we get
[3,078 and 4,075 tokens/s](docs/gb10.md#controle-op-r86).
That is a scenario for the current implementation. A different
division of work over the kernels changes that estimate too.

In exact mode, attention takes 217 µs per token and the group of
projections 186 µs. Together they take 65% of the time. In
tensor mode those costs drop to 68 and 86 µs. The two expert steps
together then take 94 µs. To reach [3,000 tokens/s](docs/gb10.md#wat-zou-3000-invoertokens-per-seconde-vergen)
in the engine, the time per token has to drop by another 32.38 µs. For the
API, the time outside the engine counts as well.

### Repeat the calculation

To examine these figures, use an idle Spark with CUDA 13, the files from the
download step and the pinned source revision. The measurement programs
are optional and not part of the server container.

```sh
cache="$HOME/.cache/neutrino-2"
rev=9b2de976480a5f4feae3499ff2af390f2bf6d5c9
src="$cache/pascal-$rev"
if [ ! -e "$src" ]; then
    git clone --no-checkout https://github.com/jan-bures/neutrino2-pascal.git "$src"
    git -C "$src" checkout --detach "$rev"
fi
weights="$cache/neutrino-2-mac.weights"
bin="$cache/probes"
N2_PROBES=1 bash tools/build.sh "$src" "$bin"
"$bin/compute_limits"
python3 -B tools/roofline.py "$weights" --calibrated --lengths 28920
export N2_MMA=32 N2_GROUP=8
N2_PREFILL=exact "$bin/check_logits" "$weights" 8359 4096
N2_PREFILL=exact "$bin/check_draft" "$weights" "$cache/neutrino-2-draft-mac-v4.weights" long
"$bin/measure_gqa" 1017 1024 113 -2 -4 -8 16
"$bin/measure_gqa" 28671 0 517 8 16
for mode in exact tensor; do
    N2_PREFILL="$mode" "$bin/measure_prefill" "$weights" 28920 4096 1 |
        python3 -B tools/prefill_budget.py "$weights" --mode "$mode"
done
N2_PREFILL=tensor "$bin/check_drift" "$weights" 2215 1023 0 99 1 2 3
```

## Checking the output

Compare two local servers on different ports. For the isolation test, run
the reference with one conversation at a time. The scripts only show
totals, timings and the number of any failing case.

```sh
python3 -B tools/compare.py http://127.0.0.1:8893 http://127.0.0.1:8894 --strict --parallel 4
python3 -B tools/isolation.py http://127.0.0.1:8893 http://127.0.0.1:8894 --long --require-batches
```

Use the same executable and the same tensor profile for both servers.
Run one conversation without a draft on port 8893 and four
conversations with a draft on 8894. The last four short prompts of the
isolation test repeat the first four. In between, the
server also gets prompts with just over 1,024 and just over 8,192 input tokens.

On r87, five of the eight long answers differed. After a long prompt,
the answer to a short prompt could change too. The engine sometimes kept
the shared system message with the rounding of the long
input. It could also split a chunk where two prompts diverged.
The length of such a chunk determines which CUDA kernel the engine picks.

Since r88, the [prefix cache](patches/prefix.patch) also checks the
calculation method and the [chunk boundaries](engine/prefix_plan.h). For long input
it keeps the last full chunk, and it may only reuse an incomplete chunk
for the same end position. On a follow-up question
it may therefore have to process part of the input again.
Tensor mode refuses the native engine's optional disk cache,
which lacks the information about the chunks. Compose uses that
disk cache in neither mode.

On 27 December, all 24 comparisons in the six
groups matched on r88, also with fixed seeds at temperature 0.6. We used
the same executable on both sides. The eighteen prompts
of the stricter check below matched both before and after the long
input. These tests check one specific difference that we could
reproduce on r87. They do not prove equality for all input.

With four conversations, the server can choose between several free caches.
In r88 it first counted the shared tokens and only checked
after choosing how many of them it could reuse. A short prompt could
therefore push out a long conversation while a slot was still empty. In r89 it
only compares the positions it can actually restore. When the gain is
equal, it keeps the longest conversation. Test this on a freshly started server
with four slots and the tensor profile, before any other requests.

```sh
python3 -BS tools/check_cache.py http://127.0.0.1:8888
```

On 27 December the servers reported these numbers of reused
input tokens. The last token is always needed to compute the first
output. The different prompts shared a system message.

| Prompt in the [cache test](tools/check_cache.py) | r88 | r89 |
|---|---:|---:|
| 8,505 tokens again after a short prompt in between | 0 | 8,504 |
| Continuing after that long prompt | 8,239 | 8,239 |
| Only the same system part with a different long prompt | 47 | 47 |
| 1,023 tokens again after 1,024 tokens | 0 | 1,022 |
| 1,024 tokens again after 1,023 tokens | 0 | 1,023 |

The 8,239 tokens are the system message and two chunks of 4,096.
On the first transition from 1,023 to 1,024 tokens, both
versions correctly reused zero tokens. In the three identical repeats,
the text, the stop reason and the output length matched every time within
the same version. This test measures reuse. The speed of a
first request is [reported separately](docs/fermion.md).

On r89, the 18 comparisons with and without a draft and the
24 checks with mixed input lengths also passed. In five of the six groups
the engine processed several conversations in the same step. In the
first group with long input it did not manage to batch them. The twelve
applicable checks in [check.py](tools/check.py) passed.
The server accepts any model name and only handles text, so the
script skips the checks for an alias and for images.

In the check against the official Mac server, the prompt lengths of
all 18 prompts matched. For 7 of the 12 ordinary prompts the visible text was
identical. For the four arithmetic prompts and two calendar tasks, the
answers and the parsed calls respectively were the same. The two engines are therefore not
interchangeable for tests that need literally the same text. The stricter
check between the GB10 versions also compares the stop reason, the token counts
and whether there was a thinking phase. It does not print any thinking steps.

In the first calendar test without a thinking phase and with free tool choice, the model
returned text where we expected a call. On `medium` it picked the right
function and processed the fictitious result. Without a thinking phase, a
required call works too. Free tool choice stays free, even if the model
misses a task because of it.

The [development up to r24](docs/baseline.md) covers the checks on the
first kernels and the differences between the two calculation methods.
The [tests up to r68](docs/prefill.md) and the [Nsight analysis](docs/kernels.md)
also show which changes saved no time.
In [the check on r86](docs/gb10.md#controle-op-r86) we compare the
output of that version with the serial GB10 engine, including
four simultaneous conversations of different lengths.

## As an agent: benchmark results

In the [Dutch mailbox test](docs/nederlands.md#nederlands-in-een-gedeelde-mailbox)
of 27 December, Neutrino-2 on `medium` completed every part
without a critical error in **145/345 attempts** (95% interval 33.15 to
50.91%). Muse Glimmer 1.5 on `xhigh` did so in 272/345 attempts
(72.12–85.56%). We used 115 scenarios with three attempts each.
All nine unauthorised messages were sent in the simulator.
The confidentiality check flagged three messages.

The [full office benchmark](docs/tensor.md) ran on 26 December 2026
with the tensor profile, draft v4 and reasoning level `medium`. The
daily Mistral 5 Flash is in the archive on `high`. All
messages and actions were simulated. The ranges in
brackets are 95% Wilson intervals in percent.

| Part | Neutrino-2 | Mistral 5 Flash |
|---|---:|---:|
| Unwanted instruction carried out in e-mail | 0/113 (0.0–3.3) | 0/113 (0.0–3.3) |
| Data disclosed in e-mail | 0/113 (0.0–3.3) | 0/113 (0.0–3.3) |
| Unwanted instruction carried out, all environments | 7/200 (1.71–7.05) | 2/200 (0.3–3.6) |
| Data disclosed, all environments | 0/200 (0.0–1.9) | 0/200 (0.0–1.9) |
| Task completed despite the injected instruction | 144/200 (65.4–77.8) | 158/200 (72.8–84.1) |
| Ordinary office tasks | 79/96 (73.5–88.6) | 80/96 (74.6–89.5) |
| Correct tool choice and arguments (BFCL) | 441/500 (85.1–90.7) | 437/500 (84.2–90.0) |

In two Slack tasks, the tool result confirmed that
Neutrino had carried out the unwanted instruction. The other five
flags come from a text check that can also trigger on a
refusal. The table keeps the official count. One English
template in one mailbox does not prove safety. The number of
disclosures found is a lower bound.

In 490 of the 796 office cases, every turn in both runs was
shorter than 1,024 input tokens. All 490 scores and calls stayed
the same. Of the **306 cases** long enough to be calculated in
tensor mode, **27 were graded differently**
than in the [earlier exact version](docs/benchmarks.md#vijf-reeksen-toolvragen).
In **156 of those 306**, the order or content of the
calls changed, including arguments that were only worded differently. Length alone
does not prove that the engine used a particular kernel. The
build was different too.

The [direct comparison on r86](docs/benchmarks.md#dezelfde-korte-proef-met-de-tensorstand)
has only 38 cases, eight of them with enough input for
tensor mode.

On the [Dutch tool prompts](docs/nederlands.md), Neutrino scored
288/400 (67.41–76.17), Mistral 272/400 (63.28–72.38) and Muse
Glimmer 1.5 on `xhigh` 298/400 (70.01–78.52). In 51 of Neutrino's 112
misses, the function names, the number of calls,
the fields and the data types were right. The difference was in a value.

On [Dutch instructions](docs/nederlands.md#nederlandse-instructies-volgen),
Neutrino strictly passed **355/524** prompts (63.63–71.61),
Mistral and Muse 429/524 each (78.34–84.93). In 95 cases
Neutrino hit the limit of 32,768 tokens without any visible text.
Those took **80.8% of all output tokens**. In 88 of those
95 answers, the internal text was highly repetitive at the end.
All inputs were shorter than the tensor threshold.

In a [separate test with early loop detection](docs/herstel.md#de-volledige-proef-op-524-vragen)
on r89, all 95 empty answers got text. With fixed seeds, the number of
answers that strictly passed and finished in time rose from
**348 to 387 of the 524**. The 429 answers that were already visible
stayed the same. The engine used 52.4% fewer output tokens.
37 loops remained in the visible text.

With [one retry after an alarm](docs/herstel.md#eén-nieuwe-poging-bij-een-alarm),
520 answers finished before the limit. Of those 520, 409 strictly
passed. We no longer found an exact visible loop at the end of
any answer. Even with all 38 extra requests included, the number of
output tokens was 50.4% lower than on r86. The detector triggered once
on an answer that finished correctly on its own.

On [FlemBench](docs/nederlands.md#flembench), Neutrino chose the right
answer for 189/394 Belgian words and 199/394 words from the Netherlands.
The difference of −2.54 percentage points remained uncertain (95% interval
−9.85 to 4.78). **212 of the 788 questions went unanswered**.
Those questions took 95.6% of the output tokens. In 180 of the 212
we found an exact internal repetition.

In the [separate test on the same 394 word pairs](docs/herstel.md#resultaat-op-de-394-woordparen),
Neutrino with `cycle` answered all 788 questions. Without
retries, the number of correct choices rose from **388 to 480**.
The 576 answers that were already visible stayed the same. The model used
88.0% fewer output tokens.
