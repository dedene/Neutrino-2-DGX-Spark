"""Offline regression tests. No network, server, GPU or model files required."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from attention_budget import model, tiles
from check import clean, thinking, visible
from compare import power_list, validate_url
from isolation import answer, Case, cases as isolation_cases
from prefill_budget import arithmetic, down_bytes, estimate, expert_streams, read_profile
from roofline import budget, decode, inventory, prefill, read_header, structure, traffic, visits, work

CFG = dict(num_hidden_layers=24, loop_config=dict(core_start=6, core_end=18, num_passes=3),
           local_layer_ids=[i for i in range(24) if i % 6 != 5], sliding_window_size=1024,
           num_attention_heads=24, num_key_value_heads=8, head_dim=128, hidden_size=2304,
           num_experts_per_tok=8, n_routed_experts=128, d_rel=16, intermediate_size=1152)


class Geometry(unittest.TestCase):
    def test_attention_tiles(self):
        # The tensor kernel runs both partitions on full 64-key tiles.
        self.assertEqual(list(tiles(0, 65, False, True)), [
            (32, 64, 64, 1), (32, 64, 64, 1), (32, 128, 128, 1)])
        self.assertEqual(list(tiles(4096, 16, True, True)), [(16, 1088, 1088, 1)])
        # Exact local split starts differ by up to seven keys.
        self.assertEqual(list(tiles(4096, 16, True, False)), [(8, 80, 72, 4)]*32)
        # One 16-query group at position 4,096 has split width 257.
        # Its last partition has the same width when the group is full.
        first = list(tiles(4096, 48, False, False))[:16]
        self.assertEqual(first, [(16, 320, 320, 1)]*16)
        with self.assertRaises(ValueError):
            model(CFG, 4097, 4096, True)

    def test_window16_tiles(self):
        # The production path processes 16 queries per group above the gate.
        self.assertEqual(list(tiles(4096, 64, True, False)), [(16, 64, 64, 1)]*64)
        self.assertEqual(list(tiles(4096, 65, True, False))[-16:], [(16, 64, 4, 1)]*16)
        self.assertEqual(len(list(tiles(0, 64, True, False))), 4)
        self.assertEqual(list(tiles(4096, 64, True, False, False)), [(8, 80, 72, 4)]*128)
        before = model(CFG, 28920, 4096, False, window16=False)
        after = model(CFG, 28920, 4096, False)
        self.assertEqual(before["useful_us"], after["useful_us"])
        self.assertAlmostEqual(before["padded_us"], 70.45, places=2)
        self.assertLess(after["logical_kv_bytes"], before["logical_kv_bytes"])
        self.assertLess(after["issued"], before["issued"])

    def test_tiled_budget(self):
        self.assertEqual(model(CFG, 960, 4096, False), model(CFG, 960, 4096, True))
        for n in (257, 1024, 4096, 8192, 28920):
            for tc in (False, True):
                parts = [{"end": min(n, j+4096), "n": min(n-j, 4096)} for j in range(0, n, 4096)]
                cost = model(CFG, n, 4096, tc)
                self.assertAlmostEqual(cost["useful_us"], arithmetic(CFG, parts, tc)["attention"])
                self.assertGreaterEqual(cost["padded_us"], cost["useful_us"])
                self.assertGreater(cost["logical_kv_bytes"], 0)
        self.assertAlmostEqual(model(CFG, 28920, 4096, True)["padded_us"], 33.06, places=2)

    def test_layers(self):
        self.assertEqual(visits(CFG), [1]*6 + [3]*12 + [1]*6)
        self.assertEqual(structure(CFG), (40, 8))

    def test_inventory(self):
        blocks = {"L3.dense": 100, "L7.dense": 30, "side.layers.6.x_message_gate.w": 4,
                  "L17.moe.weights": 16, "head.linear": 10, "embedding": 111}
        h = {"entries": [{"name": k, "nbytes": v} for k, v in blocks.items()],
             "config": {"text_config": CFG}}
        self.assertEqual(dict(inventory(h)), dict(shared=198, experts=48, head=10))

    def test_sliding_cache(self):
        self.assertEqual(decode(CFG, dict(head=0, shared=1, experts=0), 1024, 1, 273)[1], 48*4096*1024)
        w, k, speed = decode(CFG, dict(head=1, shared=1, experts=16), 1025, 1, 273)
        self.assertEqual(k, 48*4096*1024 + 8*4096)
        self.assertEqual(w, 3)
        self.assertAlmostEqual(speed, 273e9/(k+3))

    def test_independent_routing(self):
        w, kv, aggregate = decode(CFG, dict(head=4, shared=100, experts=16**4), 11, 4, 273)
        self.assertEqual(w, 104+16**4-15**4)
        self.assertEqual(kv, 4*48*11*8*128*4)
        self.assertAlmostEqual(aggregate, 4*273e9/(w+kv))

    def test_causal_prefill(self):
        for length in (1, 128, 1024, 1029):
            flops, integer, upper = prefill(CFG, length, 2400)
            attended = sum(40*min(1024, t)+8*t for t in range(1, length+1))
            dense = 48*2304*(3*3072 + 2048 + 24*16)
            self.assertAlmostEqual(flops, 2*dense + 4*3072*attended/length)
            self.assertEqual(integer, 48*8*6*2304*1152)
            self.assertAlmostEqual(upper*flops/1e12, 29.4912)

    def test_measured_budget(self):
        d, a, i = work(CFG, 28920)
        times, two = budget(CFG, 28920, fp32=30, int8=240, fp16=120)
        self.assertAlmostEqual(sum(times), (d+a)/30e6 + i/240e6)
        kv = 48*2*2304*2*1024
        self.assertAlmostEqual(two, kv/30e6 + (d-kv+a)/60e6 + i/240e6)
        self.assertGreater(work(CFG, 131072)[1], a)
        self.assertEqual(work(CFG, 1)[0], d)
        with self.assertRaises(ValueError):
            budget(CFG, 1, int8=0)

    def test_grouped_traffic(self):
        kv, partials, buffers = traffic(CFG, 1024, 8)
        # Exact prefill now shares both local and global KV over 16 queries.
        self.assertEqual(traffic(CFG, 1024), (kv / 2, partials, buffers))
        self.assertEqual(kv, 48*512.5*8*128*4/8)
        self.assertEqual(partials, 48*24*16*130*4*2)
        self.assertEqual(buffers, 48*8*3456*4*2)
        self.assertEqual(traffic(CFG, 1024, 8, fused=False)[2], 48*8*4608*4*2)
        self.assertEqual(traffic(CFG, 1024, 16, 2), (kv/2, 48*24*(2*128+32)*4*2, buffers))
        wide, tight, same = traffic(CFG, 1024, 16, 2, full_group=32, compact=True)
        self.assertEqual(wide, kv/2 - (8*512.5)*8*128*4/32)
        self.assertEqual(tight, 48*24*(2*128+4)*4*2)
        self.assertEqual(same, buffers)
        with self.assertRaises(ValueError):
            traffic(CFG, 1024, 8, 17)
        self.assertEqual(traffic(CFG, 1024, 4)[0], 2*kv)
        self.assertEqual(traffic(CFG, 1, 8)[0], 48*8*128*4)
        with self.assertRaises(ValueError):
            traffic(CFG, 1024, 0)

    def test_bad_index(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"synthetic"
            for off, name in [(101, "b"), (104, "a"), (900, "b")]:
                entries = [dict(name="a", offset=1000, nbytes=3),
                           dict(name=name, offset=900+off, nbytes=2)]
                data = json.dumps(dict(entries=entries)).encode()
                f.write_bytes(b"FV51MAC1"+len(data).to_bytes(8, "little")+data+b" "*1000)
                with self.assertRaises(ValueError):
                    read_header(f)


class Profile(unittest.TestCase):
    def setUp(self):
        def row(n, end, wall, attn):
            return (f"[prefill] n={n} end={end} wall_us={wall} measured_us={wall-5} "
                    f"attn_qkv=80 o_proj+rot=20 gqa_attn={attn} moe_gu=30 swiglu+r51=5 moe_dn+red=35")

        self.lines = [row(100, 100, 300, 50), row(100, 200, 400, 150), row(200, 200, 350, 100)]

    def test_components_and_single_stage_change(self):
        steps, summary = read_profile(["server banner", *self.lines])
        for mixed in (False, True):
            times = arithmetic(CFG, steps, mixed, tc_min=0)
            model = budget(CFG, 200)
            result = estimate(summary, times)
            self.assertAlmostEqual(result["arithmetic"], 1e6/(model[1] if mixed else sum(model[0])))
            self.assertEqual(result["rest_us"], 80)
            self.assertEqual(result["stages"]["attention"]["projected"], 1e6/330)
            self.assertGreater(result["arithmetic"], result["fixed_rest"])

    def test_expert_traffic_scenario(self):
        chunks = [dict(n=4096)]*7 + [dict(n=248)]
        model = expert_streams(CFG, chunks, 8_564_000_000, fused_conv=False)
        fused = expert_streams(CFG, chunks, 8_564_000_000)
        self.assertAlmostEqual(fused["buffers"]["sum_residual"], 48*2304*8*(1+3*8/28920))
        self.assertLess(fused["stream_us"], model["stream_us"])
        streams = model["buffers"]
        self.assertEqual(streams["gate_up"], 48*8*1152*8)
        self.assertEqual(streams["rotated"], 48*8*2*37*16*2)
        self.assertEqual(streams["down"], 48*8*2304*8)
        self.assertEqual(streams["sum_residual"], 48*2304*4*4)
        self.assertAlmostEqual(model["weights"]/1e6, 8*8564/28920, places=5)
        self.assertAlmostEqual(model["total_us"],
                               sum(streams.values())/213_910 + model["weights"]/228_130)

    def test_striped_expert_model(self):
        chunks = [dict(n=4096), dict(n=249)]
        old = expert_streams(CFG, chunks, 1000)
        cold = expert_streams(CFG, chunks, 1000, strip_bytes=300)
        warm = expert_streams(CFG, chunks, 1000, strip_bytes=300, reuse=True)
        for row in (cold, warm):
            self.assertAlmostEqual(row["weights"]-old["weights"], 900/4345)
            self.assertAlmostEqual(row["buffers"]["sum_residual"], 48*2304*8*(1+15/4345))
        self.assertAlmostEqual(cold["buffers"]["rotated"]/warm["buffers"]["rotated"], 1+4*4096/4345)
        self.assertAlmostEqual(warm["buffers"]["down"]/cold["buffers"]["down"], 1-.5*4096/4345)
        self.assertLess(warm["stream_us"], cold["stream_us"])
        short = [dict(n=767)]
        self.assertEqual(expert_streams(CFG, short, 1000, strip_bytes=300, reuse=True),
                         expert_streams(CFG, short, 1000))
        for size in (1, 2):
            # A final partial tile writes fewer than three new state rows.
            r = expert_streams(CFG, [dict(n=1024+size)], 1000, strip_bytes=300)
            self.assertAlmostEqual(r["buffers"]["sum_residual"], 48*2304*8*(1+(3+size)/(1024+size)))
        with self.assertRaises(ValueError):
            expert_streams(CFG, chunks, 1000, strip_bytes=1001)
        with self.assertRaises(ValueError):
            expert_streams(CFG, chunks, 1000, fused_conv=False, strip_bytes=300)

    def test_striped_expert_weights(self):
        entries = [dict(name="L0.moe.dn_pay", nbytes=50),
                   dict(name="L7.moe.gu_pay", nbytes=320),
                   dict(name="L7.moe.dn_al", nbytes=12),
                   dict(name="L7.moe.dn_pay", nbytes=220),
                   dict(name="L19.moe.meta", nbytes=100)]
        self.assertEqual(down_bytes(dict(config=dict(text_config=CFG), entries=entries)), 50+3*232)

    def test_expert_traffic_short_tail(self):
        pair = expert_streams(CFG, [dict(n=100), dict(n=1)], 101)
        self.assertAlmostEqual(pair["weights"], 1 - (120/128)**100 + 8/128)
        self.assertAlmostEqual(pair["buffers"]["gate_up"], 48*8*1152*8*102/101)
        for rate in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                expert_streams(CFG, [dict(n=3)], 101, bandwidth=rate)
        for shape in ([], [dict(n=0)]):
            with self.assertRaises(ValueError):
                expert_streams(CFG, shape, 101)

    def test_tensor_threshold_and_short_tail(self):
        parts = [dict(n=1024, end=1024), dict(n=5, end=1029)]
        full = arithmetic(CFG, parts, True, tc_min=1030)
        self.assertEqual(full, arithmetic(CFG, parts, False))
        mixed = arithmetic(CFG, parts, True)
        dense, attn, _ = work(CFG, 1024)
        savings = (1/29.16 - 2/118.01)/1e6
        self.assertAlmostEqual(full["attention"] - mixed["attention"], savings*attn*1024/1029)
        self.assertAlmostEqual(full["projections"] - mixed["projections"],
                               savings*(dense-4*48*2304*1024)*1024/1029)
        self.assertEqual(mixed["experts"], full["experts"])

    def test_partial_or_mixed_runs(self):
        for lines in ([], self.lines[:-1], self.lines[1:], self.lines*2,
                      [*self.lines[:2], self.lines[2].replace("350", "351")],
                      [self.lines[0] + " n=100", *self.lines[1:]],
                      [self.lines[0].replace("300", "nan"), *self.lines[1:]]):
            with self.assertRaises(ValueError):
                read_profile(lines)


class ResponseChecks(unittest.TestCase):
    def test_long_isolation_repeats_the_short_requests_after_mixed_precision(self):
        waves = isolation_cases(True)
        self.assertEqual(len(waves), 6)
        self.assertEqual(waves[-1], waves[0])
        self.assertEqual(waves[:3], isolation_cases(False))
        self.assertTrue(all(len(wave) == 4 for wave in waves))

    def test_thoughts_never_count_as_an_answer(self):
        m = {"content": "  ", "reasoning_content": "test"}
        self.assertTrue(thinking(m))
        self.assertEqual(visible(m), "")
        self.assertFalse(clean("<ThInK>"))
        self.assertFalse(clean("<|message_model|>"))

    def test_local_references(self):
        self.assertEqual(validate_url("http://[::1]:8890"), "http://[::1]:8890")
        for u in ("http://example.org", "http://localhost.example.org", "file:///test"):
            with self.assertRaises(ValueError):
                validate_url(u)

    def test_power_sequence_requires_all_twelve_terms(self):
        for start in (1, 2):
            terms = [start << k for k in range(12)]
            text = json.dumps(terms)
            self.assertEqual(power_list(text), f"json_from_{start}")
            self.assertEqual(power_list("```json\n"+text+"\n```"), f"fenced_from_{start}")
            for invalid in (terms[1:], terms[::-1], [True]+terms[1:],
                            [float(n) for n in terms], [start]+terms, [4096]):
                self.assertEqual(power_list(json.dumps(invalid)), "wrong_values")
        self.assertEqual(power_list("4096 and more"), "not_json")
        self.assertEqual(power_list("[]"), "wrong_values")

    def test_compare_tools_semantically(self):
        class MockServer:
            def complete(self, *args, **kwargs):
                fn = {"name": "example", "arguments": '{"x":7}'}
                return ({"content": "", "tool_calls": [{"function": fn, "id": "test-id"}]},
                        "tool_calls", {"prompt_tokens": 2, "completion_tokens": 7})
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            a = answer(MockServer(), Case("call", 8, 765, tools=True))
        self.assertEqual(a[1], [("example", {"x": 7})])
        self.assertEqual(stream.getvalue(), "")


class Recipe(unittest.TestCase):
    def test_pins(self):
        dc = (ROOT / "compose.yaml").read_text()
        dl = (ROOT / "tools/download.sh").read_text()
        docker = (ROOT / "Dockerfile").read_text()
        rev = re.search(r"N2_COMMIT: ([0-9a-f]{40})", dc)[1]
        self.assertIn(f"ARG N2_COMMIT={rev}", docker)
        self.assertIn("rev="+rev, (ROOT / "tools/build.sh").read_text())
        self.assertRegex(docker, r"@sha256:[0-9a-f]{64} AS base")
        for key in ("MODEL_REVISION", "DRAFT_REVISION"):
            self.assertIn(re.search(key+r": ([0-9a-f]{40})", dc)[1], dl)
        self.assertEqual(len(re.findall(r"^get_weight .* [a-f0-9]{64}$", dl, re.M)), 3)

    def test_config(self):
        dc = (ROOT / "compose.yaml").read_text()
        settings = re.findall(r"\$\{(\w+):-([^}]*)\}", dc)
        env = dict(re.findall(r"^(?:# )?([A-Z0-9_]+)=(\S+)$", (ROOT / ".env.example").read_text(), re.M))
        for key, default in settings:
            self.assertIn(key, env)
            if key != "MODEL_DIR":
                self.assertEqual(default, env[key], key)
        self.assertEqual(env["N2_PREFILL"], "exact")
        self.assertEqual(env["N2_TC_MIN"], "1024")
        self.assertIn(":/models:ro", dc)
        self.assertIn("127.0.0.1", dc)

    def test_tensor_benchmark_profile(self):
        # Keep the reference controls identical except for prefill arithmetic.
        raw = (ROOT / "tensor-draft.env").read_text()
        entries = [line.split("=", 1) for line in raw.splitlines() if line and not line.startswith("#")]
        profile = dict(entries)
        self.assertEqual(len(entries), len(profile))
        variables = ("N2_IMAGE N2_MMA N2_PREFILL N2_TC_MIN N2_PACK_DRAFT N2_BATCH N2_GROUP N2_WAIT_US "
                     "PARALLEL CONTEXT PREFILL_CHUNK SPEC DRAFT_MAX DRAFT_CONF REASONING_EFFORT ENABLE_THINKING")
        dc = dict(re.findall(r"\$\{(\w+):-([^}]*)\}", (ROOT / "compose.yaml").read_text()))
        expected = {key: dc[key] for key in variables.split()}
        expected["N2_PREFILL"] = "tensor"
        self.assertEqual(profile, expected)
        self.assertEqual(profile["SPEC"], "draft")
        self.assertEqual(profile["REASONING_EFFORT"], "medium")
        self.assertEqual(profile["N2_TC_MIN"], "1024")

    def test_reject_invalid_settings_before_loading(self):
        env = dict(re.findall(r"^([A-Z0-9_]+)=(\S+)$", (ROOT / ".env.example").read_text(), re.M))
        for k, v in (("N2_GROUP", "7"), ("PORT", "65536"), ("CONTEXT", "131073"),
                     ("PARALLEL", "5"), ("PREFILL_CHUNK", "4097"), ("PREFILL_CHUNK", "7"),
                     ("N2_PREFILL", "lossy"), ("N2_TC_MIN", "131073"), ("N2_PACK_DRAFT", "2"),
                     ("N2_WAIT_US", "-1"), ("N2_MMA", "24"), ("N2_BATCH", "2"),
                     ("DRAFT_MAX", "8"), ("DRAFT_CONF", "155"), ("SPEC", "auto"),
                     ("TOP_K", "-4"), ("TEMP", "abc"), ("TOP_P", "1.1"),
                     ("ENABLE_THINKING", "sometimes"), ("REASONING_EFFORT", "slow")):
            with self.subTest(setting=k):
                run = subprocess.run(["bash", "tools/serve.sh"], cwd=ROOT, timeout=3,
                                     env={"PATH": os.defpath, **env, k: v}, capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertEqual(run.stderr.strip(), "Invalid setting: "+k)

    def test_extra_kernel_sources_are_in_build(self):
        build = (ROOT/"tools/build.sh").read_text()
        fragments = build.split("for fragment in ", 1)[1].split("; do", 1)[0].replace("\\", "").split()
        self.assertCountEqual(fragments, [p.stem for p in (ROOT/"kernels").glob("*.cuh")])
        for header in (ROOT/"engine").glob("*.h"):
            name = "engine/" + header.name
            self.assertIn(name, build)
            self.assertIn(name, (ROOT/"Dockerfile").read_text())
            self.assertIn("!"+name, (ROOT/".dockerignore").read_text())
        self.assertIn("sm_121", build)
        self.assertNotIn("--use_fast_math", build)


class Fragments(unittest.TestCase):
    def test_ring_commit(self):
        # The newest row wins even when there are several full wraps in
        # one launch. GPU blocks may run in any order.
        for cap in (1024, 8192):
            for count in (1, 257, 1023, 1024, 1025, 2048, 4095, 4096):
                for base in (0, cap-1, cap+123, 123451):
                    wrote = [i for i in range(count) if i+cap >= count]
                    expected = {(base+i) % cap: i for i in range(count)}
                    self.assertEqual(len(wrote), len(expected))
                    self.assertEqual({(base+i) % cap: i for i in wrote}, expected)

    def test_split_x_packing(self):
        out = {}
        for local in range(8):
            for col in range(32):
                slot = 32*((col//8)*2+(col & 1))+local*4+((col >> 1) & 3)
                out[slot] = (local, col)
        self.assertEqual(len(out), 256)
        for word in range(8):
            for lane in range(32):
                col = (word//2)*8 + 2*(lane % 4) + word % 2
                self.assertEqual(out[word*32+lane], (lane//4, col))

    def test_flash_masks(self):
        for window in (0, 1024):
            rows = 16 if window else 32
            for base in (0, 3, 63, 117, 127, 1018, 1024, 1055, 4103, 8192, 131041):
                for n in (1, 7, 16, 31):
                    for row0 in range(base - base % rows, base+n, rows):
                        end = min(base+n, row0+rows)
                        begin = max(0, row0-1023) if window else 0
                        split = 64*((end-begin+127)//128)
                        for pos in range(max(row0, base), end):
                            start = max(0, pos+1-window) if window else 0
                            # Aligned global groups must retain the midpoint
                            # of both former 16-row tiles, even on a partial row.
                            if not window:
                                stop = min(base+n, (pos & ~15)+16)
                                self.assertEqual(split, 64*((stop+127)//128))
                            # Clamp the two disjoint intervals as n2_prob does.
                            covered = 0
                            for sp in (0, 1):
                                first = begin+sp*split
                                last = min(first+split, end)
                                covered += max(0, min(pos+1, last)-max(start, first))
                            self.assertEqual(covered, pos+1-start)

    def test_staged_position_indices(self):
        # Mask before indexing. A tile may straddle either edge of [0,1023].
        for rows, halo, slots in ((16, 63, 80), (32, 63, 96), (8, 79, 96)):
            for delta in (-31, 0, 62, 63, 920, 992, 1023, 1024, 1086, 1103):
                origin = delta-halo
                for pos in range(rows):
                    for key in range(halo+1):
                        distance = delta+pos-key
                        if 0 <= distance < 1024:
                            self.assertLess(origin, 1024)
                            self.assertIn(distance-origin, range(slots))

    def test_sum_conv_halo(self):
        # Every valid token sees previous state or its three predecessors.
        for n in (96, 97, 1023, 1024, 1025, 4095, 4096):
            state = [-3, -2, -1]
            tail = []
            for start in range(0, n, 32):
                data = [state[t+3] if t < 0 else t for t in range(start-3, min(n, start+32))]
                for j, t in enumerate(data[3:]):
                    self.assertEqual(data[j:j+4], list(range(t-3, t+1)))
                    if t >= n-3:
                        tail.append(t)
            self.assertEqual(tail, [n-3, n-2, n-1])

    def test_quad_transpose(self):
        # Trace (row, word) through the two butterfly shuffles in experts.cuh.
        for g in range(8):
            w = [[(g+8*lane, word) for word in range(4)] for lane in range(4)]
            for mask in (1, 2):
                moved = [row[:] for row in w]
                for lane in range(4):
                    for word in range(4):
                        if (word ^ lane) & mask:
                            moved[lane][word] = w[lane ^ mask][word ^ mask]
                w = moved
            for lane in range(4):
                self.assertEqual(w[lane], [(g+8*row, lane) for row in range(4)])
        self.assertEqual(len({(g*37*4+t) % 32 for g in range(8) for t in range(4)}), 32)

    def test_packed_trellis_transpose(self):
        # Trace the byte permutations and both shuffles in n2_words.
        # Each 32-bit input contains junk above its 16-bit trellis state.
        def permute(a, b, sel):
            data = a.to_bytes(4, "little") + b.to_bytes(4, "little")
            return sum(data[sel >> (4*i) & 7] << (8*i) for i in range(4))

        for g in range(8):
            h = [[0xface0000 | ((g+8*lane) << 8) | j for j in range(4)]
                 for lane in range(4)]
            pairs = [(permute(a, b, 0x5410), permute(c, d, 0x5410)) for a, b, c, d in h]
            sent = [x if lane & 2 else y for lane, (x, y) in enumerate(pairs)]
            stay, flip = [], []
            for lane, (x, y) in enumerate(pairs):
                peer = sent[lane ^ 2]
                u, v = (peer, y) if lane & 2 else (x, peer)
                stay.append(permute(u, v, 0x7632 if lane & 1 else 0x5410))
                flip.append(permute(u, v, 0x5410 if lane & 1 else 0x7632))
            for lane in range(4):
                lo, hi = stay[lane], flip[lane ^ 1]
                if lane & 1:
                    lo, hi = hi, lo
                self.assertEqual([lo & 65535, hi & 65535, lo >> 16, hi >> 16],
                                 [row[lane] & 65535 for row in h])

    def test_grouped_split_coverage(self):
        # The union may load unused padding. Every consumed key must be
        # inside that union, including split-size changes within a tile.
        for window in (0, 1024):
            for base in (0, 1, 33, 255, 961, 1019, 1023, 1040, 2029, 8191, 131064):
                for n in range(1, 9):
                    end = base+n
                    start0 = max(0, base+1-window) if window else 0
                    s0 = 64 if window else max(64, base//16+1)
                    s1 = 64 if window else max(64, (end+15)//16)
                    for pos in range(base, end):
                        start = max(0, pos+1-window) if window else 0
                        split = 64 if window else max(64, pos//16+1)
                        for index in range(16):
                            shift = start+index*split - (start0+index*s0)
                            self.assertTrue(0 <= shift < 16)
                            self.assertLessEqual(split, s1)
                            self.assertLessEqual(start0 + index*s0, start+index*split)


if __name__ == "__main__":
    unittest.main()
