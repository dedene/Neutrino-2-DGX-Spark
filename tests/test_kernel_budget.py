import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from kernel_budget import parse, estimate

CFG = dict(num_hidden_layers=24, loop_config=dict(core_start=6, core_end=18, num_passes=3),
           local_layer_ids=[i for i in range(24) if i % 6 != 5], sliding_window_size=1024,
           num_attention_heads=24, num_key_value_heads=8, head_dim=128, hidden_size=2304,
           num_experts_per_tok=8, n_routed_experts=128, d_rel=16, intermediate_size=1152)


def fixture():
    samples = {"tc_q": (48, 40), "tc_o": (48, 20), "attn_kv_batch_nf4_t16": (48, 32),
               "flash_local": (40, 35), "flash_full": (8, 24), "merge_tc": (48, 12),
               "experts_32_f": (48, 55), "dn_strip": (432, 40), "conv_strip": (432, 12)}
    lines = [f"[kernel] name=n2_{key} launches={calls} us={us}" for key, (calls, us) in samples.items()]
    return lines + ["[kernels] n=1024 measured_us=270 wall_us=300"]


def routes():
    group = dict(groups=48, tiles=12288, unique_MB_per_token=1.)
    return dict(n=1024, mode="tensor", chunk=1024, workload="random", gu=group, dn=group.copy())


class KernelBudget(unittest.TestCase):
    def test_only_matrix_kernels_are_replaced(self):
        rep = estimate(CFG, parse(fixture()), routes())
        self.assertAlmostEqual(rep["fixed_us"], 30 + 12 + 12)
        self.assertGreater(rep["padded_us"]["attention"], rep["math_us"]["attention"])
        self.assertGreaterEqual(rep["scenario_us"], rep["fixed_us"] + sum(rep["padded_us"].values()))
        self.assertLess(rep["scenario_us"], rep["wall_us"])
        busy = routes()
        busy["dn"]["tiles"] *= 2
        higher = estimate(CFG, parse(fixture()), busy)
        self.assertEqual(higher["padded_us"]["dn"], 2 * rep["padded_us"]["dn"])
        self.assertEqual(higher["padded_us"]["gu"], rep["padded_us"]["gu"])

    def test_mixed_expert_tiles_and_shared_kv(self):
        profile = parse(fixture())
        profile["n"] = 3072
        kernels = profile["kernels"]
        kernels["n2_shared_kv_nf4"] = kernels.pop("n2_attn_kv_batch_nf4_t16")
        kernels["n2_shared_kv_nf5"] = (48, 1.)
        kernels["n2_experts_40_f"] = (48, 1.)
        for name, calls in (("tc_q", 96), ("tc_o", 96), ("flash_local", 80),
                            ("flash_full", 16), ("dn_strip", 1296)):
            key = "n2_" + name
            kernels[key] = (calls, kernels[key][1])
        usage = routes()
        usage.update(n=3072, chunk=2048)
        usage["gu"].update(groups=96, tiles=20000 + 12288, tiles40=20000)
        usage["dn"].update(groups=144, tiles=3*12288)
        report = estimate(CFG, profile, usage)
        self.assertAlmostEqual(report["padded_us"]["gu"] / report["math_us"]["gu"],
                               (40*20000 + 32*12288) / (48*8*3072))
        for bad in (0, 1, 20001, 32288):
            usage["gu"]["tiles40"] = bad
            with self.assertRaises(ValueError):
                estimate(CFG, profile, usage)

    def test_padding_matches_kv_kernel_on_partial_tiles(self):
        for mode in ("exact", "tensor"):
            for chunk in (496, 512, 528, 531, 576):
                n = 3*chunk
                usage = routes()
                usage.update(chunk=chunk, n=n, mode=mode)
                for k in ("gu", "dn"):
                    usage[k].update(groups=144, tiles=n*12)
                ks = {"experts_32_f": 144, "experts_32_2": 144}
                if mode == "tensor":
                    ks.update(tc_q=144, tc_o=144, flash_local=120, flash_full=24)
                else:
                    ks.update(attn_q_batch_t16=144, oproj_batch_t16=144,
                              precise_window16=120*((chunk+63)//64), precise_full=24)
                def project(kv):
                    kernels = {"n2_" + k: (v, 1.) for k, v in {**ks, kv: 144}.items()}
                    return estimate(CFG, dict(n=n, measured_us=len(kernels), wall_us=300,
                                              kernels=kernels), usage)
                old = project("attn_kv_batch_nf4_t16")
                cost = old["math_us"]["projections"]
                self.assertAlmostEqual(old["padded_us"]["projections"], cost*math.ceil(chunk/16)*16/chunk)
                if chunk < 512:
                    with self.assertRaises(ValueError):
                        project("shared_kv_nf4")
                    continue
                new = project("shared_kv_nf5")
                extra = math.ceil(chunk/64)*64 - math.ceil(chunk/16)*16
                kv = 48*2*2*2304*1024/(29.16*1e6)
                self.assertAlmostEqual(new["padded_us"]["projections"],
                                       old["padded_us"]["projections"] + kv*extra/chunk)
                self.assertEqual(new["math_us"], old["math_us"])

    def test_exact_split_and_tail(self):
        data = fixture()
        lines = [r.replace("tc_q", "attn_q_batch_t16").replace("tc_o", "oproj_batch_t16")
                 .replace("flash_local launches=40", "precise_local launches=640")
                 .replace("flash_full", "precise_full") for r in data]
        exact = dict(routes(), mode="exact")
        out = estimate(CFG, parse(lines), exact)
        self.assertAlmostEqual(out["fixed_us"], 54)
        current = [s.replace("precise_local", "precise_window16") for s in lines]
        other = estimate(CFG, parse(current), exact)
        self.assertEqual(other["fixed_us"], out["fixed_us"])
        self.assertLess(other["padded_us"]["attention"], out["padded_us"]["attention"])
        for bad in (dict(chunk=4096), dict(chunk=1000), dict(chunk=200)):
            with self.assertRaises(ValueError):
                estimate(CFG, parse(lines), dict(exact, **bad))
        with self.assertRaises(ValueError):
            estimate(CFG, parse([x.replace("launches=640", "launches=40") for x in lines]), exact)

    def test_require_complete_timing(self):
        data = fixture()
        for bad in (data[:-1], data[1:], data + data, [data[0]] + data,
                    data[:-1] + ["[kernels] n=1024 measured_us=nan wall_us=300"]):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_reject_other_prompt_or_mode(self):
        for config in (dict(mode="exact"), dict(workload="logs"), dict(n=1025),
                       dict(chunk=300), dict(gu=dict(groups=48, tiles=100, unique_MB_per_token=1.))):
            with self.assertRaises(ValueError):
                estimate(CFG, parse(fixture()), dict(routes(), **config))


if __name__ == "__main__":
    unittest.main()
