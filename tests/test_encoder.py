"""融合 RMSNorm/门控/成组量化端到端核对。

覆盖任务的硬性约定：
1. 跨计算块共享格点 RMS（不是每块各自归一）；
2. 缺测不占分母、物理零仍有效、未到齐通道无有效状态；
3. 幂次比例、越界/超标通道强制浮点槽、哨兵与浮点槽区分、二补码同型；
4. 组优先级共享额度、拒交与替代、同组跨请求同编码；
5. 回执关联有效支持、旧回执按旧前向路径可读、缺片修订；
6. 连续路径 VJP 与有限差分一致，饱和/舍入不产生训练梯度；
7. 多个消费者并行读取不同批次的支持校验。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from met_encoder.forward import fused_forward
from met_encoder.io import read_signed_bytes, read_unsigned_bytes, write_package
from met_encoder.package import build_revision
from met_encoder.quant import (
    decode_bytes,
    encode_group,
    plan_group,
    round_half_even,
)
from met_encoder.spec import SENTINEL, EncoderSpec, load_spec
from met_encoder.training import _merge_seeds, train_step

DATA = Path(__file__).resolve().parents[1] / "data" / "exchange.json"


class FusedForwardTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(DATA)
        self.out = fused_forward(self.spec)

    def test_rms_shared_across_parts(self):
        # 手算：行0 有效值 3,0,0.1 -> mean_sq=(9+0+0.01)/3；行1 有效值 0,1e-5,-1e-5
        expect_inv = np.array(
            [
                1.0 / np.sqrt((9 + 0 + 0.01) / 3 + 1e-5),
                1.0 / np.sqrt(2e-10 / 3 + 1e-5),
            ]
        )
        np.testing.assert_allclose(self.out.inv_rms, expect_inv, rtol=1e-12)
        np.testing.assert_array_equal(self.out.valid_count, [3, 3])

    def test_physical_zero_is_effective_but_missing_is_not(self):
        # (0,2) 值为 0 但 valid=true：必须是有效单元且激活精确为 0
        self.assertTrue(self.spec.is_effective(0, 2))
        self.assertEqual(self.out.value_at(0, 2), 0.0)
        # (1,2) valid=false 即使原始值为 9 也不有效
        self.assertFalse(self.spec.is_effective(1, 2))
        self.assertEqual(self.out.value_at(1, 2), 0.0)

    def test_missing_excluded_from_denominator(self):
        # 人为把行0的有效零通道改成缺测：RMS 必须变化，证明分母确实剔除缺测
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["parts"][0]["valid"][0][1] = False
        spec2 = EncoderSpec(raw)
        out2 = fused_forward(spec2)
        self.assertNotAlmostEqual(out2.inv_rms[0], self.out.inv_rms[0])

    def test_manual_activation_values(self):
        # 行0通道0：norm=3*inv, y=norm*1, a=y*sigmoid(2y-0.2)
        inv = self.out.inv_rms[0]
        y = 3 * inv
        expect = y / (1 + np.exp(-(2 * y - 0.2)))
        self.assertAlmostEqual(self.out.value_at(0, 0), expect, places=12)

    def test_no_full_batch_mask_tensor(self):
        # 输出与中间状态全部按计算块紧凑存储，形状只含块内通道
        for part, y, eff in zip(
            self.spec.parts, self.out.y, self.out.effective
        ):
            self.assertEqual(y.shape, part.values.shape)
            self.assertEqual(eff.shape, part.valid.shape)
            self.assertEqual(y.shape[1], len(part.channels))

    def test_deterministic_across_runs(self):
        again = fused_forward(load_spec(DATA))
        for a, b in zip(self.out.activation, again.activation):
            np.testing.assert_array_equal(a, b)


class QuantizationTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(DATA)
        self.out = fused_forward(self.spec)

    def test_pow2_scale_and_round_half_even(self):
        self.assertEqual(round_half_even(0.5), 0.0)
        self.assertEqual(round_half_even(1.5), 2.0)
        self.assertEqual(round_half_even(2.5), 2.0)
        for g in range(2):
            plan = plan_group(self.out, g, float(self.spec.tolerance[g]))
            self.assertEqual(plan.scale, 2.0 ** plan.exponent)
            self.assertGreaterEqual(plan.exponent, -16)
            self.assertLessEqual(plan.exponent, 8)

    def test_group_plans_match_expected_slots(self):
        p0 = plan_group(self.out, 0, float(self.spec.tolerance[0]))
        p1 = plan_group(self.out, 1, float(self.spec.tolerance[1]))
        # 组0 大值 1.667 与小值无法共用比例达标 -> 恰好 1 个浮点槽
        self.assertEqual(p0.slot_count, 1)
        self.assertEqual(p0.float_slots, (0,))  # 大值在组内序首位
        # 组1 全整数即可达标 -> 0 槽，选最小比例（指数 -15）
        self.assertEqual(p1.slot_count, 0)
        self.assertEqual(p1.exponent, -15)

    def test_sentinel_float_slot_and_twos_complement(self):
        plan = plan_group(self.out, 0, float(self.spec.tolerance[0]))
        q = encode_group(plan)
        # 缺测位哨兵 -128，浮点槽整数位写 0 且旁表存真实值
        self.assertEqual(int(q.signed_bytes[2]), -128)
        self.assertEqual(int(q.signed_bytes[0]), 0)
        self.assertIn(0, q.side_table)
        self.assertEqual(q.side_table[0], plan.values[0])
        # 有符号/无符号是同一位型
        np.testing.assert_array_equal(
            q.signed_bytes.view(np.uint8), q.unsigned_bytes
        )
        self.assertEqual(int(q.unsigned_bytes[2]), 128)
        # 独立解码入口与组解码一致，哨兵位置为 NaN
        decoded = decode_bytes(q.signed_bytes, plan.exponent, q.side_table)
        np.testing.assert_array_equal(np.isnan(decoded), [False, False, True, False])
        np.testing.assert_allclose(decoded[:2], q.decode()[:2])

    def test_error_bounds_honored(self):
        for g in range(2):
            plan = plan_group(self.out, g, float(self.spec.tolerance[g]))
            q = encode_group(plan)
            decoded = q.decode()
            valid_idx = [i for i in range(len(decoded)) if not np.isnan(decoded[i])]
            err = np.abs(decoded[valid_idx] - np.asarray(plan.values))
            self.assertLessEqual(np.max(err), plan.tolerance + 1e-15)

    def test_overflow_value_forced_to_float_slot(self):
        # 构造一个超大激活：任何合法比例都会越界，只能进浮点槽
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        raw["parts"][0]["values"][0][0] = 1e6
        spec = EncoderSpec(raw)
        out = fused_forward(spec)
        plan = plan_group(out, 0, float(spec.tolerance[0]))
        self.assertEqual(plan.float_slots, (0,))
        q = encode_group(plan)
        # 旁表值与原激活完全一致，整数位仍写 0
        self.assertEqual(q.side_table[0], out.value_at(0, 0))

    def test_all_zero_group_uses_minimum_scale(self):
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        for part in raw["parts"]:
            part["values"] = np.zeros_like(part["values"]).tolist()
        spec = EncoderSpec(raw)
        out = fused_forward(spec)
        plan = plan_group(out, 1, float(spec.tolerance[1]))
        self.assertEqual(plan.exponent, -16)
        self.assertEqual(plan.slot_count, 0)


class PackageAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(DATA)
        self.out = fused_forward(self.spec)

    def _build(self, request_index, budget, cache=None):
        package, cache = build_revision(
            self.spec,
            self.out,
            request_index=request_index,
            requested_groups=tuple(self.spec.group_packs[request_index]),
            budget=budget,
            encoding_cache=cache,
        )
        return package, cache

    def test_priority_admission_refusal_and_substitution(self):
        # 请求0 含组0、组1；额度0：高优先级组0 需要1槽被拒，组1 替代交付
        pkg0, _ = self._build(0, 0)
        r = pkg0.current
        self.assertEqual(r.admitted, (1,))
        self.assertEqual(r.refused, (0,))
        self.assertIn(0, r.refusal_reasons)
        # 额度1：两组完整交付
        pkg1, _ = self._build(0, 1)
        self.assertEqual(pkg1.current.admitted, (0, 1))
        self.assertEqual(pkg1.current.slots_used, 1)

    def test_shared_encoding_identical_bytes_across_requests(self):
        cache = {}
        pkg_req0, cache = self._build(0, 2, cache)
        pkg_req1, cache = self._build(1, 2, cache)
        # 组1 同时被两个请求采用：字节与旁表逐字节一致
        b0 = pkg_req0.current.quantized[1].signed_bytes
        b1 = pkg_req1.current.quantized[1].signed_bytes
        np.testing.assert_array_equal(b0, b1)
        self.assertEqual(
            pkg_req0.current.quantized[1].side_table,
            pkg_req1.current.quantized[1].side_table,
        )

    def test_slot_budget_is_whole_package_pool(self):
        # 高优先级组先占共享池，低权重组不能先花名额
        pkg, _ = self._build(0, 1)
        self.assertEqual(pkg.current.slots_used, 1)
        self.assertLessEqual(pkg.current.slots_used, pkg.budget)

    def test_receipt_support_mismatch_rejected(self):
        pkg, _ = self._build(1, 0)
        support = pkg.current.support[1].effective_cells
        # 消费者拿着错误的有效支持来读 -> 拒绝
        with self.assertRaises(ValueError):
            pkg.read(1, expected_support=support[:-1])
        # 正确支持可读且跨设备（独立解码入口）一致
        view = pkg.read(1, expected_support=support)
        again = decode_bytes(
            view["signed_bytes"], view["exponent"], view["side_table"]
        )
        np.testing.assert_array_equal(np.isnan(again), np.isnan(view["decoded"]))
        np.testing.assert_allclose(
            again[~np.isnan(again)], view["decoded"][~np.isnan(view["decoded"])]
        )

    def test_persisted_bytes_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            pkg, _ = self._build(0, 1)
            manifest = write_package(Path(td), pkg)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            g1 = payload["revisions"][0]["groups"]["1"]
            bin_signed = Path(td) / (
                f"request_0_budget_1_rev0_group_1.int8.bin"
            )
            bin_unsigned = Path(td) / (
                f"request_0_budget_1_rev0_group_1.uint8.bin"
            )
            s = read_signed_bytes(bin_signed)
            u = read_unsigned_bytes(bin_unsigned)
            np.testing.assert_array_equal(s.view(np.uint8), u)
            self.assertEqual(g1["signed_codes"], s.tolist())
            # 旁表浮点以 hex 保存，精度无损
            side = {int(k): float.fromhex(v) for k, v in g1["side_table"].items()}
            decoded = decode_bytes(s, g1["exponent"], side)
            self.assertTrue(np.isfinite(decoded).any())


class ParallelConsumerTests(unittest.TestCase):
    def test_two_consumers_read_different_batches_via_receipts(self):
        # 批次 A：完整到齐；批次 B：只有分片 0。两个消费者各持自己的支持集合
        spec_a = load_spec(DATA)
        out_a = fused_forward(spec_a)
        spec_b = load_spec(DATA, delivery=[[0], [0]])
        out_b = fused_forward(spec_b)

        pkg_a, cache = build_revision(
            spec_a, out_a, request_index=1, requested_groups=(1,), budget=0
        )
        pkg_b, _ = build_revision(
            spec_b,
            out_b,
            request_index=1,
            requested_groups=(1,),
            budget=0,
            encoding_cache={},  # 不同批次/前向路径：独立缓存，禁止串用
        )
        support_a = pkg_a.current.support[1].effective_cells
        support_b = pkg_b.current.support[1].effective_cells
        self.assertNotEqual(support_a, support_b)

        # 消费者 A 用 A 的支持读 A，消费者 B 用 B 的支持读 B，均成功且值不同
        view_a = pkg_a.read(1, expected_support=support_a)
        view_b = pkg_b.read(1, expected_support=support_b)
        with self.assertRaises(ValueError):
            pkg_a.read(1, expected_support=support_b)  # 跨批次支持不匹配
        self.assertNotEqual(
            view_a["support_signature"], view_b["support_signature"]
        )

    def test_gate_state_deterministic_and_undefined_for_invalid(self):
        spec = load_spec(DATA)
        out = fused_forward(spec)
        # 有效单元门控状态可重复
        self.assertTrue(out.gate_open_at(0, 0))  # 大正激活，sigmoid 接近 1
        self.assertFalse(out.gate_open_at(1, 3))  # 负激活
        # 缺测/未到齐单元不存在门控状态
        self.assertFalse(out.gate_open_at(1, 2))
        spec_partial = load_spec(DATA, delivery=[[0], [0]])
        out_partial = fused_forward(spec_partial)
        self.assertFalse(out_partial.gate_open_at(0, 1))


class LateShardTests(unittest.TestCase):
    def test_not_arrived_has_no_effective_state(self):
        spec = load_spec(DATA, delivery=[[0], [0]])
        out = fused_forward(spec)
        # 分片1未到齐：通道1/3 既非有效也非缺测
        self.assertEqual(spec.cell_state(0, 1), "not_arrived")
        self.assertFalse(spec.is_effective(0, 1))
        # 行0 只剩分片0 的两个通道，其中一个物理零有效
        self.assertEqual(out.valid_count[0], 2)

    def test_revision_keeps_old_receipt_readable_and_recomputes_slots(self):
        spec0 = load_spec(DATA, delivery=[[0], [0]])
        out0 = fused_forward(spec0)
        package, cache0 = build_revision(
            spec0,
            out0,
            request_index=0,
            requested_groups=(0, 1),
            budget=1,
        )
        old_digest = package.current.path_digest
        old_group0_support = list(package.current.support[0].effective_cells)

        # 分片1 补齐
        spec1 = load_spec(DATA, delivery=[[0, 1], [0, 1]])
        out1 = fused_forward(spec1)
        build_revision(spec1, out1, package=package, encoding_cache={})
        self.assertEqual(len(package.revisions), 2)
        self.assertNotEqual(package.current.path_digest, old_digest)

        # 旧回执仍按旧前向路径可读
        old_view = package.read(0, revision_id=0)
        self.assertEqual(old_view["path_digest"], old_digest)
        self.assertEqual(
            [tuple(c) for c in old_view["effective_cells"]],
            [tuple(c) for c in old_group0_support],
        )
        # 新修订支持集合更大（补齐后有效单元增加）
        new_view = package.read(0, revision_id=1)
        self.assertGreater(
            len(new_view["effective_cells"]), len(old_view["effective_cells"])
        )

    def test_revision_can_release_or_consume_slots(self):
        # 部分到齐时组0 可能需要槽，补齐后统计量变化，槽数允许变化
        spec0 = load_spec(DATA, delivery=[[0], [0]])
        out0 = fused_forward(spec0)
        package, _ = build_revision(
            spec0, out0, request_index=0, requested_groups=(0, 1), budget=2
        )
        slots_rev0 = package.current.slots_used
        spec1 = load_spec(DATA, delivery=[[0, 1], [0, 1]])
        out1 = fused_forward(spec1)
        build_revision(spec1, out1, package=package, encoding_cache={})
        # 两次修订都在同一包内，且各自自洽
        for receipt in package.revisions:
            self.assertLessEqual(receipt.slots_used, package.budget)
        self.assertEqual(package.revisions[0].slots_used, slots_rev0)


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec(DATA)

    def test_merge_seeds_sums_duplicates(self):
        rows, chans, vals = _merge_seeds(
            [[1, 2, 2.0], [0, 0, 0.6], [0, 0, -0.2]]
        )
        self.assertEqual(list(zip(rows.tolist(), chans.tolist())), [(0, 0), (1, 2)])
        np.testing.assert_allclose(vals, [0.4, 2.0])

    def test_invalid_seed_rejected_in_strict_mode(self):
        with self.assertRaises(ValueError):
            train_step(self.spec, [[1, 2, 2.0]], strict_seeds=True)
        result = train_step(self.spec, [[1, 2, 2.0]], strict_seeds=False)
        # 跳过的缺测种子不产生任何梯度
        for gx in result.grad_inputs:
            np.testing.assert_array_equal(gx, np.zeros_like(gx))

    def test_vjp_matches_finite_difference(self):
        # 只对有效单元放种子，数值差分直接扰动全精度前向（连续路径）
        seeds = [[0, 0, 0.6], [0, 2, -1.3], [1, 1, 0.7]]
        result = train_step(self.spec, seeds)

        def scalar_loss(spec):
            out = fused_forward(spec)
            total = 0.0
            for r, c, w in seeds:
                total += w * out.value_at(r, c)
            return total

        eps = 1e-7
        # 对每个 part 的每个输入做差分（缺测/未到齐位置梯度应为 0）
        for pi, part in enumerate(self.spec.parts):
            raw = self.spec.raw
            for li in range(len(part.channels)):
                for r in range(self.spec.nrows):
                    bumped = json.loads(json.dumps(raw))
                    bumped["parts"][pi]["values"][r][li] += eps
                    loss_up = scalar_loss(EncoderSpec(bumped))
                    bumped = json.loads(json.dumps(raw))
                    bumped["parts"][pi]["values"][r][li] -= eps
                    loss_dn = scalar_loss(EncoderSpec(bumped))
                    fd = (loss_up - loss_dn) / (2 * eps)
                    np.testing.assert_allclose(
                        result.grad_inputs[pi][r, li], fd, rtol=1e-7, atol=1e-7
                    )

        # 可学缩放与门控参数的差分
        for name, grad in (
            ("scale", result.grad_scale),
            ("gate_scale", result.grad_gate_scale),
            ("gate_bias", result.grad_gate_bias),
        ):
            raw = self.spec.raw
            for c in range(self.spec.n_channels):
                bumped = json.loads(json.dumps(raw))
                bumped[name][c] += eps
                up = scalar_loss(EncoderSpec(bumped))
                bumped = json.loads(json.dumps(raw))
                bumped[name][c] -= eps
                dn = scalar_loss(EncoderSpec(bumped))
                fd = (up - dn) / (2 * eps)
                np.testing.assert_allclose(grad[c], fd, rtol=1e-7, atol=1e-7)

    def test_quantization_has_no_training_gradient_path(self):
        # 训练结果只依赖连续前向：量化模块不出现在反向依赖里
        result = train_step(self.spec, [[0, 0, 1.0]])
        self.assertTrue(np.isfinite(np.concatenate([g.ravel() for g in result.grad_inputs])).all())
        # 改变容差（只影响量化方案）不改变训练梯度
        raw2 = json.loads(json.dumps(self.spec.raw))
        raw2["tolerance"] = [1e9, 1e9]
        result2 = train_step(EncoderSpec(raw2), [[0, 0, 1.0]])
        for g1, g2 in zip(result.grad_inputs, result2.grad_inputs):
            np.testing.assert_array_equal(g1, g2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
