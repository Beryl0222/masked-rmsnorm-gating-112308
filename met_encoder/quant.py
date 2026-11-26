"""校准与成组整数量化。

比例、槽位与编码规则全部来自 README：

* 一个打包组内未占用浮点保留槽的有效值共用**一个** 2 的整数次幂比例，
  指数范围 -16..8，全零组取最小比例 2^-16；
* int8 仅使用 -127..127，最近偶数（银行家）舍入；缺测/未到齐位写哨兵 -128；
* 同一比例会让某通道越界（|a/s|>127）或误差超组上限时，该通道只能进浮点
  保留槽；浮点槽整数位写 0，真实值由旁表按 (组, 槽内下标) 记录，旁表有值
  即优先读取，并与哨兵码明确区分；
* 方案择优次序：浮点槽少 -> 组内总绝对误差小 -> 比例数值小 ->
  保留槽位编号字典序。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .spec import EXP_MAX, EXP_MIN, INT_MAX, INT_MIN, SENTINEL

if TYPE_CHECKING:
    from .forward import FusedOutput


def round_half_even(x: np.ndarray | float) -> np.ndarray | float:
    """最近偶数舍入（numpy rint 即 ties-to-even）。"""
    return np.rint(x)


@dataclass(frozen=True)
class GroupPlan:
    """一个组的量化方案（在特定到齐状态下确定）。"""

    group_index: int
    exponent: int
    scale: float
    float_slots: tuple[int, ...]  # 槽内下标（按组内序）
    tolerance: float
    max_abs_error: float
    total_abs_error: float
    valid_cells: tuple[tuple[int, int], ...]  # 与槽内下标对齐的 (行,通道)
    missing_cells: tuple[int, ...]  # 组内序下标
    values: tuple[float, ...]  # 有效激活，与 valid_cells 对齐

    @property
    def slot_count(self) -> int:
        return len(self.float_slots)

    def is_compliant(self) -> bool:
        return self.max_abs_error <= self.tolerance + 1e-15


@dataclass
class QuantizedGroup:
    plan: GroupPlan
    signed_bytes: np.ndarray  # int8，含哨兵 -128
    side_table: dict[int, float]  # 槽内下标 -> 全精度浮点值

    @property
    def unsigned_bytes(self) -> np.ndarray:
        """同一位型的二补码无符号字节。"""
        return self.signed_bytes.view(np.uint8).copy()

    def decode(self) -> np.ndarray:
        """反量化回 float64：旁表优先，其次比例，哨兵位置给 NaN。"""
        plan = self.plan
        out = np.empty(len(plan.values) + len(plan.missing_cells), dtype=np.float64)
        valid_positions = sorted(
            set(range(len(out))) - set(plan.missing_cells)
        )
        for pos, value in zip(valid_positions, plan.values):
            if pos in self.side_table:
                out[pos] = self.side_table[pos]
            else:
                code = int(self.signed_bytes[pos])
                out[pos] = code * plan.scale
        for pos in plan.missing_cells:
            out[pos] = np.nan
        return out


def _quantize_codes(values: np.ndarray, scale: float) -> np.ndarray:
    return round_half_even(values / scale).astype(np.int64)


def _enumerate_exponents(values: np.ndarray) -> list[int]:
    """不会让任何整数通道越界的指数（升序）。"""
    finite = np.isfinite(values)
    if not finite.any() or np.max(np.abs(values[finite])) == 0.0:
        return [EXP_MIN]
    amax = float(np.max(np.abs(values[finite])))
    # 需要 s >= amax/127，即 2^e >= amax/127
    e_floor = int(np.ceil(np.log2(amax / INT_MAX) - 1e-15))
    return [e for e in range(max(EXP_MIN, e_floor), EXP_MAX + 1)]


def _score(
    exponent: int,
    float_idx: tuple[int, ...],
    values: np.ndarray,
) -> tuple[float, float]:
    """返回 (总绝对误差, 最大绝对误差)。浮点槽误差为 0。"""
    scale = float(np.exp2(exponent))
    int_idx = np.array(sorted(set(range(len(values))) - set(float_idx)))
    if len(int_idx) == 0:
        return 0.0, 0.0
    codes = _quantize_codes(values[int_idx], scale)
    err = np.abs(codes * scale - values[int_idx])
    return float(np.sum(err)), float(np.max(err)) if len(err) else 0.0


def plan_group(output: "FusedOutput", group_index: int, tolerance: float) -> GroupPlan:
    """对一个组求最优合法量化方案；额度不足由打包层据此拒绝，不在此处决定。"""
    spec = output.spec
    group = spec.groups[group_index]
    values: list[float] = []
    valid_cells: list[tuple[int, int]] = []
    missing_cells: list[int] = []
    for pos, (r, c) in enumerate(group):
        if output.effective[spec.channel_loc[c][0]][r, spec.channel_loc[c][1]]:
            values.append(output.value_at(r, c))
            valid_cells.append((r, c))
        else:
            missing_cells.append(pos)

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)

    best: GroupPlan | None = None
    # 槽数从 0 枚举到 n；找到的第一个合规槽数即最小槽数，可提前停止
    for k in range(n + 1):
        candidates: list[GroupPlan] = []
        for float_idx in combinations(range(n), k):
            float_set = set(float_idx)
            int_idx = np.array(sorted(set(range(n)) - float_set))
            if len(int_idx) == 0:
                exponents = [EXP_MIN]
            else:
                exponents = _enumerate_exponents(arr[int_idx])
            for exp in exponents:
                total_err, max_err = _score(exp, float_idx, arr)
                plan = GroupPlan(
                    group_index=group_index,
                    exponent=exp,
                    scale=float(np.exp2(exp)),
                    float_slots=float_idx,
                    tolerance=float(tolerance),
                    max_abs_error=max_err,
                    total_abs_error=total_err,
                    valid_cells=tuple(valid_cells),
                    missing_cells=tuple(missing_cells),
                    values=tuple(values),
                )
                if plan.is_compliant():
                    candidates.append(plan)
        if candidates:
            # 同槽数内：总误差小 -> 比例数值小 -> 槽位编号字典序
            best = min(
                candidates,
                key=lambda p: (p.total_abs_error, p.scale, p.float_slots),
            )
            break

    if best is None:  # 理论上 n 个全浮点槽必然合规，仅作防御
        raise RuntimeError(f"组 {group_index} 不存在合规方案")
    return best


def encode_group(plan: GroupPlan) -> QuantizedGroup:
    """按组内序生成有符号字节与浮点旁表（浮点槽写 0，缺测写哨兵）。"""
    n_cells = len(plan.values) + len(plan.missing_cells)
    codes = np.zeros(n_cells, dtype=np.int8)
    side_table: dict[int, float] = {}

    valid_positions = sorted(set(range(n_cells)) - set(plan.missing_cells))
    for pos, value in zip(valid_positions, plan.values):
        if pos in plan.float_slots:
            codes[pos] = 0
            side_table[pos] = float(value)
        else:
            q = int(_quantize_codes(np.asarray(value), plan.scale))
            if not INT_MIN <= q <= INT_MAX:
                # 比例若会让通道越界，该通道只能进浮点槽——方案层已保证
                raise OverflowError(f"组 {plan.group_index} 位置 {pos} 越界: {q}")
            codes[pos] = np.int8(q)
    for pos in plan.missing_cells:
        codes[pos] = SENTINEL
    return QuantizedGroup(plan=plan, signed_bytes=codes, side_table=side_table)


def decode_group(quant: QuantizedGroup) -> np.ndarray:
    return quant.decode()


def decode_bytes(
    signed: Sequence[int] | np.ndarray,
    exponent: int,
    side_table: dict[int, float],
) -> np.ndarray:
    """独立解码入口：只依赖字节、指数与旁表（跨设备互操作）。"""
    s = np.asarray(signed, dtype=np.int8)
    scale = float(np.exp2(exponent))
    out = np.empty(len(s), dtype=np.float64)
    for i, byte in enumerate(s):
        if byte == SENTINEL:
            out[i] = np.nan
        elif i in side_table:
            out[i] = float(side_table[i])
        else:
            out[i] = int(byte) * scale
    return out
