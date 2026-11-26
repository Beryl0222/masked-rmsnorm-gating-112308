"""训练侧：全精度前向 + 仅对连续路径求导的反向传播。

约定（任务要求 + README「数据约定」）：

* 训练程序收全精度结果和梯度，业务只对连续 RMSNorm/门控路径求导；
  部署端的整数饱和与最近偶数舍入不产生训练梯度，本模块因此不依赖
  ``quant``，量化误差不进入反向；
* 同一次调用中多个片区/消费者的伴随种子先合并（重复 (行,通道) 相加），
  只对有效单元回传，缺测、未到齐与越界种子一律拒收；
* 反向只保留与输入同形的紧凑块表和每行标量，不保存无界前向中间量，
  不构造整批展开掩膜；
* 回传原输入、可学缩放（scale）和门控参数（gate_scale/gate_bias）的梯度。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .forward import FusedOutput, fused_forward

if TYPE_CHECKING:
    from .spec import EncoderSpec


@dataclass
class TrainResult:
    output: FusedOutput
    grad_inputs: tuple[np.ndarray, ...]  # 与各 part.values 同形
    grad_scale: np.ndarray  # (n_channels,)
    grad_gate_scale: np.ndarray
    grad_gate_bias: np.ndarray
    merged_seed_rows: np.ndarray
    merged_seed_channels: np.ndarray
    merged_seed_values: np.ndarray


def _merge_seeds(
    seeds: Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合并 (行, 通道, 伴随) 种子：同格点重复种子相加，按 (行,通道) 排序。"""
    if len(seeds) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    arr = np.asarray(seeds, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("种子必须是 (row, channel, cotangent) 三元组")
    rows = arr[:, 0].astype(np.int64)
    chans = arr[:, 1].astype(np.int64)
    vals = arr[:, 2].copy()
    order = np.lexsort((chans, rows))
    rows, chans, vals = rows[order], chans[order], vals[order]
    # 直接在有序 (行,通道) 键上合并，避免大数乘法编码的溢出风险
    change = np.ones(len(rows), dtype=bool)
    change[1:] = (rows[1:] != rows[:-1]) | (chans[1:] != chans[:-1])
    group_id = np.cumsum(change) - 1
    out_rows = rows[change]
    out_chans = chans[change]
    merged = np.zeros(len(out_rows), dtype=np.float64)
    np.add.at(merged, group_id, vals)
    return out_rows, out_chans, merged


def train_step(
    spec: "EncoderSpec",
    seeds: Sequence[Sequence[float]],
    *,
    strict_seeds: bool = True,
) -> TrainResult:
    """全精度前向 + 稀疏伴随反向。

    量化/门控的整数部署路径不参与：梯度只经过连续 sigmoid 门控与
    RMSNorm，饱和和舍入对训练不可见。

    缺测/未到齐单元没有连续激活，种子落在其上时默认（``strict_seeds=True``）
    拒收；批处理入口可置 ``False`` 跳过这些种子——它们对连续路径的贡献本
    就为零，回传梯度与跳过一致。
    """
    output = fused_forward(spec)

    seed_rows, seed_chans, seed_vals = _merge_seeds(seeds)
    n_channels = spec.n_channels
    grad_scale = np.zeros(n_channels, dtype=np.float64)
    grad_gate_scale = np.zeros(n_channels, dtype=np.float64)
    grad_gate_bias = np.zeros(n_channels, dtype=np.float64)
    grad_x_parts: list[np.ndarray] = [
        np.zeros_like(part.values) for part in spec.parts
    ]

    # 每行的伴随累加器（紧凑一维，长度 nrows），避免整批展开
    row_x_dn = np.zeros(spec.nrows, dtype=np.float64)

    # 逐有效种子单元回传：门控 a = y*p, p=sigmoid(g_s*y+g_b)
    for seed_idx in range(len(seed_rows)):
        r = int(seed_rows[seed_idx])
        c = int(seed_chans[seed_idx])
        da = float(seed_vals[seed_idx])
        if not (0 <= r < spec.nrows and 0 <= c < n_channels):
            raise ValueError(f"种子引用越界格点 ({r},{c})")
        pi, li = spec.channel_loc[c]
        if not output.effective[pi][r, li]:
            if strict_seeds:
                raise ValueError(
                    f"种子 ({r},{c}) 落在缺测/未到齐通道上，连续路径无定义，拒收"
                )
            continue

        y = output.y[pi][r, li]
        p = output.gate_prob[pi][r, li]
        x = spec.parts[pi].values[r, li]
        s_ch = spec.scale[list(spec.parts[pi].channels)][li]
        inv = output.inv_rms[r]

        # da/dy = p + y*p*(1-p)*gate_scale（p 对 y 的导数含 gate_scale）
        dy = da * (p + y * p * (1.0 - p) * spec.gate_scale[c])
        grad_gate_bias[c] += da * y * p * (1.0 - p)
        grad_gate_scale[c] += da * y * p * (1.0 - p) * y
        grad_scale[c] += dy * x * inv

        # 对归一化输入 n = x*inv_rms 的伴随（先按行聚合，最后统一换算 dx）
        dn = dy * s_ch
        row_x_dn[r] += dn * x
        grad_x_parts[pi][r, li] = dn * inv  # 先存 inv_rms 主项

    # RMS 分母项：d(inv_rms)/dx_j = -inv_rms^3 * x_j / N（注意不含 s_j：
    # inv_rms 是 x 的函数，逐通道缩放在其下游）
    counts = np.maximum(output.valid_count, 1).astype(np.float64)
    row_factor = -(output.inv_rms**3) / counts
    for pi, part in enumerate(spec.parts):
        eff = output.effective[pi]
        if not eff.any():
            continue
        rr, ll = np.where(eff)
        extra = row_factor[rr] * row_x_dn[rr] * part.values[rr, ll]
        grad_x_parts[pi][rr, ll] += extra
        # 行内无有效通道时 inv_rms=0，种子也无法落在该行，因子安全

    return TrainResult(
        output=output,
        grad_inputs=tuple(grad_x_parts),
        grad_scale=grad_scale,
        grad_gate_scale=grad_gate_scale,
        grad_gate_bias=grad_gate_bias,
        merged_seed_rows=seed_rows,
        merged_seed_channels=seed_chans,
        merged_seed_values=seed_vals,
    )
