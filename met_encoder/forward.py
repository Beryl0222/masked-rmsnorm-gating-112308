"""融合 RMSNorm + 门控前向（连续路径，全精度）。

关键约定（README「数据约定」）：

* RMSNorm 的分母由**同一格点跨所有计算块**的有效连续量共同决定，填充/缺测
  通道既不占分母，物理零仍按有效值参与；按块分别归一后再拼接会让部署侧
  门控阈值随拆分方式漂移，这里不允许；
* 缩放是逐通道可学参数，与空间（逐行）和通道（逐列）两种边界对齐：
  归一因子按行共享，通道缩放按列共享；
* 门控激活 ``a = y * sigmoid(gate_scale*y + gate_bias)`` 只在有效单元定义；
* 全流程在 float64 下逐位确定，不同设备对同一输入得到相同有效值与门控状态。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .spec import EncoderSpec


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # 分段计算，避免大负数下 1/(1+exp(-z)) 的精度抖动
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass
class FusedOutput:
    spec: "EncoderSpec"
    # 每个计算块一份紧凑结果，形状与该块输入相同，不做全批展开
    y: tuple[np.ndarray, ...]
    activation: tuple[np.ndarray, ...]
    gate_prob: tuple[np.ndarray, ...]
    effective: tuple[np.ndarray, ...]
    inv_rms: np.ndarray  # (nrows,) 跨行共享的归一因子
    valid_count: np.ndarray  # (nrows,) 每行参与分母的有效通道数

    def _locate(self, row: int, channel: int) -> tuple[int, int]:
        return self.spec.channel_loc[channel]

    def value_at(self, row: int, channel: int) -> float:
        """门控后连续激活；非有效单元返回 0.0（状态另行判断）。"""
        pi, li = self._locate(row, channel)
        return float(self.activation[pi][row, li])

    def y_at(self, row: int, channel: int) -> float:
        pi, li = self._locate(row, channel)
        return float(self.y[pi][row, li])

    def gate_open_at(self, row: int, channel: int) -> bool:
        """门控状态：sigmoid 预激活 >= 0.5 视为开启，仅对有效单元有定义。"""
        pi, li = self._locate(row, channel)
        return bool(self.effective[pi][row, li] and self.gate_prob[pi][row, li] >= 0.5)

    def group_activations(
        self, group_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按组内序取出紧凑的 (激活值, 行, 全局通道)，只含有效单元。"""
        vals: list[float] = []
        rows: list[int] = []
        chans: list[int] = []
        for r, c in self.spec.groups[group_index]:
            pi, li = self._locate(r, c)
            if self.effective[pi][r, li]:
                vals.append(float(self.activation[pi][r, li]))
                rows.append(r)
                chans.append(c)
        return (
            np.asarray(vals, dtype=np.float64),
            np.asarray(rows, dtype=np.int64),
            np.asarray(chans, dtype=np.int64),
        )


def fused_forward(spec: "EncoderSpec") -> FusedOutput:
    """一次融合前向：跨块 RMS 归约 -> 逐通道缩放 -> 连续门控。

    中间量只保存与输入同形的紧凑块表和每行一个标量（inv_rms），
    不保存无界的前向中间张量，也不构造覆盖全批通道的展开掩膜。
    """
    nrows = spec.nrows
    sum_sq = np.zeros(nrows, dtype=np.float64)
    valid_count = np.zeros(nrows, dtype=np.int64)
    arrived_masks: list[np.ndarray] = []
    effective_masks: list[np.ndarray] = []

    # ---- 第一遍：跨计算块的格点 RMS 归约（空间边界对齐）----
    for pi, part in enumerate(spec.parts):
        arrived = spec.part_arrived_rows(pi)
        arrived_masks.append(arrived)
        eff = arrived[:, None] & part.valid
        effective_masks.append(eff)
        np.add.at(sum_sq, np.where(arrived)[0], np.sum(part.values**2 * eff, axis=1)[arrived])
        valid_count += eff.sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_sq = np.divide(
            sum_sq,
            valid_count,
            out=np.zeros(nrows, dtype=np.float64),
            where=valid_count > 0,
        )
    # 该行没有任何有效连续量时归一因子置 0：下游有效掩膜会屏蔽全部单元
    inv_rms = np.where(valid_count > 0, 1.0 / np.sqrt(mean_sq + spec.epsilon), 0.0)

    y_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    prob_parts: list[np.ndarray] = []

    # ---- 第二遍：逐通道缩放与门控（通道边界对齐）----
    for pi, part in enumerate(spec.parts):
        ch_scale = spec.scale[list(part.channels)]
        ch_gscale = spec.gate_scale[list(part.channels)]
        ch_gbias = spec.gate_bias[list(part.channels)]
        eff = effective_masks[pi]

        normed = part.values * inv_rms[:, None]
        y = normed * ch_scale
        z = ch_gscale * y + ch_gbias
        prob = _sigmoid(z)
        act = y * prob

        y = np.where(eff, y, 0.0)
        prob = np.where(eff, prob, 0.0)
        act = np.where(eff, act, 0.0)
        y_parts.append(y)
        prob_parts.append(prob)
        act_parts.append(act)

    return FusedOutput(
        spec=spec,
        y=tuple(y_parts),
        activation=tuple(act_parts),
        gate_prob=tuple(prob_parts),
        effective=tuple(effective_masks),
        inv_rms=inv_rms,
        valid_count=valid_count,
    )
