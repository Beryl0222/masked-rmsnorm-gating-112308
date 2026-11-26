"""通道清单与数值约定。

业务定义全部来自交换资料（见 ``data/exchange.json`` 与 README）：

* ``parts`` 把全局通道拆给不同计算块，每个块只保存自己的紧凑二维表，
  不构造覆盖全批的展开掩膜张量；
* ``delivery`` 是逐行（逐格点）已到齐的分片编号；尚未到齐的分片里
  既没有有效也没有缺测状态，其通道不进入归一化、门控与校准；
* ``valid=false`` 是已到齐分片内的缺测通道：既不占 RMS 分母，也不会
  让值恰好为物理零的有效通道被当成缺测。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SENTINEL = np.int8(-128)
INT_MIN, INT_MAX = -127, 127
EXP_MIN, EXP_MAX = -16, 8


@dataclass(frozen=True)
class Part:
    """一个计算块：紧凑的本地通道表（不展开为全批掩膜）。"""

    id: str
    channels: tuple[int, ...]
    values: np.ndarray  # (rows, local_ch) float64
    valid: np.ndarray  # (rows, local_ch) bool

    @property
    def nrows(self) -> int:
        return self.values.shape[0]


class EncoderSpec:
    """一次编码批次的完整业务约定与分片到齐状态。"""

    def __init__(self, raw: dict, delivery: Sequence[Sequence[int]] | None = None):
        self.raw = raw
        self.epsilon: float = float(raw["epsilon"])
        self.channel_order: tuple[str, ...] = tuple(raw["channel_order"])
        self.n_channels = len(self.channel_order)
        self.scale = np.asarray(raw["scale"], dtype=np.float64)
        self.gate_scale = np.asarray(raw["gate_scale"], dtype=np.float64)
        self.gate_bias = np.asarray(raw["gate_bias"], dtype=np.float64)

        parts = []
        for p in raw["parts"]:
            values = np.asarray(p["values"], dtype=np.float64)
            valid = np.asarray(p["valid"], dtype=bool)
            if values.shape != valid.shape:
                raise ValueError(f"part {p['id']}: values/valid 形状不一致")
            parts.append(
                Part(str(p["id"]), tuple(int(c) for c in p["channels"]), values, valid)
            )
        if not parts:
            raise ValueError("至少需要一个计算块")
        self.parts: tuple[Part, ...] = tuple(parts)
        self.nrows = parts[0].nrows
        if any(pt.nrows != self.nrows for pt in parts):
            raise ValueError("各计算块行数不一致")

        # 全局通道 -> (part 下标, 块内下标)，同时检查通道清单的一致性
        self.channel_loc: dict[int, tuple[int, int]] = {}
        for pi, part in enumerate(self.parts):
            for li, ch in enumerate(part.channels):
                if not 0 <= ch < self.n_channels:
                    raise ValueError(f"part {part.id} 引用了越界通道 {ch}")
                if ch in self.channel_loc:
                    raise ValueError(f"通道 {ch} 被多个计算块重复声明")
                self.channel_loc[ch] = (pi, li)

        # 到齐状态：逐行的分片编号集合。默认全部到齐（资料里的完整批次）。
        if delivery is None:
            delivery = [list(range(len(self.parts))) for _ in range(self.nrows)]
        self.delivery: tuple[frozenset[int], ...] = tuple(
            frozenset(int(x) for x in row) for row in delivery
        )
        if len(self.delivery) != self.nrows:
            raise ValueError("delivery 行数与分片行数不一致")

        self.groups: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple((int(r), int(c)) for r, c in g) for g in raw["groups"]
        )
        self.tolerance = np.asarray(raw["tolerance"], dtype=np.float64)
        self.slot_budgets = tuple(int(b) for b in raw["slot_budgets"])
        self.group_priority = tuple(int(g) for g in raw["group_priority"])
        self.group_packs = tuple(
            tuple(int(g) for g in pack) for pack in raw["group_packs"]
        )
        self._validate_group_catalog()

    def _validate_group_catalog(self) -> None:
        if len(self.groups) != len(self.tolerance):
            raise ValueError("groups 与 tolerance 数量不一致")
        if len(self.group_priority) != len(self.groups):
            raise ValueError("group_priority 必须覆盖所有组")
        if sorted(self.group_priority) != list(range(len(self.groups))):
            raise ValueError("group_priority 必须是组编号的一个排列")
        for gi, group in enumerate(self.groups):
            for r, c in group:
                if not (0 <= r < self.nrows and 0 <= c < self.n_channels):
                    raise ValueError(f"组 {gi} 引用越界格点 ({r},{c})")
                if c not in self.channel_loc:
                    raise ValueError(f"组 {gi} 的通道 {c} 未在任何计算块中声明")

    # ---- 紧凑有效状态：只返回块内布尔列，永不构造全批展开掩膜 ----

    def cell_state(self, row: int, channel: int) -> str:
        """格点状态：``arrived_valid`` / ``arrived_missing`` / ``not_arrived``。"""
        pi, li = self.channel_loc[channel]
        if pi not in self.delivery[row]:
            return "not_arrived"
        return "arrived_valid" if self.parts[pi].valid[row, li] else "arrived_missing"

    def is_effective(self, row: int, channel: int) -> bool:
        """有效连续量：分片已到齐且未缺测（物理零也算有效）。"""
        return self.cell_state(row, channel) == "arrived_valid"

    def part_arrived_rows(self, part_index: int) -> np.ndarray:
        """该分片到齐的行（紧凑一维布尔，长度 nrows）。"""
        return np.fromiter(
            (part_index in d for d in self.delivery),
            dtype=bool,
            count=self.nrows,
        )

    def effective_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """全批有效 (行, 全局通道) 对，按通道清单顺序紧凑返回。"""
        rows: list[int] = []
        chans: list[int] = []
        for r in range(self.nrows):
            for c in range(self.n_channels):
                if self.is_effective(r, c):
                    rows.append(r)
                    chans.append(c)
        return np.asarray(rows, dtype=np.int64), np.asarray(chans, dtype=np.int64)

    def with_delivery(self, delivery: Sequence[Sequence[int]]) -> "EncoderSpec":
        """用新的到齐状态派生规格（缺片稍后补齐时使用，资料本身不变）。"""
        return EncoderSpec(self.raw, delivery=delivery)


def load_spec(
    path: str | Path, delivery: Sequence[Sequence[int]] | None = None
) -> EncoderSpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return EncoderSpec(raw, delivery=delivery)


def merge_delivery(
    base: Iterable[Iterable[int]], extra: Sequence[Sequence[int]] | None
) -> tuple[frozenset[int], ...]:
    """把迟到分片并入既有到齐状态。"""
    merged = [frozenset(int(x) for x in row) for row in base]
    if extra is None:
        return tuple(merged)
    if len(extra) != len(merged):
        raise ValueError("迟到分片 delivery 行数不匹配")
    return tuple(merged[r] | frozenset(int(x) for x in extra[r]) for r in range(len(merged)))
