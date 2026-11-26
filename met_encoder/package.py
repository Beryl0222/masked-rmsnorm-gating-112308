"""设备交接包：组优先级准入、共享保留槽、量化回执与缺片修订。

规则对应 README「数据约定」与任务要求：

* ``group_packs`` 的每个联动组集合对应一个设备交接请求，``slot_budgets``
  给出同一请求在不同设备余量（0/1/2 槽）下的包；
* 保留槽是**整个包内各组共享的额度**：按 ``group_priority`` 顺序分配，
  高优先级组未满足前不把名额花在低权重组上；额度不足以让已声明成组的
  消费者拿到完整结果时，明确拒交该组整数组包，并由后续合格组替代；
* 被多个请求采用的同一组以同一编码与旁表内容共享（同一次前向下编码按
  组缓存，逐字节断言一致），但各包独立计算自己的额度占用；
* 量化回执关联该编码实际使用的有效支持（有效单元、到齐状态、前向缩放与
  门控路径摘要）；缺片稍后补齐产生同包新修订，旧回执仍按其前向路径可读。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .forward import FusedOutput
from .quant import GroupPlan, QuantizedGroup, decode_group, encode_group, plan_group

if TYPE_CHECKING:
    from .spec import EncoderSpec


def _path_digest(spec: "EncoderSpec", output: FusedOutput) -> str:
    """前向缩放与门控路径的内容摘要（回执关联用，非安全用途）。"""
    payload = {
        "delivery": [sorted(int(x) for x in row) for row in spec.delivery],
        "scale": spec.scale.tolist(),
        "gate_scale": spec.gate_scale.tolist(),
        "gate_bias": spec.gate_bias.tolist(),
        "epsilon": spec.epsilon,
        "inv_rms": output.inv_rms.tolist(),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class GroupSupport:
    """一个组在某次前向中实际使用的有效支持。"""

    effective_cells: tuple[tuple[int, int], ...]
    missing_cells: tuple[tuple[int, int], ...]
    not_arrived_cells: tuple[tuple[int, int], ...]
    delivery: tuple[tuple[int, ...], ...]
    path_digest: str

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "effective": self.effective_cells,
                    "delivery": self.delivery,
                    "path": self.path_digest,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]


@dataclass
class QuantReceipt:
    revision_id: int
    request_index: int
    requested_groups: tuple[int, ...]
    budget: int
    admitted: tuple[int, ...]
    refused: tuple[int, ...]
    refusal_reasons: dict[int, str]
    plans: dict[int, GroupPlan]
    quantized: dict[int, QuantizedGroup]
    support: dict[int, GroupSupport]
    slots_used: int
    path_digest: str

    def groups(self) -> tuple[int, ...]:
        return self.admitted


@dataclass
class DevicePackage:
    """同一设备交接请求在多次缺片修订下的完整包历史。"""

    request_index: int
    requested_groups: tuple[int, ...]
    budget: int
    revisions: list[QuantReceipt] = field(default_factory=list)

    @property
    def current(self) -> QuantReceipt:
        if not self.revisions:
            raise ValueError("设备包尚无任何修订")
        return self.revisions[-1]

    def read(
        self,
        group_index: int,
        expected_support: Iterable[tuple[int, int]] | None = None,
        revision_id: int | None = None,
    ) -> dict:
        """消费者读取：默认读最新修订，也可按旧回执编号读历史路径。

        ``expected_support`` 给消费者本批次认定的有效 (行,通道) 集合，
        与回执支持不一致即拒绝读取，避免跨批次错配。
        """
        receipt = self.revisions[-1] if revision_id is None else next(
            (r for r in self.revisions if r.revision_id == revision_id), None
        )
        if receipt is None:
            raise KeyError(f"修订 {revision_id} 不存在")
        if group_index not in receipt.admitted:
            raise KeyError(
                f"组 {group_index} 在修订 {receipt.revision_id} 中被拒交，"
                f"原因: {receipt.refusal_reasons.get(group_index, '未知')}"
            )
        support = receipt.support[group_index]
        if expected_support is not None:
            expected = frozenset((int(r), int(c)) for r, c in expected_support)
            if expected != frozenset(support.effective_cells):
                raise ValueError(
                    "消费者有效支持与量化回执不匹配："
                    f"期望 {sorted(expected)}，回执 {list(support.effective_cells)}"
                )
        quant = receipt.quantized[group_index]
        values = decode_group(quant)
        return {
            "revision_id": receipt.revision_id,
            "group_index": group_index,
            "support_signature": support.signature(),
            "path_digest": receipt.path_digest,
            "signed_bytes": quant.signed_bytes.copy(),
            "unsigned_bytes": quant.unsigned_bytes,
            "exponent": quant.plan.exponent,
            "scale": quant.plan.scale,
            "side_table": dict(quant.side_table),
            "decoded": values,
            "effective_cells": list(support.effective_cells),
            "missing_cells": list(support.missing_cells),
        }


def _group_support(
    spec: "EncoderSpec", output: FusedOutput, group_index: int
) -> GroupSupport:
    effective: list[tuple[int, int]] = []
    missing: list[tuple[int, int]] = []
    not_arrived: list[tuple[int, int]] = []
    for r, c in spec.groups[group_index]:
        state = spec.cell_state(r, c)
        if state == "arrived_valid":
            effective.append((r, c))
        elif state == "arrived_missing":
            missing.append((r, c))
        else:
            not_arrived.append((r, c))
    return GroupSupport(
        effective_cells=tuple(effective),
        missing_cells=tuple(missing),
        not_arrived_cells=tuple(not_arrived),
        delivery=tuple(sorted(d) for d in spec.delivery),
        path_digest=_path_digest(spec, output),
    )


def _admit_by_priority(
    requested: tuple[int, ...],
    need_slots: dict[int, int],
    priority: tuple[int, ...],
    budget: int,
) -> tuple[list[int], list[int], dict[int, str]]:
    """按组优先级做共享槽位准入；被拒组给出明确原因，合格后续组替代。"""
    remaining = budget
    admitted: list[int] = []
    refused: list[int] = []
    reasons: dict[int, str] = {}
    ordered = sorted(requested, key=lambda g: priority.index(g))
    for g in ordered:
        need = need_slots[g]
        if need <= remaining:
            admitted.append(g)
            remaining -= need
        else:
            refused.append(g)
            reasons[g] = (
                f"组 {g} 需要 {need} 个浮点保留槽，超过设备额度 {budget}"
                f"（优先级准入后剩余 {remaining} 槽），拒交整数组包"
            )
    return admitted, refused, reasons


def build_revision(
    spec: "EncoderSpec",
    output: FusedOutput,
    *,
    package: DevicePackage | None = None,
    request_index: int | None = None,
    requested_groups: tuple[int, ...] | None = None,
    budget: int | None = None,
    encoding_cache: dict[int, QuantizedGroup] | None = None,
) -> tuple[DevicePackage, dict[int, QuantizedGroup]]:
    """在当前到齐状态下生成（或追加）一个设备包修订。

    ``encoding_cache`` 在同一前向的多个请求间共享，保证同一组编码与旁表
    逐字节一致；缺片补齐后调用方应换用新缓存（前向路径已变）。
    返回设备包与本修订使用的编码缓存，便于同次多个请求复用。
    """
    if package is None:
        if request_index is None or requested_groups is None or budget is None:
            raise ValueError("新建设备包必须给出 request_index/requested_groups/budget")
        package = DevicePackage(
            request_index=request_index,
            requested_groups=tuple(requested_groups),
            budget=budget,
        )
    if encoding_cache is None:
        encoding_cache = {}
    revision_id = len(package.revisions)

    # 先对请求涉及的每个组求最优方案（方案与额度无关，准入只决定取舍）
    plans: dict[int, GroupPlan] = {}
    need_slots: dict[int, int] = {}
    for g in package.requested_groups:
        plan = plan_group(output, g, float(spec.tolerance[g]))
        plans[g] = plan
        need_slots[g] = plan.slot_count

    admitted, refused, reasons = _admit_by_priority(
        package.requested_groups,
        need_slots,
        spec.group_priority,
        package.budget,
    )

    quantized: dict[int, QuantizedGroup] = {}
    support: dict[int, GroupSupport] = {}
    slots_used = 0
    for g in admitted:
        if g in encoding_cache:
            quant = encoding_cache[g]
            cached_plan = quant.plan
            # 共享额度的同组编码必须来自同一前向路径与同一最优方案
            if (
                cached_plan.exponent != plans[g].exponent
                or cached_plan.float_slots != plans[g].float_slots
                or cached_plan.values != plans[g].values
            ):
                raise AssertionError(f"组 {g} 在多个请求间编码方案不一致")
        else:
            quant = encode_group(plans[g])
            encoding_cache[g] = quant
        quantized[g] = quant
        support[g] = _group_support(spec, output, g)
        slots_used += plans[g].slot_count

    receipt = QuantReceipt(
        revision_id=revision_id,
        request_index=package.request_index,
        requested_groups=package.requested_groups,
        budget=package.budget,
        admitted=tuple(admitted),
        refused=tuple(refused),
        refusal_reasons=reasons,
        plans=plans,
        quantized=quantized,
        support=support,
        slots_used=slots_used,
        path_digest=_path_digest(spec, output),
    )
    package.revisions.append(receipt)
    return package, encoding_cache
