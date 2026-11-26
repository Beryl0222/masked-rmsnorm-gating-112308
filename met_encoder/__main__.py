"""可执行批次入口。

用法
----
完整批次（默认 delivery：所有分片全部到齐）::

    python -m met_encoder batch data/exchange.json --out out/

训练侧（合并同次调用的多个片区种子，回传原输入/缩放/门控梯度；
种子取自交换资料 ``seeds``）::

    python -m met_encoder train data/exchange.json

缺片补齐演示：第一批只有分片 0，第二批分片 1 补齐，同一设备包追加修订::

    python -m met_encoder complete data/exchange.json --out out/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .forward import fused_forward
from .io import write_package
from .package import DevicePackage, build_revision
from .spec import load_spec, merge_delivery
from .training import train_step


def _run_batch(spec, out_dir: Path) -> list[DevicePackage]:
    output = fused_forward(spec)
    packages: list[DevicePackage] = []
    # 同一前向下跨请求共享编码缓存：同组必须逐字节同编码、同旁表
    encoding_cache: dict = {}
    for request_index, requested in enumerate(spec.group_packs):
        for budget in spec.slot_budgets:
            package, encoding_cache = build_revision(
                spec,
                output,
                request_index=request_index,
                requested_groups=tuple(requested),
                budget=budget,
                encoding_cache=encoding_cache,
            )
            packages.append(package)
            if out_dir is not None:
                write_package(out_dir, package)
    return packages


def cmd_batch(args) -> int:
    spec = load_spec(args.manifest, delivery=_load_delivery(args.delivery))
    out_dir = Path(args.out) if args.out else None
    packages = _run_batch(spec, out_dir)
    summary = {
        "nrows": spec.nrows,
        "delivery": [sorted(d) for d in spec.delivery],
        "requests": [],
    }
    for package in packages:
        receipt = package.current
        summary["requests"].append(
            {
                "request_index": package.request_index,
                "budget": package.budget,
                "admitted": list(receipt.admitted),
                "refused": list(receipt.refused),
                "refusal_reasons": receipt.refusal_reasons,
                "slots_used": receipt.slots_used,
                "path_digest": receipt.path_digest,
            }
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_train(args) -> int:
    spec = load_spec(args.manifest, delivery=_load_delivery(args.delivery))
    raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = train_step(spec, raw["seeds"], strict_seeds=args.strict_seeds)
    payload = {
        "merged_seeds": [
            [int(r), int(c), float(v)]
            for r, c, v in zip(
                result.merged_seed_rows,
                result.merged_seed_channels,
                result.merged_seed_values,
            )
        ],
        "grad_inputs": [g.tolist() for g in result.grad_inputs],
        "grad_scale": result.grad_scale.tolist(),
        "grad_gate_scale": result.grad_gate_scale.tolist(),
        "grad_gate_bias": result.grad_gate_bias.tolist(),
        "activations": [a.tolist() for a in result.output.activation],
        "inv_rms": result.output.inv_rms.tolist(),
        "note": "仅连续 RMSNorm/门控路径求导；部署端饱和与舍入不产生训练梯度",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_complete(args) -> int:
    """缺片稍后补齐：同一设备包内字节与槽表按修订一起生效。"""
    out_dir = Path(args.out) if args.out else Path("out")
    raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    n_parts = len(raw["parts"])
    nrows = len(raw["parts"][0]["values"])

    # 修订 0：每行只有分片 0 到齐
    delivery_0 = [[0] for _ in range(nrows)]
    spec_0 = load_spec(args.manifest, delivery=delivery_0)
    out_0 = fused_forward(spec_0)
    packages: list[DevicePackage] = []
    cache_0: dict = {}
    for request_index, requested in enumerate(spec_0.group_packs):
        for budget in spec_0.slot_budgets:
            package, cache_0 = build_revision(
                spec_0,
                out_0,
                request_index=request_index,
                requested_groups=tuple(requested),
                budget=budget,
                encoding_cache=cache_0,
            )
            packages.append(package)

    # 修订 1：分片 1 补齐，统计量/比例/保留槽重新计算，旧修订保持可读
    delivery_1 = merge_delivery(spec_0.delivery, [[1] for _ in range(nrows)])
    spec_1 = load_spec(args.manifest, delivery=[sorted(d) for d in delivery_1])
    out_1 = fused_forward(spec_1)
    cache_1: dict = {}  # 前向路径已变，必须使用新缓存
    for package in packages:
        build_revision(
            spec_1,
            out_1,
            package=package,
            encoding_cache=cache_1,
        )
        write_package(out_dir, package)

    report = []
    for package in packages:
        report.append(
            {
                "request_index": package.request_index,
                "budget": package.budget,
                "revisions": [
                    {
                        "revision_id": r.revision_id,
                        "admitted": list(r.admitted),
                        "refused": list(r.refused),
                        "slots_used": r.slots_used,
                        "path_digest": r.path_digest,
                    }
                    for r in package.revisions
                ],
            }
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _load_delivery(path: str | None):
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="met_encoder", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_batch = sub.add_parser("batch", help="对新编码器批次执行融合前向与设备打包")
    p_batch.add_argument("manifest")
    p_batch.add_argument("--out", default=None, help="互操作字节与回执输出目录")
    p_batch.add_argument("--delivery", default=None, help="可选：自定义到齐状态 JSON")
    p_batch.set_defaults(func=cmd_batch)

    p_train = sub.add_parser("train", help="全精度前向 + 连续路径 VJP")
    p_train.add_argument("manifest")
    p_train.add_argument("--delivery", default=None)
    p_train.add_argument(
        "--strict-seeds",
        action="store_true",
        help="种子落在缺测/未到齐通道时硬拒收（默认跳过，因其无连续路径）",
    )
    p_train.set_defaults(func=cmd_train)

    p_complete = sub.add_parser("complete", help="缺片补齐的同包修订演示")
    p_complete.add_argument("manifest")
    p_complete.add_argument("--out", default=None)
    p_complete.set_defaults(func=cmd_complete)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
