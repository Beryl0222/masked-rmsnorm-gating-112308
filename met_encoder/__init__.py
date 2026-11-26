"""分片气象编码器：融合 RMSNorm + 门控 + 成组整数量化的可执行批次入口。

模块组成
--------
spec      : 读取通道清单与数值约定，维护分片到齐状态（delivery）
forward   : 跨计算块共享格点缩放的融合 RMSNorm/门控前向（连续路径）
quant     : 校准、2 的整数次幂比例搜索、浮点保留槽、哨兵编码
package   : 按组优先级做设备包准入、共享额度、缺片修订与量化回执
training  : 仅对连续路径求导的 VJP，稀疏种子合并
io        : 有符号/无符号互操作字节、旁表与回执落盘
cli       : ``python -m met_encoder {batch,train,complete}`` 入口
"""
from __future__ import annotations

from .spec import EncoderSpec, load_spec
from .forward import FusedOutput, fused_forward
from .quant import GroupPlan, QuantizedGroup, plan_group, encode_group, decode_group
from .package import DevicePackage, build_revision
from .training import train_step

__all__ = [
    "EncoderSpec",
    "load_spec",
    "FusedOutput",
    "fused_forward",
    "GroupPlan",
    "QuantizedGroup",
    "plan_group",
    "encode_group",
    "decode_group",
    "DevicePackage",
    "build_revision",
    "train_step",
]
