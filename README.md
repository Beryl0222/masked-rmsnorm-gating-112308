# 分片气象编码器的融合 RMSNorm 与门控量化

编码器的输入通道、门控参数与设备交换格式。 仓库记录均为本地合成资料，不依赖外部数据服务。

## 数据约定

每片按 parts.channels 给全局通道。每行一个格点。归一为有效 x 除以 sqrt(mean(x²)+epsilon)，乘逐通道 scale 得 y。连续门控激活为 y * sigmoid(gate_scale * y + gate_bias)。失效通道既没有连续激活也不参加校准。尚未到齐的通道没有有效状态。

同一整数打包组中未使用浮点保留槽的有效值共用一个合法比例。设备比例为 2 的整数次幂，范围 2^-16 至 2^8。全零组用最小比例。int8 仅用 -127..127，最近偶数舍入。编码按给定组内序排列，缺测位使用 -128，两个格式分别为有符号字节和其二补码无符号字节，表示同一位型。浮点保留槽由旁表按组与槽内下标给实际浮点值，整数槽位写 0，旁表有值即优先读取。

组误差上限为反量化逐有效值的绝对误差上界。group_packs 每行是一个设备交接请求中的联动组集合。按 group_priority 顺序比较请求间是否完整交付，先满足前序，而后尽量保留更多合格组。被多个交接请求采用的同一组以同一编码和旁表内容共享额度。同一交付结果以浮点槽少、总绝对误差小、比例数值小、保留槽位编号字典序为先，slot_budgets 给出三种设备余量。所有已知组均可独立取连续浮点值。seeds 为行、通道、激活伴随。

## 读取与核对

在 Python 3.11 环境执行 `python -m pip install -r requirements.txt` 安装数值依赖。
`python -m unittest discover -s tests -v` 读取 `data/exchange.json` 并核对资料结构与关键输入关系。

## 融合算子入口（`met_encoder` 包）

实现位于 `met_encoder/`，仅依赖 numpy，全部在 float64 下逐位确定：

- `spec.load_spec`：读通道清单与数值约定；`delivery` 维护逐行分片到齐状态，
  未到齐通道没有有效状态，已到齐分片内 `valid=false` 为缺测；
- `forward.fused_forward`：跨计算块共享格点 RMS（有效连续量才进分母，物理零
  保留为有效），再做逐通道缩放与连续 sigmoid 门控；中间量只保留块内紧凑表与
  每行一个 `inv_rms` 标量，不构造整批展开掩膜、不保存无界前向中间量；
- `quant.plan_group / encode_group / decode_group`：2 的整数次幂比例
  （2^-16..2^8，全零组取最小比例）、最近偶数舍入、越界或超组误差上限的通道
  强制进浮点保留槽（整数位写 0，旁表存真实值）、缺测写哨兵 -128，并给出同型
  有符号 int8 / 二补码 uint8 字节；
- `package.build_revision`：按 `group_priority` 在包内共享 `slot_budgets`
  槽额，额度不足明确拒交该组并让后续合格组替代；同组跨请求共享逐字节一致的
  编码与旁表；回执携带有效支持签名与前向路径摘要；
- `training.train_step`：合并同次调用的多个稀疏种子，只对连续 RMSNorm/门控
  路径求导（解析梯度与有限差分一致），部署端饱和与舍入不产生训练梯度；
- `io`：字节、旁表（浮点以 hex 无损保存）与回执落盘，供外部互操作读取。

命令行入口：

```bash
# 新批次：融合前向 + 全部设备余量下的整数组包（被拒组会在回执中说明原因）
python -m met_encoder batch data/exchange.json --out out/
# 训练侧：全精度前向与 VJP，回传原输入/可学缩放/门控参数的梯度
python -m met_encoder train data/exchange.json
# 缺片补齐：同一设备包追加修订，字节与槽表在同包内一起生效，旧回执仍可读
python -m met_encoder complete data/exchange.json --out out/
```

缺片补齐后统计量、比例与保留槽全部重算；消费者读取时可用本批次有效支持集合
校验回执（`DevicePackage.read(..., expected_support=...)`），支持不匹配即拒读。

