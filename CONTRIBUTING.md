# 贡献与改动约定

## 运行入口

统一入口是 `./MServerSim`（`setup`、`sim`、`run` 等子命令），详见 `README.md`。环境要求见 `requirements.txt` 与 `setup.sh`。

## 提交前必须验证

1. 运行 README 中的三个公开案例（Quickstart、NCCL、超节点），对照公开案例基线核验结果。有预期的数值变化时，记录原因及影响。
2. 若改动了 `simulators/aiconfigurator/`，同步更新 `docs/third_party/provenance.csv` 与 `THIRD_PARTY_LICENSES.md`，并复跑 `python3 src/verify_provenance.py`。

## 数值口径红线

解析模型的输出是 **formula-only 估算上界**，不是校准过的硬件性能预测。不要引入任何额外校正或效率系数（不论来自实测反标定、公开硬件资料还是解析推导，换参数名包装同样不允许）。允许的改动仅限事实修正：官方标称峰值、精度格式标签、公式中漏掉的物理项、报告口径与文案；这类改动也需先说明并跑完整回归。

## 数据与许可

- 不要提交实测数据、客户/设备标识、本机路径、未公开的硬件定义或凭据。相关资产仅在本地保留，不进版本库。
- 新增源码、数据、配置文件须先确认权属及 MIT 发布授权，再由 `REUSE.toml` 映射 MIT。新增第三方内容须保留其版权与许可证，并更新映射和来源清单；`simulators/aiconfigurator/` 保持上游 Apache-2.0 版权与 SPDX 头，不要批量改写。
- 新增第三方组件或依赖范围变化时，同步更新 `THIRD_PARTY_LICENSES.md` 与 `docs/RELEASE.md#依赖范围与-sbom`；vendored 的 `ATTRIBUTIONS.md` 是上游原样内容，不能作为本仓库的依赖清单，也不要改写。

## 发布边界

发布内容按精确清单生成，不直接打包开发工作树；发布物料与校验方式见 `docs/RELEASE.md`。
