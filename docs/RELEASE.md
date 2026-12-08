# 发布与追溯

## 发布前检查

1. 确定待发布提交和公开历史范围，保存 Git 文件清单及校验和。
2. 执行许可、来源、数据和完整待发布历史的凭据扫描，保留命令、版本、范围和结果。
3. 使用正式 setup 安装，运行公开案例，记录实际输入、simulation-config 和预期数值变化。
4. 更新适用提交的 SBOM、依赖扫描及验证摘要，核对已知后端限制。

```bash
git rev-parse HEAD
git ls-tree -r --full-tree HEAD
reuse lint
./MServerSim src/verify_provenance.py
./MServerSim src/verify_data_inventory.py
gitleaks git --redact
```

获批提交的 Git 树可作为发布清单。内部发布记录保存最终提交、文件清单 hash、授权索引和检查结论。公开案例包括 README 的 Quickstart、NCCL 和超节点，验证状态及限制见 [CURRENT_VALIDATION.md](CURRENT_VALIDATION.md)。

## 许可与来源入口

| 内容 | 位置 |
| --- | --- |
| 项目与第三方许可 | 根 LICENSE、LICENSES、THIRD_PARTY_LICENSES.md、REUSE.toml |
| Vendored 上游 commit、修改与逐文件来源 | [第三方来源说明](../THIRD_PARTY_LICENSES.md#aiconfigurator-provenance-and-modification-manifest)及 third_party/ 下的逐文件清单 |
| 项目数据授权、来源类型和文件 hash | [数据授权说明](#项目数据来源台账)及 inventory.csv |
| 依赖范围与机器可读 SBOM | [依赖与 SBOM](#依赖范围与-sbom) |
| 安全边界与报告方式 | [SECURITY.md](../SECURITY.md) |
| 历史验收和完整证据归档 | [历史验收与归档](#验收摘要与历史证据) |

## 授权与支持范围

项目方于 2026-11-18 确认数据经过内部测试核验并获准公开，同日确认项目自有代码及上游本地修改已核验权属，按现有 MIT／Apache-2.0 许可分工公开，第三方原有内容保留原许可。项目方保存确认记录；数据范围见下方逐文件台账。

首次发行支持正式 setup 安装的默认 CLI。上游可选 extras 的已知问题和独立验收范围见 SBOM，Gem5 部署及参数边界见 SECURITY。开发推送与最终发行审批分别管理。

## 依赖范围与 SBOM

正式安装支持 Python 3.11 / 3.12。运行依赖的精确版本在 `constraints/runtime.txt`，构建工具在 `constraints/build.txt`，对应 `.lock` 文件保存分发物 SHA-256。setup 使用 `--only-binary=:all: --require-hashes`，vendored editable 组件使用 `--no-deps --no-build-isolation`。

### 软件物料范围

| 范围 | 记录 |
| --- | --- |
| Python 验收环境 | [environment.cdx.json](release_checks/environment.cdx.json)，2026-11-18 macOS arm64 Python 3.12.9 快照，cyclonedx-bom 7.2.1 生成并校验 |
| Rust 锁文件 | [cargo-lock.cdx.json](release_checks/cargo-lock.cdx.json)，2026-12-07 的 55 组件清单，含开发及目标平台专用包 |
| Vendored 源码和数据 | [逐文件来源](third_party/provenance.csv)，组件许可见 [第三方声明](../THIRD_PARTY_LICENSES.md) |
| 项目数据 | [数据授权说明](#项目数据来源台账)及逐文件 hash |
| Gem5 kernel 与平台子模块 | 版权、许可证、gitlink 和上游 commit 见第三方声明；未初始化子模块内容及外部 Docker 镜像、gem5.opt 构建产物尚未扫描 |

两份 SBOM 均为带日期的历史快照。环境或锁文件变化后须重新生成，以适用提交及实际安装版本为准。

### 重建命令

在工具环境安装 `cyclonedx-bom==7.2.1` 后执行以下命令。

```bash
cyclonedx-py environment myenv/bin/python --output-reproducible --validate --of JSON -o docs/release_checks/environment.cdx.json
myenv/bin/python src/generate_cargo_sbom.py --lockfile simulators/aiconfigurator/Cargo.lock --output docs/release_checks/cargo-lock.cdx.json
myenv/bin/python -m pip check
myenv/bin/python src/scan_python_dependencies.py --python myenv/bin/python --output-dir .private/dependency-scan
```

### 漏洞查询与支持范围

2026-11-18 原 Python 3.10 环境查询了 108 个包，命中 12 个包、164 个公告 ID。正式安装的 Pillow、Tornado 和 setuptools 等已更新并锁定，macOS SciPy 使用经过导入验证的 1.16.3。此后候选提交的四组 Python 3.11/3.12 CI 环境各查询 34 个包，均无命中。Cargo 的 anyhow 1.0.102、rustix 1.1.4 分别更新至 1.0.103、1.1.6 后，54 个 registry 包查询无命中。2026-12-07 已将 serde_json 更新到 1.0.157，对应 RUSTSEC-2026-0649 和 RUSTSEC-2026-0650。查询结论适用于各自日期和版本范围。

首次发行支持默认 CLI。上游 webapp/service/dev extras 保留源码，启用前须单独升级、锁定、扫描和验收。历史精确直接版本查询中，Gradio 6.8.0 命中 GHSA-6655-8ph2-63j3、GHSA-7hp7-4p35-3cx2、GHSA-j36p-7w88-g82j，以及三个 PYSEC 公告 ID，可能含别名。其余版本区间及完整传递依赖尚未独立验收。

历史原始请求、响应、环境副本和失败日志的留存范围见 [原始证据归档](#原始证据归档)。各依赖继续适用自身许可证。

## 验收摘要与历史证据

当前开发版本的验证范围、结果和限制见 [CURRENT_VALIDATION.md](CURRENT_VALIDATION.md)。

### 2026-11-18 历史验收

| 范围 | 当时结果 |
| --- | --- |
| macOS arm64 Python 3.11 / 3.12 | 精确版本及 hash 安装通过，各 64 项模型测试、16 项安全和元数据测试通过 |
| Quickstart | serving、context、generation 回放与当时基线数值一致 |
| NCCL | 35 次回放、105 行耗时与当时参考文件一致 |
| 超节点 | 8 个场景完成回归验证 |
| GitHub CI | 提交 355ffbc595f9190a217487736d01099968480be7 的 6 个任务通过 |
| PyPI OSV 查询 | 上述提交的四组 CI 环境各查询 34 个包，无命中 |
| Cargo OSV 查询 | 54 个 registry 包更新后无命中；cargo test 编译通过，发现 0 项测试 |

历史 CI 运行见 [44254542577](https://github.com/tyn513/MServerSim/actions/runs/44254542577)。上述结果对应历史版本；后续模型、数据和依赖变化的验收按具体提交记录。

### 原始证据归档

2026-11-24 整理时，109 份原始文件已完整保存到内部归档，并逐文件核对 SHA-256。内容包括安装与失败日志、旧环境快照、OSV 请求与响应、案例命令及比较记录、源码 hash 清单，以及整理前的文档。

项目方留存原始证据；审核时可按验收日期、版本和文件 SHA-256 核对。

## 项目数据来源台账

发布方已书面确认下列数据经过内部测试核验，可按 MIT 许可公开。

| 确认摘要 | 内容 |
| --- | --- |
| 确认日期 | 2026-11-18 |
| 确认方式 | 发布方在本次项目整改沟通中的文字确认 |
| 适用范围 | `docs/data/inventory.csv` 当前保留的 12 个文件（原确认清单中的旧通信公式缓存已删除），以逐文件 SHA-256 对应版本为准 |
| 核验状态 | 发布方已核验并确认可以公开 |
| 发布许可证 | MIT，沿用项目既有许可映射 |

Gem5 硬件规格和历史 GEMM 耗时表仅内部保存。

旧通信时延表及Gem5案例中的副本已删除，不再作为当前数据物料列入台账。

`docs/data/inventory.csv` 按文件记录组别、路径、SHA-256、来源类型、方法、许可证、批准状态及本次确认引用。具体历史生成日期、原始采集记录和完整拟合链在本次沟通中未提供，相关字段保留现有信息状态。CSV 的采集类型使用 `internal_test_verified`，与发布方确认的内部核验事实对应。

精确 CSV 命中记录 `lookup_exact=true`，`source_type=internal_verified_table`，`synthetic=null`，并保守记录 `estimated=true`。拟合结果记录 `source_type=fitted`，公式结果记录 `source_type=formula`。这次整改保留已有数值。

已知生成入口包括 `simulators/Analytics/analytical_model.py` 和 `sim_projects/nccl/scripts/run_nccl_collective_simulations.py`。这些入口说明现有消费或生成方式。后续取得更具体的采集、生成或拟合材料时，可按文件 SHA-256 补充技术说明。

#### 2026-11-19 补充（REL-002）：Gem5 参考与运行缓存分离

针对 Gem5 GEMM 性能缓存的结果可追溯性问题，本次做如下工程整改（详见
`simulators/Gem5/cycle_sim/pre_result/README.md`）：

- **只读参考 vs 运行缓存**：`pre_result/GEMM` 为只读参考，adapter 只读、绝不改写；
  运行期新结果写入 `pre_result/.run_cache/`（已 gitignore），两者严格分离。
- **环境指纹**：缓存键由环境指纹（硬件/运行参数、Gem5 commit、镜像 digest、kernel
  源码哈希、统计口径）以及本地 gem5.opt 和 kernel 可执行文件的 SHA-256，再结合归一化算子参数 + 完整 docker 命令组成，替代原“仅按参数”
  的查表方式。
- **冲突检测**：同一缓存键出现差异显著的 `simSeconds`、或参考文件存在同参冲突时，
  adapter 抛错而非静默覆盖/删除。
- **并发保护**：每键 `fcntl.flock` 进程锁 + 线程分片锁 + 临时文件原子替换。
- **来源标记**：参考命中标记 `source_mode=gem5_reference` 且
  `reference_env_confirmed=False`；运行缓存命中标记 `source_mode=gem5_run_cache`；
  本次运行标记 `source_mode=gem5_simulation`。
