# 安全策略

## 报告漏洞

如仓库 Security 页面提供 “Report a vulnerability”，可通过该入口私下报告。也可发送邮件至维护者 429442672@qq.com。请私下提供受影响的文件、触发条件、预期行为与实际行为。

本仓库是研究性质的仿真代码，不提供托管服务；安全修复针对当前 `main` 分支。

## 已加固的链路

`compute_simulator: gem5` 的命令构造以 argv list 执行（`shell=False`），UID/GID 由 `os.getuid()` / `os.getgid()` 写入；输出目录名做字符白名单与 `resolve()` 边界校验；命令行参数做类型、控制字符与长度校验；失败日志脱敏 `--options` 内容。

## 已知边界（部署方责任）

案例 4 的 Gem5 算子在缓存未命中时需要 Docker、已构建的 gem5.opt 和 kernel。仅使用可信的工作负载配置。

默认镜像按 SHA-256 digest 固定，具体值见 `src/adapters/gem5_adapter.py`。默认拒绝工作负载覆盖镜像、配置脚本、kernel、额外 flags 和执行参数。受信任的本地实验需要这些覆盖时，可由操作者设置 `MSERVERSIM_GEM5_TRUSTED_OVERRIDES=1`。运行阶段使用当前用户的 Docker 权限，仓库只读挂载，仅本次算子输出目录可写。容器禁用网络、移除 Linux capabilities，并禁止获得新权限。

## 凭据与私有数据

仓库不应包含凭据、客户或设备标识。`.gitignore` 已覆盖常见环境文件与密钥格式；公开推送前请用专用 secret scanner 对最终 Git history 再扫一次。注意：secret scanner 无法覆盖服务端可能残留的不可达对象，转 public 前需另行处理。

## 本轮工程门禁

根级 `.github/workflows/release-checks.yml` 配置 REUSE 6.3.0、离线来源校验、数据台账及私有文件排除检查、Quickstart 冒烟验证和 Gitleaks 8.30.0 历史扫描，在 push 与 pull_request 触发。2026-11-18 候选提交的历史 CI 结果及证据索引见 `docs/RELEASE.md#验收摘要与历史证据`。后续提交的 CI 结果按对应运行核验。

Gem5 镜像引用已拒绝前导 `-` 和空白。失败异常省略进程 stdout/stderr，避免回显 workload 输入。镜像、config、kernel 与 flags 的批准集合仍需部署方按场景确认。

2026-11-18 原开发环境的 OSV 命中已逐条归类。更新后的 Python 3.12 验收环境实际扫描无命中，最低支持版本已提升到 Python 3.11，正式锁定文件已移除旧版 Pillow/Tornado 分支。查询范围见 `docs/RELEASE.md#依赖范围与-sbom`，原始记录归档索引见 `docs/RELEASE.md#验收摘要与历史证据`。

GitHub Actions 在 Ubuntu 上使用 Python 3.11 和 3.12 执行安装、快速案例和 OSV 依赖检查，并保存审计结果。macOS 的 Python 3.11 和 3.12 由维护者在本地验证。

本次发行仅支持正式 setup 安装并验收的默认 CLI。上游 aiconfigurator 的 webapp、service、dev extras 保留源码但尚未独立验收；其中声明的 Gradio 6.8.0 存在已知漏洞命中。启用这些可选功能前须单独升级、锁定、扫描和验收，详见 `docs/RELEASE.md#依赖范围与-sbom`。

## 临时依赖风险接受记录

2026-12-30 审查了 [Pillow 13.0.0 的 ImageMath 公告](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)。
当前仿真源码及所检查的 Matplotlib、Bokeh 绘图代码未发现调用受影响的 ImageMath 运算。
例外仅适用于本项目当前用途、该版本和该公告。审计仍保留原始命中记录并输出警告。
其他命中继续阻止合并。自 2027-01-29 00:00 UTC 起该例外自动失效。

若引入新的图像处理路径，需在合入前重新评估并撤销不再适用的例外。
修复版发布后应尽快更新锁文件、移除例外并重新运行依赖审计。
