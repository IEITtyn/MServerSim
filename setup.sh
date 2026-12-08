#!/usr/bin/env bash
# MServerSim 一键环境初始化。
#
# 用户入口是 ./MServerSim setup；本脚本只作为它的实现，也可单独用 bash setup.sh 调用。
# 自动选择合格的 Python 3.11 / 3.12（64 位；Apple Silicon 上须为原生
# arm64；numpy 1.26.x 不为 3.13 提供预编译 wheel），创建 myenv 并安装依赖。
# 已有 myenv 若来自别的解释器、校验不通过，或显式要求 --fresh，会自动备份
# 后重建：旧环境只移动、不删除，避免误删用户放在里面的任何东西。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

FRESH=0
case "${1:-}" in
  "") ;;
  "--print-python") ;;
  "--fresh") FRESH=1 ;;
  *)
    echo "错误：setup.sh 不接受参数：$*" >&2
    exit 1
    ;;
esac

# 1. 选择合格解释器（3.11–3.12 / 64 位 / Apple Silicon 上原生 arm64），优先较新版本。
#    校验逻辑与 ./MServerSim 共用 src/bootstrap/python_guard.py。
#
#    command -v / which 只返回 PATH 中的第一个命中。Intel 版 Anaconda 常把
#    x86_64 解释器排在 /opt/homebrew/bin 之前，甚至留下名为 python3.12 却指向
#    3.10 的软链；只测第一个命中会把「已装好的 arm64」误判为「没有合格解释器」。
#    因此对同名的每个命中都跑一次守卫，取第一个通过的。
GUARD="$REPO_ROOT/src/bootstrap/python_guard.py"

PATH_DIRS=()
IFS=':' read -r -a PATH_DIRS <<< "$PATH"
# cron / CI / GUI 启动的 shell 可能完全不含 Homebrew 前缀，显式补上。
for extra in /opt/homebrew/bin /usr/local/bin; do
  if [[ -d "$extra" ]]; then
    PATH_DIRS+=("$extra")
  fi
done

PY=""
LAST_CAND=""
if [[ -n "${MSERVERSIM_PYTHON:-}" ]]; then
  # 与 ./MServerSim 共用同一个显式覆盖入口：完全不依赖 PATH，但仍必须通过守卫。
  if [[ ! -x "$MSERVERSIM_PYTHON" ]]; then
    echo "错误：MSERVERSIM_PYTHON 指向的解释器不可执行：$MSERVERSIM_PYTHON" >&2
    exit 1
  fi
  case "$MSERVERSIM_PYTHON" in
    "$REPO_ROOT"/myenv/*|"$REPO_ROOT"/.venv/*|"$REPO_ROOT"/venv/*|"$REPO_ROOT"/env/*)
      echo "错误：MSERVERSIM_PYTHON 指向仓库内的虚拟环境：$MSERVERSIM_PYTHON" >&2
      echo "venv 不能作为新 venv 的 base interpreter。推荐直接用 './MServerSim setup'（会自动清理该变量），" >&2
      echo "或在干净 shell 里执行 'unset MSERVERSIM_PYTHON && ./MServerSim setup'。" >&2
      exit 1
      ;;
  esac
  "$MSERVERSIM_PYTHON" "$GUARD" || exit 1
  PY="$MSERVERSIM_PYTHON"
else
  for cand in python3.12 python3.11; do
    for dir in "${PATH_DIRS[@]}"; do
      cand_path="$dir/$cand"
      [[ -x "$cand_path" ]] || continue
      LAST_CAND="$cand_path"
      if "$cand_path" "$GUARD" >/dev/null 2>&1; then
        PY="$cand_path"
        break 2
      fi
    done
  done
fi

if [[ -z "$PY" ]]; then
  echo "错误：未找到合格的 Python 3.11 / 3.12（64 位；Apple Silicon 上须为原生 arm64）。" >&2
  if [[ -n "$LAST_CAND" ]]; then
    echo "PATH 中有解释器，但全部未通过校验；最后一个是 $LAST_CAND：" >&2
    "$LAST_CAND" "$GUARD" >&2 || true
    echo "" >&2
    echo "常见原因是 Intel 版 Anaconda / Rosetta 的 x86_64 Python 排在前面，遮住了已安装的 arm64 版本。" >&2
    echo "先确认命令名实际解析到哪些文件：which -a python3.12" >&2
    echo "再任选一种方式（无需卸载 Anaconda）：" >&2
    echo "  PATH=/opt/homebrew/bin:\$PATH ./MServerSim setup" >&2
    echo "  MSERVERSIM_PYTHON=/opt/homebrew/bin/python3.12 ./MServerSim setup" >&2
  else
    echo "PATH 中没有任何 python3.12 / python3.11。请先安装，例如 'brew install python@3.12'。" >&2
  fi
  exit 1
fi

# 只报告会选用哪个解释器，便于排障；不创建环境、不安装依赖。
if [[ "${1:-}" == "--print-python" ]]; then
  echo "$PY"
  exit 0
fi

echo "使用 Python：$PY ($("$PY" -V 2>&1)，$("$PY" -c 'import platform; print(platform.machine())'))"

# 2. 创建虚拟环境（命名为 myenv，启动器 ./MServerSim 默认识别它）。
#    venv 的 bin/python 固定指向创建时的解释器；若已存在但来源不同，
#    重装依赖并不会改变它，反而会留下混合架构的 site-packages。因此遇到
#    来源不一致 / 校验不通过 / 显式 --fresh 时，把旧目录移开后重建。
VENV_DIR="$REPO_ROOT/myenv"
REBUILD=0
REBUILD_REASON=""
if (( FRESH )); then
  REBUILD=1
  REBUILD_REASON="--fresh：要求完全新建，不复用任何已装依赖"
elif [[ -x "$VENV_DIR/bin/python" ]]; then
  existing_base="$("$VENV_DIR/bin/python" -c 'import os,sys; print(os.path.realpath(sys._base_executable))' 2>/dev/null || true)"
  selected_base="$("$PY" -c 'import os,sys; print(os.path.realpath(sys._base_executable))')"
  if [[ "$existing_base" != "$selected_base" ]]; then
    REBUILD=1
    REBUILD_REASON="已有环境由 $existing_base 创建，与本次选择的解释器不同"
  elif ! "$VENV_DIR/bin/python" "$GUARD" >/dev/null 2>&1; then
    REBUILD=1
    REBUILD_REASON="已有环境未通过解释器校验"
  else
    echo "myenv 已存在且解释器一致，跳过创建（要完全重建请加 --fresh）。"
  fi
else
  REBUILD=1
  REBUILD_REASON="从零创建完整环境"
fi

if (( REBUILD )); then
  echo "准备环境：$REBUILD_REASON"
  # 只移动、不删除。myenv 可能是软链，-e 对悬空链接不可靠，需同时判断 -L。
  if [[ -e "$VENV_DIR" || -L "$VENV_DIR" ]]; then
    backup="${VENV_DIR}.backup-$(date +%Y%m%d-%H%M%S)-$$"
    mv "$VENV_DIR" "$backup"
    echo "旧环境已保留为 $(basename "$backup")（确认无用后可自行删除）。"
  fi
  "$PY" -m venv "$VENV_DIR"
fi

# 3. 校验第三方分发物 hash，再使用固定构建工具安装本地源码。
"$VENV_DIR/bin/python" -m pip install --only-binary=:all: --require-hashes -r constraints/build.lock
"$VENV_DIR/bin/python" -m pip install --only-binary=:all: --require-hashes -r constraints/runtime.lock
"$VENV_DIR/bin/python" -m pip install --no-deps --no-build-isolation -e ./simulators/aiconfigurator
"$VENV_DIR/bin/python" -m pip check

# 4. 构建期冒烟测试：确认编译扩展真的能加载。
#    x86_64 wheel 混进 arm64 环境、或 Mach-O 零填充段被新版 dyld 拒绝，往往
#    要到 import scipy 时才暴露；在这里提前失败，避免跑到案例阶段才发现。
echo "校验依赖可导入 ..."
if ! "$VENV_DIR/bin/python" -c '
import sys
assert sys.prefix != sys.base_prefix, "未在虚拟环境中运行"
import numpy, scipy, pandas, pyarrow, plotly, bokeh, yaml, networkx, matplotlib
from scipy.sparse.linalg import svds
print("  ok: numpy / scipy.sparse.linalg / pandas / pyarrow / plotly / bokeh / yaml / networkx / matplotlib")
'; then
  cat >&2 <<'EOF'
错误：依赖已安装但无法导入。常见原因是解释器与已编译 wheel 的架构不匹配
（Apple Silicon 上混入了 x86_64 wheel），或 Mach-O 零填充段被新版 dyld 拒绝。
请用 --fresh 完全重建，并可显式指定合格的解释器，例如：
  ./MServerSim setup --fresh
  MSERVERSIM_PYTHON=/opt/homebrew/bin/python3.12 ./MServerSim setup --fresh
EOF
  exit 1
fi

echo ""
echo "环境就绪。以后所有命令都以仓库根目录的 ./MServerSim 为唯一入口，例如："
echo "  ./MServerSim sim_projects/nccl/scripts/run_nccl_collective_simulations.py"
echo "  ./MServerSim build --run-id quickstart_demo --model-path Qwen/Qwen3-32B --system h200_sxm --tp-size 2"
echo ""
echo "手动跑裸命令或外部脚本：./MServerSim exec <命令>，或 ./MServerSim shell 进入已激活的交互式 shell。"
echo "不要直接用系统 python3：./MServerSim 已把该 venv 传导给所有子进程，不依赖 PATH 顺序。"
echo "如需完全重建（不复用任何已装依赖）：./MServerSim setup --fresh"
