from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRE_RESULT_DIR = (
    _REPO_ROOT
    / "simulators"
    / "Gem5"
    / "cycle_sim"
    / "pre_result"
)
# 运行缓存目录：仅本次运行写入，gitignore，绝不改动可选的本地只读参考表。
_RUN_CACHE_DIR = _PRE_RESULT_DIR / ".run_cache"

# Gem5 路径（相对于仓库根目录）
_GEM5_BINARY = (
    "simulators/Gem5/cycle_sim/platform/"
    "build/VEGA_X86/gem5.opt"
)
_GEM5_CONFIG = (
    "simulators/Gem5/cycle_sim/platform/"
    "configs/example/apu_se.py"
)
_GEMM_BINARY = (
    "simulators/Gem5/cycle_sim/kernel/GEMM/bin/GEMM"
)

# Gem5 默认参数
_DEFAULT_GEM5_ARGS = [
    "-n", "3",
    "-u", "64",
    "--num-tccs", "1",
    "--num-dirs", "1",
    "--cpu-type=X86TimingSimpleCPU",
    "--WB_L2",
    "--mem-type=HBM_1000_4H_1x128",
    "--mem-size=1GB",
    "--vreg-file-size=16384",
    "--sreg-file-size=800",
]

# ---- 算子注册表 -----------------------------------------------------------
# 每个算子类名映射到其 kernel 二进制、gem5 配置和参数优先级列表。
# 新增算子时只需在这里追加一项即可，无需修改其他逻辑。
#
# 字段说明：
#   binary       - kernel 二进制文件路径（相对于仓库根目录）
#   config       - gem5 配置脚本路径（相对于仓库根目录），可选，默认用 _GEM5_CONFIG
#   param_keys   - 输出目录命名时的参数优先级列表，排在前面的参数先出现
#   option_fmt   - 可选：自定义 option 字符串格式化；不填则按 "-key value" 拼接
#   param_mapping - 上游 AIConfigurator 参数名 → kernel CLI 参数名的映射规则，
#                   支持从 params 和 runtime_kwargs 两个来源取值
# --------------------------------------------------------------------------
_OPERATOR_REGISTRY: dict[str, dict[str, Any]] = {
    "GEMM": {
        "binary": (
            "simulators/Gem5/cycle_sim/"
            "kernel/GEMM/bin/GEMM"
        ),
        "config": _GEM5_CONFIG,
        # 参数优先级：核心维度 M/N/K 在前，其余按需排列
        "param_keys": [
            "M", "N", "K", "block_size",
            #"transA", "transB", "alpha", "beta",
        ],
        # 上游参数 → kernel CLI 参数 映射规则
        # 每条规则: (目标键, 来源, 来源键, 可选变换函数)
        #   来源 = "params" | "runtime_kwargs"
        #   变换函数: None 表示直接取值; callable 则 apply
        "param_mapping": [
            # M 来自 runtime_kwargs["x"]，需要除以 scale_num_tokens
            ("M",     "runtime_kwargs", "x",              "_div_scale_num_tokens"),
            # N, K 来自 params（GEMM op 的 _n, _k 属性去掉下划线）
            ("N",     "params",         "n",              None),
            ("K",     "params",         "k",              None),
            # 其他参数可直接透传或从 runtime_kwargs 取
            ("block_size", "params",    "block_size",     None),
            #("transA",     "params",    "transA",         None),
            #("transB",     "params",    "transB",         None),
            #("alpha",      "params",    "alpha",          None),
            #("beta",       "params",    "beta",           None),
            #("quant_mode", "params",    "quant_mode",     None),
        ],
    },
    # 示例：新增 Conv2D 算子时只需追加一项
    # "Conv2D": {
    #     "binary": "MServerSim/.../conv2d/bin/conv2d",
    #     "config": _GEM5_CONFIG,
    #     "param_keys": ["H", "W", "C_in", "C_out", "kernel_size"],
    #     "param_mapping": [
    #         ("H",           "params", "h",           None),
    #         ("W",           "params", "w",           None),
    #         ("C_in",        "params", "c_in",        None),
    #         ("C_out",       "params", "c_out",       None),
    #         ("kernel_size", "params", "kernel_size", None),
    #     ],
    # },
}

# 未在注册表中匹配到的算子的默认配置
_DEFAULT_OPERATOR_CONFIG: dict[str, Any] = {
    "binary": _GEMM_BINARY,
    "config": _GEM5_CONFIG,
    "param_keys": [],
}

# Gem5 stat.txt 的 key-value 解析正则
_SIM_SECONDS_RE = re.compile(
    r"^simSeconds\s+(?P<value>[0-9.eE+\-]+)\s",
    re.MULTILINE,
)

# Docker 镜像（固定为不可变 digest，避免 tag 漂移影响复现）
_DOCKER_IMAGE = (
    "ghcr.io/gem5/gcn-gpu:v24-0@"
    "sha256:9c1c322bf4571a9f9d0b3f20c742ebf4b1e16e6193d7d5224ed97579923c2daf"
)

# ---- 性能结果缓存：只读参考 vs 运行缓存 ------------------------------------
# - 只读参考：_PRE_RESULT_DIR/<OP_CLASS>（随仓库提交，adapter 只读，绝不改写）。
#   参考数据未逐行记录环境指纹，命中仅视为“未确认环境的种子值”。
# - 运行缓存：_RUN_CACHE_DIR/<key[:2]>/<key>.json（gitignore），按环境指纹
#   写入，带进程锁 + 线程分片锁 + 原子替换 + 冲突检测。
# - 环境指纹覆盖：硬件/运行参数、Gem5 commit、镜像引用(及可选 digest)、
#   kernel 源码哈希、统计口径；精度/数据类型等算子参数进入 cache key。
_PERF_CACHE_SCHEMA = 2
_STAT_CALIBER = "simSeconds:second-statistics-block:v1"
_PERF_CACHE_STRIPES = [Lock() for _ in range(64)]
_GEM5_PLATFORM_SUBMODULE = "simulators/Gem5/cycle_sim/platform"

# ---- 命令构造安全边界 -----------------------------------------------------
# 输出目录名只允许文件名安全字符；命令行参数以 argv list 传递，shell 元字符
# 不再具有语义，只需拒绝非标量、控制字符与超长值。
_SAFE_DIR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MAX_DIR_NAME_CHARS = 200
_MAX_ARG_CHARS = 4096


def _validate_dir_name(name: object, *, label: str) -> str:
    """Reject path separators, parent refs and oversized output directory names."""
    if not isinstance(name, str):
        raise ValueError(f"{label} must be a string, got {type(name).__name__}")
    if (
        len(name) > _MAX_DIR_NAME_CHARS
        or ".." in name
        or not _SAFE_DIR_NAME_RE.fullmatch(name)
    ):
        raise ValueError(f"Unsafe {label} for Gem5 output directory: {name!r}")
    return name


def _validate_argv_value(value: object, *, label: str) -> str:
    """Coerce one argv element to str, rejecting non-scalars and control chars."""
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"{label} must be a scalar, got {type(value).__name__}")
    text = str(value)
    if len(text) > _MAX_ARG_CHARS or any(c in text for c in ("\x00", "\n", "\r")):
        raise ValueError(
            f"Unsafe {label}: control characters or length > {_MAX_ARG_CHARS}"
        )
    return text


@dataclass(frozen=True)
class Gem5SimulationRequest:
    """Gem5 单次仿真请求。

    由 ``workload_adapter.py`` 里的 ``_run_compute_simulator(...)`` 构造，
    再交给 ``run_gem5_simulation(...)`` 执行。
    """

    op_name: str
    op_class: str
    params: dict[str, Any]
    output_dir: Path
    docker_command: list[str]


# ============================================================================
# Gem5 适配层入口函数
# ============================================================================
# 调用关系：
# - ``workload_adapter.py`` 负责判断某个 compute 算子要不要走 Gem5
# - ``workload_adapter.py`` 调用 ``build_gem5_simulation_request(...)``
# - ``workload_adapter.py`` 再调用 ``run_gem5_simulation(...)``
#
# 这个文件本身只负责两件事：
# 1. 把 GEMM 算子参数展开成 Gem5 docker 命令
# 2. 执行 docker 命令（或从缓存读取）并整理成统一结果


# ---- 参数归一化变换函数 ------------------------------------------------
# 注册表中 param_mapping 的 transform 字段可引用这里定义的函数名。
# 每个函数签名为: (value, params, runtime_kwargs) -> transformed_value


def _div_scale_num_tokens(
    value: Any, params: dict[str, Any], runtime_kwargs: dict[str, Any]
) -> Any:
    """将 runtime_kwargs["x"] 除以 scale_num_tokens 得到 GEMM 的 M 维度。

    GEMM.query() 中: ``x //= self._scale_num_tokens``。
    因此传递给 kernel 的 M = x / scale_num_tokens。
    """
    scale_num_tokens = int(params.get("scale_num_tokens", 1))
    if scale_num_tokens <= 0:
        scale_num_tokens = 1
    try:
        return int(value) // scale_num_tokens
    except (TypeError, ValueError):
        return value


# 变换函数名 → 函数对象 的查找表
_TRANSFORM_FUNCTIONS: dict[str, Any] = {
    "_div_scale_num_tokens": _div_scale_num_tokens,
}


def _normalize_operator_params(
    *,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """将上游 AIConfigurator 参数映射为 kernel CLI 参数。

    上游参数来源：
    - ``params``: 由 ``_extract_op_params(op)`` 提取，来自 op 对象属性（去掉 ``_`` 前缀）。
      例如 GEMM op 的 ``_n`` → ``params["n"]``, ``_k`` → ``params["k"]``。
    - ``runtime_kwargs``: 运行时传入的动态参数，例如 ``x``（batch 维度）。

    映射规则由 ``_OPERATOR_REGISTRY[op_class].param_mapping`` 定义。
    每条规则 ``(target_key, source, source_key, transform)``：
    - 从 ``source``（``"params"`` 或 ``"runtime_kwargs"``）中取 ``source_key``
    - 若 ``transform`` 非空，调用对应变换函数
    - 结果写入 ``normalized[target_key]``

    Returns:
        归一化后的参数字典，key 为 kernel CLI 参数名（大写 M/N/K 等）。
    """
    op_config = _get_operator_config(op_class)
    mapping = op_config.get("param_mapping")

    # 无映射规则时，直接把 params 中已有的 key 透传（兼容旧行为）
    if not mapping:
        normalized = dict(params)
        # 也尝试从 runtime_kwargs 补充
        for rk in ("x", "block_size"):
            if rk in runtime_kwargs and rk not in normalized:
                normalized[rk] = runtime_kwargs[rk]
        return normalized

    normalized: dict[str, Any] = {}
    # 记录哪些来源键已被映射（避免 fallback 时重复添加）
    mapped_source_keys: set[str] = set()

    for rule in mapping:
        target_key, source, source_key, transform_name = rule

        # 从指定来源取值
        if source == "params":
            source_dict = params
        elif source == "runtime_kwargs":
            source_dict = runtime_kwargs
        else:
            continue

        if source_key not in source_dict:
            continue

        mapped_source_keys.add(source_key)
        value = source_dict[source_key]

        # 应用变换函数
        if transform_name is not None:
            transform_fn = _TRANSFORM_FUNCTIONS.get(transform_name)
            if transform_fn is not None:
                value = transform_fn(value, params, runtime_kwargs)

        normalized[target_key] = value

    # 兜底：把 params 和 runtime_kwargs 中未被映射覆盖的 key 也带上
    # （避免丢失 quant_mode、scale_factor 等辅助参数）
    #for key, value in params.items():
    #    if key not in normalized and key not in mapped_source_keys:
    #        normalized[key] = value
    #for key, value in runtime_kwargs.items():
    #    if key not in normalized and key not in mapped_source_keys:
    #        normalized[key] = value

    return normalized


def build_gem5_simulation_request(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> Gem5SimulationRequest:
    """把上层算子参数构造成 Gem5 仿真请求对象。

    被 ``workload_adapter.py`` 调用。处理流程：
    1. 通过 ``_normalize_operator_params`` 将上游 AIConfigurator 参数名
       映射为 kernel CLI 参数名（例如 GEMM: ``n→N``, ``k→K``, ``x→M``）
    2. 按 算子名_归一化参数列表 构造输出目录路径
    3. 构建完整的 docker 命令行
    """
    runtime_kwargs = dict(runtime_kwargs or {})

    # ---- 参数归一化：上游参数 → kernel CLI 参数 ----
    normalized_params = _normalize_operator_params(
        op_class=op_class,
        params=params,
        runtime_kwargs=runtime_kwargs,
    )

    output_dir_name = _build_output_dir_name(
        op_name=op_name, op_class=op_class, params=normalized_params
    )
    output_dir = (_PRE_RESULT_DIR / output_dir_name).resolve()
    pre_result_root = _PRE_RESULT_DIR.resolve()
    if not output_dir.is_relative_to(pre_result_root):
        raise ValueError(
            f"Gem5 output directory escapes {pre_result_root}: {output_dir}"
        )

    docker_command = _build_docker_command(
        op_name=op_name,
        op_class=op_class,
        params=normalized_params,
        output_dir=output_dir,
        runtime_kwargs=runtime_kwargs,
    )

    return Gem5SimulationRequest(
        op_name=op_name,
        op_class=op_class,
        params=dict(normalized_params),
        output_dir=output_dir,
        docker_command=docker_command,
    )


def run_gem5_simulation(request: Gem5SimulationRequest) -> dict[str, Any]:
    """执行一次 Gem5 仿真（或从缓存读取已有结果）。

    被 ``workload_adapter.py`` 调用。执行流程：
    1. 优先查结果缓存：
       - 运行缓存（环境指纹完全匹配，``_RUN_CACHE_DIR``）优先；
       - 否则回退到只读参考文件（仅按参数匹配，环境未确认，标记
         ``reference_env_confirmed=False``）。
    2. 缓存未命中时执行 docker 命令运行 Gem5 仿真
    3. 仿真结束后从 ``stat.txt`` 第二个统计块解析 ``simSeconds``
    4. 将结果写入运行缓存（绝不改写可选的本地只读参考表）
    5. 返回统一格式：``{"duration_ms": float, "details": {...}}``
    """

    # --- 缓存命中 ---
    hit = _lookup_op_perf_cache(request)
    if hit is not None:
        details: dict[str, Any] = {
            "source_mode": hit.source,
            "output_dir": str(request.output_dir),
            "sim_seconds": hit.sim_seconds,
            "cache_key": hit.cache_key,
            "env_fingerprint": hit.env_fingerprint,
        }
        if hit.source == "gem5_reference":
            details["reference_env_confirmed"] = False
        return {"duration_ms": hit.sim_seconds * 1000.0, "details": details}

    # --- 缓存未命中：执行 Gem5 仿真 ---
    stat_path = request.output_dir / "stats.txt"
    request.output_dir.mkdir(parents=True, exist_ok=True)
    _run_docker_command(request.docker_command, cwd=_REPO_ROOT)

    if not stat_path.exists():
        raise RuntimeError(
            f"Gem5 simulation completed but stat.txt was not found at: {stat_path}"
        )

    sim_seconds = _parse_sim_seconds(stat_path)
    if sim_seconds is None:
        raise RuntimeError(
            f"Failed to parse simSeconds from stat.txt: {stat_path}"
        )

    write_meta = _store_op_perf_record(request, sim_seconds)

    return {
        "duration_ms": sim_seconds * 1000.0,
        "details": {
            "source_mode": "gem5_simulation",
            "output_dir": str(request.output_dir),
            "sim_seconds": sim_seconds,
            "cache_key": write_meta["cache_key"],
            "env_fingerprint": write_meta["env_fingerprint"],
            "cache_write": write_meta,
        },
    }


# ============================================================================
# 内部 helper 函数
# ============================================================================


def _build_output_dir_name(
    *, op_name: str, op_class: str, params: dict[str, Any]
) -> str:
    """按 算子名称_参数列表 方式构造输出目录名。

    参数优先级由算子注册表 ``_OPERATOR_REGISTRY`` 中对应算子的
    ``param_keys`` 决定；未注册的算子按参数字典序排列。
    例如：``GEMM_M1024_N512_K256_dtypeFP16.log``
    """
    op_config = _get_operator_config(op_class)
    priority_keys = list(op_config.get("param_keys") or [])

    param_parts: list[str] = []

    # 优先输出注册表中声明的核心参数
    for key in priority_keys:
        if key in params:
            param_parts.append(f"{key}{params[key]}")

    # 其余参数按排序后的键名追加
    other_keys = sorted(k for k in params if k not in priority_keys)
    for key in other_keys:
        param_parts.append(f"{key}{params[key]}")

    suffix = "_".join(param_parts)
    name = f"{op_name}_{suffix}" if suffix else op_name
    return _validate_dir_name(name, label="output directory name")


def _get_operator_config(op_class: str) -> dict[str, Any]:
    """根据算子类名查找对应的算子配置。

    先在 ``_OPERATOR_REGISTRY`` 中精确匹配；未匹配到时回退到
    ``_DEFAULT_OPERATOR_CONFIG``。
    """
    if op_class in _OPERATOR_REGISTRY:
        return _OPERATOR_REGISTRY[op_class]
    # 也尝试大小写不敏感匹配
    for key, cfg in _OPERATOR_REGISTRY.items():
        if key.lower() == op_class.lower():
            return cfg
    return _DEFAULT_OPERATOR_CONFIG


def _build_operator_option_string(
    op_class: str, params: dict[str, Any]
) -> str:
    """将算子参数字典构造成命令行选项字符串。

    默认格式：``-M 1024 -N 512 -K 256``。
    可由 ``runtime_kwargs["gemm_option"]`` 覆盖。
    算子注册表中可配置 ``option_fmt`` 指定自定义格式化方式。
    """
    op_config = _get_operator_config(op_class)
    option_fmt = op_config.get("option_fmt")

    # 支持自定义格式化函数（注册表中配置的是函数名字符串）
    if option_fmt is not None:
        return _format_option_with(params, option_fmt)

    # 默认：按 key-value 拼接
    parts: list[str] = []
    for key, value in params.items():
        parts.append(f"-{key} {value}")
    return " ".join(parts)


def _format_option_with(
    params: dict[str, Any], option_fmt: str
) -> str:
    """按指定格式模板构造 option 字符串。

    支持的模板变量：
    - ``{key}``  直接替换为 ``params[key]`` 的值
    - ``{key:flag}``  输出为 ``-flag value`` 形式

    例如 ``option_fmt="{M:m} {N:n} {K:k}"`` 会产生 ``-m 1024 -n 512 -k 256``。
    """
    import re as _re

    def _replace(match: _re.Match[str]) -> str:
        expr = match.group(1)
        if ":" in expr:
            key, flag = expr.split(":", 1)
            value = params.get(key)
            if value is not None:
                return f"-{flag} {value}"
            return ""
        else:
            value = params.get(expr)
            return str(value) if value is not None else ""

    return _re.sub(r"\{([^}]+)\}", _replace, option_fmt)


def _build_gemm_option_string(params: dict[str, Any]) -> str:
    """(兼容别名) 将 GEMM 参数字典构造成命令行选项字符串。"""
    return _build_operator_option_string("GEMM", params)


def _build_docker_command(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    output_dir: Path,
    runtime_kwargs: dict[str, Any],
) -> list[str]:
    """构建完整的 Gem5 docker 命令行（argv list，不经过 shell）。

    根据算子类名从 ``_OPERATOR_REGISTRY`` 查找对应的 kernel 二进制和
    gem5 配置脚本；未注册算子使用默认回退。所有来自配置的值都先经过
    ``_validate_argv_value``，每个参数作为独立 argv 项传递。

    命令模板：
    ``docker run -u <uid>:<gid> --volume <repo>:<repo> -w <repo>
    ghcr.io/gem5/gcn-gpu:v24-0 <gem5.opt> --outdir=<outdir> <config>
    <gem5_args> -c <kernel_binary> --options=<params>``
    """
    op_config = _get_operator_config(op_class)

    # 支持通过 runtime_kwargs 覆盖默认参数
    override_keys = {"gem5_args", "gemm_option", "gem5_docker_image",
                     "gem5_kernel_binary", "gem5_config"}
    overrides = override_keys.intersection(runtime_kwargs)
    if overrides and os.environ.get("MSERVERSIM_GEM5_TRUSTED_OVERRIDES") != "1":
        raise ValueError("Gem5 execution overrides require explicit local opt-in: "
                         + ", ".join(sorted(overrides)))

    raw_gem5_args = runtime_kwargs.get("gem5_args", _DEFAULT_GEM5_ARGS)
    if not isinstance(raw_gem5_args, (list, tuple)):
        raise ValueError("gem5_args must be a list or tuple")
    gem5_args = [
        _validate_argv_value(arg, label="gem5_args element")
        for arg in raw_gem5_args
    ]
    gemm_option = _validate_argv_value(
        runtime_kwargs.get("gemm_option")
        or _build_operator_option_string(op_class, params),
        label="gemm_option",
    )
    docker_image = _validate_argv_value(
        runtime_kwargs.get("gem5_docker_image", _DOCKER_IMAGE),
        label="Docker image",
    )

    if docker_image.startswith("-") or any(char.isspace() for char in docker_image):
        raise ValueError("Docker image must be a non-option image reference without whitespace")

    # 算子对应的 kernel 二进制和 gem5 配置
    kernel_binary = _validate_argv_value(
        runtime_kwargs.get("gem5_kernel_binary") or op_config["binary"],
        label="kernel binary",
    )
    gem5_config = _validate_argv_value(
        runtime_kwargs.get("gem5_config") or op_config.get("config", _GEM5_CONFIG),
        label="gem5 config",
    )

    # 计算 --outdir 的相对路径（docker 容器内使用）
    outdir_rel = str(output_dir.relative_to(_REPO_ROOT))

    cmd = [
        "docker", "run", "--rm", "--network=none", "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "--volume",
        f"{_REPO_ROOT}:{_REPO_ROOT}:ro",
        "--volume", f"{output_dir}:{output_dir}:rw",
        "-w",
        str(_REPO_ROOT),
        docker_image,
        _GEM5_BINARY,
        f"--outdir={outdir_rel}",
        gem5_config,
    ]
    cmd.extend(gem5_args)
    cmd.extend(["-c", kernel_binary])
    # argv 模式下不经过 shell，选项值不需要（也不能）再包一层双引号。
    cmd.append(f"--options={gemm_option}")

    return cmd


def _run_docker_command(cmd_parts: list[str], cwd: Path) -> None:
    """以 argv list 执行 docker 命令（不使用 shell）。

    UID/GID 在命令构造阶段由 ``os.getuid()`` / ``os.getgid()`` 写入，不再
    依赖 shell 变量展开；每个参数都是独立 argv 项，shell 元字符不会被解释。
    超时默认 36000 秒，可通过环境变量 ``GEM5_TIMEOUT_SEC`` 覆盖。失败信息
    会脱敏 ``--options`` 内容，避免把算子参数完整回显到日志。
    """
    timeout = int(os.environ.get("GEM5_TIMEOUT_SEC", "36000"))

    result = subprocess.run(
        cmd_parts,
        shell=False,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        redacted = [
            "--options=<redacted>" if part.startswith("--options=") else part
            for part in cmd_parts
        ]
        raise RuntimeError(
            f"Gem5 docker command failed with exit code {result.returncode}.\n"
            f"Command: {shlex.join(redacted)}\n"
            "Captured process output omitted because it may contain workload inputs."
        )


def _validated_seconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        seconds = float(value)
    except (OverflowError, ValueError):
        return None
    if seconds < 0 or not math.isfinite(seconds * 1000.0):
        return None
    return seconds


def _parse_sim_seconds(stat_path: Path) -> float | None:
    """从 Gem5 的 ``stat.txt`` 第二个统计块中解析 ``simSeconds`` 值。

    Gem5 的 ``stats.txt`` 可能包含多个统计块（由
    ``Begin Simulation Statistics`` 分隔），有效数据位于第二个块。
    若只有一个统计块则退化为从全文匹配。

    ``stat.txt`` 格式示例::

        ---------- Begin Simulation Statistics ----------
        simSeconds                      0.000001    # ...
        ...
        ---------- End Simulation Statistics ----------
        ---------- Begin Simulation Statistics ----------
        simSeconds                      0.000035    # Number of seconds simulated
        ...
        ---------- End Simulation Statistics ----------

    Returns:
        ``simSeconds`` 的浮点值，若未找到则返回 ``None``。
    """
    try:
        text = stat_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    blocks = text.split("---------- Begin Simulation Statistics ----------")
    # blocks[0]: 第一个分隔符之前的内容（通常为空或 preamble）
    # blocks[1]: 第一个统计块
    # blocks[2]: 第二个统计块（有效数据）
    if len(blocks) >= 3:
        match = _SIM_SECONDS_RE.search(blocks[2])
    else:
        # 兜底：只有一个统计块时退化为从全文匹配
        match = _SIM_SECONDS_RE.search(text)

    if not match:
        return None

    return _validated_seconds(match.group("value"))


def _resolve_cache_file(op_class: str) -> Path:
    """Compute the cache file path for *op_class* and verify it is safe.

    Applies the same filename validation as output directories (no path
    separators, no ``..`` traversal, no shell metacharacters), then resolves
    the final path and checks that it remains inside ``_PRE_RESULT_DIR``.
    Symlinks pointing outside the cache root are also rejected.
    """
    safe_name = _validate_dir_name(op_class, label="cache file name")
    safe_name = safe_name.upper()
    cache_root = _PRE_RESULT_DIR.resolve()
    record_file = (cache_root / safe_name).resolve()
    if not record_file.is_relative_to(cache_root):
        raise ValueError(
            f"Cache file path escapes {_PRE_RESULT_DIR}: {record_file}"
        )
    # Reject symlinks that point outside the cache root
    if record_file.is_symlink():
        target = record_file.resolve()
        if not target.is_relative_to(cache_root):
            raise ValueError(
                f"Cache file symlink target escapes {_PRE_RESULT_DIR}: {target}"
            )
    return record_file


@dataclass(frozen=True)
class _PerfCacheHit:
    """A resolved simSeconds value together with its provenance."""

    sim_seconds: float
    source: str  # "gem5_run_cache" | "gem5_reference"
    cache_key: str
    env_fingerprint: str


def _canonical_json(obj: Any) -> str:
    """Deterministic JSON serialization (sorted keys, compact separators)."""
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def _canonical_params(params: dict[str, Any]) -> dict[str, str]:
    """Stringify and sort params so cache keys are order-independent."""
    return {
        str(k): str(v)
        for k, v in sorted(params.items(), key=lambda kv: str(kv[0]))
    }


def _gem5_submodule_commit() -> str:
    """Return the pinned gem5 platform submodule commit (gitlink), or ""."""
    try:
        result = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "ls-tree", "HEAD", _GEM5_PLATFORM_SUBMODULE],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode != 0:
        return ""
    # Output: "<mode> commit <sha>\t<path>"
    parts = result.stdout.split()
    if len(parts) >= 3 and parts[1] == "commit":
        return parts[2]
    return ""


@lru_cache(maxsize=1)
def _gem5_env_fingerprint() -> str:
    """SHA-256 of the Gem5 runtime environment that ``simSeconds`` depends on.

    Covers the dimensions previously missing from the params-only key:
    - 硬件/运行配置：默认 gem5 参数（被 ``gem5_args`` 覆盖时，覆盖值进入 cache key）
    - Gem5 commit：platform 子模块 gitlink
    - 镜像：镜像引用 + 可选 digest（``GEM5_IMAGE_DIGEST`` 环境变量，若固定）
    - kernel 源码哈希：决定编译产物
    - 统计口径：如何解析 ``simSeconds``（``_STAT_CALIBER``）
    """
    digest = hashlib.sha256()
    digest.update(b"gem5-perf-env-v1")
    digest.update(_DOCKER_IMAGE.encode("utf-8"))
    image_digest = os.environ.get("GEM5_IMAGE_DIGEST", "").strip()
    if image_digest:
        digest.update(image_digest.encode("utf-8"))
    digest.update(_GEM5_BINARY.encode("utf-8"))
    digest.update(_GEM5_CONFIG.encode("utf-8"))
    digest.update(_canonical_json(_DEFAULT_GEM5_ARGS).encode("utf-8"))
    digest.update(_STAT_CALIBER.encode("utf-8"))
    commit = _gem5_submodule_commit()
    if commit:
        digest.update(commit.encode("utf-8"))
    kernel_dir = _REPO_ROOT / "simulators" / "Gem5" / "cycle_sim" / "kernel"
    for path in sorted(kernel_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in (".cpp", ".h", ".hpp", ".c", ".cc", ".cu") or (
            path.name in ("Makefile", "Makefile.default")
        ):
            digest.update(str(path.relative_to(_REPO_ROOT)).encode("utf-8"))
            try:
                digest.update(path.read_bytes())
            except OSError:
                pass
    return digest.hexdigest()


@lru_cache(maxsize=32)
def _artifact_hash(path: Path, identity: tuple[int, ...]) -> str:
    # File identity is part of the memoization key so rebuilt files are rehashed.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _artifact_identity(filename: str) -> str | None:
    path = _REPO_ROOT / filename
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _artifact_hash(path, (stat.st_dev, stat.st_ino, stat.st_size,
                                 stat.st_mtime_ns, stat.st_ctime_ns))


def _gem5_cache_key(request: Gem5SimulationRequest) -> str:
    """Environment-aware, canonical cache key for one Gem5 run.

    Combines the environment fingerprint with the *effective* run
    configuration (the full docker command encodes image tag, gem5 binary,
    config, args, kernel binary path and options) and the normalized params.
    Any change to hardware config, Gem5 commit, image digest, kernel content,
    precision/dtype params or the statistical caliber produces a different key.
    """
    _validate_dir_name(request.op_class, label="cache op_class")
    payload: dict[str, Any] = {
        "schema": _PERF_CACHE_SCHEMA,
        "env": _gem5_env_fingerprint(),
        "op_class": request.op_class,
        "params": _canonical_params(request.params),
        "command": list(request.docker_command),
        "binaries": [_artifact_identity(_GEM5_BINARY),
                     _artifact_identity(request.docker_command[-2])],
    }
    canonical = _canonical_json(payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run_cache_entry_path(key: str) -> Path:
    """Runtime-cache entry path, sharded by the first two key hex chars."""
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"Invalid cache key: {key!r}")
    return _RUN_CACHE_DIR / key[:2] / (key + ".json")


def _reference_file(op_class: str) -> Path:
    """Read-only reference file path (validated); never written by the adapter."""
    return _resolve_cache_file(op_class)


def _load_reference(op_class: str) -> dict[str, float]:
    """Parse the read-only reference file into a param-key -> simSeconds map.

    Detects conflicting rows (same parameters, different simSeconds) and raises
    instead of silently picking one value, so a manual delete can never mask an
    unresolved conflict.
    """
    record_file = _reference_file(op_class)
    if not record_file.exists():
        return {}
    try:
        lines = record_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}

    table: dict[str, float] = {}
    conflicts: list[str] = []
    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = dict(
            item.split("=", 1) for item in line.split("\t") if "=" in item
        )
        if not parts or "simSeconds" not in parts:
            continue
        record_params = {k: v for k, v in parts.items() if k != "simSeconds"}
        param_key = _canonical_json(_canonical_params(record_params))
        value = _validated_seconds(parts["simSeconds"])
        if value is None:
            raise ValueError(f"Invalid simSeconds in {record_file.name} at line {lineno}")
        if (
            param_key in table
            and not math.isclose(
                table[param_key], value, rel_tol=1e-6, abs_tol=1e-12
            )
        ):
            conflicts.append(
                f"{record_file.name}:{lineno} params={record_params} -> "
                f"simSeconds={table[param_key]} vs {value}"
            )
        table[param_key] = value

    if conflicts:
        raise RuntimeError(
            "Gem5 reference cache contains conflicting values for the same "
            "parameters; resolve them explicitly (with provenance) rather than "
            "deleting one side: " + "; ".join(conflicts)
        )
    return table


def _lookup_reference(op_class: str, params: dict[str, Any]) -> float | None:
    """Look up a value in the read-only reference file (params-only match).

    The reference file does not record an environment fingerprint, so a hit is
    only a seed from an *unconfirmed* environment; callers must label it
    ``reference_env_confirmed=False``.
    """
    table = _load_reference(op_class)
    param_key = _canonical_json(_canonical_params(params))
    return table.get(param_key)


def _read_run_cache_entry(path: Path, key: str) -> float | None:
    """Read and validate a runtime-cache entry; corrupt/mismatched -> miss."""
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(entry, dict):
        return None
    if entry.get("schema") != _PERF_CACHE_SCHEMA or entry.get("cache_key") != key:
        return None
    value = entry.get("sim_seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return _validated_seconds(value)


def _lookup_op_perf_cache(request: Gem5SimulationRequest) -> _PerfCacheHit | None:
    """Resolve a cached simSeconds for *request*.

    Prefers the env-matched runtime cache (``.run_cache``), then falls back to
    the read-only reference seed (params-only, environment unconfirmed).
    """
    key = _gem5_cache_key(request)
    env = _gem5_env_fingerprint()
    path = _run_cache_entry_path(key)
    value = _read_run_cache_entry(path, key)
    if value is not None:
        return _PerfCacheHit(
            sim_seconds=value,
            source="gem5_run_cache",
            cache_key=key,
            env_fingerprint=env,
        )

    ref_value = _lookup_reference(request.op_class, request.params)
    if ref_value is not None:
        return _PerfCacheHit(
            sim_seconds=ref_value,
            source="gem5_reference",
            cache_key=key,
            env_fingerprint=env,
        )
    return None


def _store_op_perf_record(
    request: Gem5SimulationRequest, sim_seconds: float
) -> dict[str, Any]:
    """Store a computed simSeconds into the *ignored* runtime cache.

    Never writes to the tracked reference file. Uses a per-key process lock
    (``fcntl.flock``) plus bounded thread stripes and an atomic tmp+rename, and
    raises on a conflicting value for the same key (same env + params) instead
    of silently overwriting it.
    """
    if _validated_seconds(sim_seconds) is None:
        raise ValueError("Invalid Gem5 duration")
    key = _gem5_cache_key(request)
    env = _gem5_env_fingerprint()
    path = _run_cache_entry_path(key)
    metadata: dict[str, Any] = {
        "stored": False,
        "cache_key": key,
        "env_fingerprint": env,
        "entry_path": str(path),
    }

    with _PERF_CACHE_STRIPES[int(key[:8], 16) % len(_PERF_CACHE_STRIPES)]:
        handle = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.with_suffix(".lock").open("a")
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError as error:
            metadata["write_error"] = str(error)
            if handle is not None:
                handle.close()
            return metadata
        try:
            existing = _read_run_cache_entry(path, key)
            if existing is not None:
                if not math.isclose(
                    existing, sim_seconds, rel_tol=1e-6, abs_tol=1e-12
                ):
                    raise RuntimeError(
                        "Gem5 run cache conflict for the same key "
                        f"{key[:12]}: existing simSeconds={existing} vs new "
                        f"simSeconds={sim_seconds}. The environment fingerprint "
                        "did not distinguish these runs; a fingerprint dimension "
                        "is missing or the simulation is non-deterministic."
                    )
                metadata["stored"] = True  # idempotent: already present
                return metadata

            entry = {
                "schema": _PERF_CACHE_SCHEMA,
                "cache_key": key,
                "env_fingerprint": env,
                "op_class": request.op_class,
                "params": _canonical_params(request.params),
                "sim_seconds": sim_seconds,
            }
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    prefix="." + key + "-",
                    suffix=".tmp",
                    delete=False,
                ) as output:
                    temporary = Path(output.name)
                    output.write(_canonical_json(entry))
                os.replace(temporary, path)
                metadata["stored"] = True
            except OSError as error:
                metadata["write_error"] = str(error)
            finally:
                if temporary is not None:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
            return metadata
        finally:
            handle.close()
