from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from networkx.readwrite import json_graph

from src.utils.topology_builder import normalize_topology_payload

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "sim_projects" / "simulation_config.json"
_SIMULATION_CONFIG_ENV = "MSERVER_SIM_SIMULATION_CONFIG"
_DEFAULT_GENERATION_STRIDE = 32
_SOURCE_MODES: set[str] = set()


def reset_source_modes() -> None:
    _SOURCE_MODES.clear()


def get_source_modes() -> list[str]:
    return sorted(_SOURCE_MODES)


def _simulation_config_path() -> Path:
    """Resolve an explicitly selected requirement config, then the global default."""
    configured = os.environ.get(_SIMULATION_CONFIG_ENV, "").strip()
    return Path(configured).expanduser() if configured else _DEFAULT_CONFIG_PATH


def _load_default_simulation_config() -> dict[str, Any]:
    config_path = _simulation_config_path()
    if not config_path.exists():
        return {}
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path} must contain an object")
    return payload


def get_default_generation_stride() -> int:
    """Load the selected requirement's decode simulation stride."""
    payload = _load_default_simulation_config()
    try:
        stride = int(payload.get("generation_stride", _DEFAULT_GENERATION_STRIDE))
    except (TypeError, ValueError) as exc:
        raise ValueError("simulation_config.json generation_stride must be an integer") from exc
    if stride < 1:
        raise ValueError("simulation_config.json generation_stride must be positive")
    return stride


def get_default_request_lengths() -> tuple[int | None, int | None]:
    """Load the shared ``isl``/``osl`` request lengths from the selected simulation config.

    Serving (``request_profile``) and single-workload graph-json replay both fall
    back to these values, so the two modes replay the same token counts and their
    results stay comparable.  A missing field returns ``None`` so a caller can
    keep its own default; explicit values in a serving config or workload json
    still take precedence.
    """
    payload = _load_default_simulation_config()

    def _positive_or_none(value: Any, field_name: str) -> int | None:
        if value is None:
            return None
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"simulation_config.json {field_name} must be an integer"
            ) from exc
        if number < 1:
            raise ValueError(
                f"simulation_config.json {field_name} must be a positive integer"
            )
        return number

    return (
        _positive_or_none(payload.get("isl"), "isl"),
        _positive_or_none(payload.get("osl"), "osl"),
    )


def _resolve_analytical_system(
    *,
    configured_system: str,
    runtime_kwargs: dict[str, Any],
) -> str:
    """Resolve an analytical target from the topology when configured as auto."""
    if configured_system.strip().lower() not in {"topology", "auto"}:
        return configured_system
    topology_path = str(runtime_kwargs.get("topology_config") or "").strip()
    if not topology_path:
        raise ValueError("analytical_system='topology' requires a topology_config with gpu_type.")
    path = Path(topology_path)
    payload = normalize_topology_payload(json.loads(path.read_text(encoding="utf-8")))
    top_level_gpu_type = str(payload.get("gpu_type") or "").strip()
    if top_level_gpu_type:
        return top_level_gpu_type
    node_gpu_types = {
        str(node.get("gpu_type") or "").strip()
        for node in list(payload.get("nodes") or [])
        if isinstance(node, dict) and str(node.get("gpu_type") or "").strip()
    }
    if len(node_gpu_types) == 1:
        return next(iter(node_gpu_types))
    if not node_gpu_types:
        raise ValueError(f"Topology {path} has no gpu_type for analytical system resolution.")
    raise ValueError(f"Topology {path} has multiple gpu_type values: {sorted(node_gpu_types)}")


def _resolve_analytical_precision(*, configured_precision: str, system: str) -> str:
    """Return an explicit analytical precision; auto-resolution is not supported."""
    if configured_precision.strip().lower() not in {"topology", "auto"}:
        return configured_precision
    raise ValueError(
        f"Automatic analytical precision is not supported for system {system!r}; "
        "specify an explicit precision."
    )


@dataclass(frozen=True)
class OpSimulationResult:
    duration_ms: float
    simulator_name: str
    source: str
    details: dict[str, Any]


def _build_op_simulation_result(
    *,
    result: float,
    simulator_name: str,
    dependency_context: dict[str, Any],
    extra_details: dict[str, Any] | None = None,
) -> OpSimulationResult:
    """把各个底层 simulator 的原始返回，统一整理成上层通用结果。"""
    duration_ms = float(result)
    if not math.isfinite(duration_ms) or duration_ms < 0.0:
        raise ValueError(
            f"Simulator {simulator_name!r} returned invalid duration_ms={duration_ms!r}; "
            "expected a finite non-negative value."
        )
    details = dict(extra_details or {})
    source_mode = str(details.get("source_mode") or simulator_name)
    _SOURCE_MODES.add(source_mode)
    return OpSimulationResult(
        duration_ms=float(result),
        simulator_name=simulator_name,
        source=source_mode,
        details={
            "dependency_context": dependency_context,
            **details,
        },
    )


class WorkloadAdapter:
    """统一的负载仿真分发层。

    `core.py` 只负责依赖图调度，不直接做性能估算。
    真正“这个算子交给哪个仿真器、返回多少耗时”的决策在这里完成。

    新仿真器接入时，优先按下面顺序改：
    1. 先在这里新增一个 simulator 分支
    2. 再补一个独立的 `xxx_adapter.py`
    3. `xxx_adapter.py` 里只负责“把输入构造成 request + 跑 request”
    4. `workload_adapter.py` 里只负责“按 op_type / simulator_name 分流”

    这样可以保证 core 不需要知道任何具体 simulator 的细节。
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """读取默认配置，决定 compute / communication 分别交给哪个 simulator。"""
        self._config = dict(config or {})
        self._compute_simulator = str(self._config.get("compute_simulator", "aiconfigurator"))
        self._communication_simulator = str(self._config.get("communication_simulator", "MComm"))
        self._analytical_system = str(self._config.get("analytical_system", "")).strip() or None
        self._analytical_precision = str(self._config.get("analytical_precision", "")).strip() or None
        self._analytical_use_calibration = bool(self._config.get("analytical_use_calibration", True))
        self._analytical_calibration_path = self._config.get("analytical_calibration_path")

    # Public API -------------------------------------------------------------
    # 这一段是外部最常看的入口：
    # - from_default_config: 加载默认配置
    # - simulate_*: 给 core.py 逐节点调度用

    @classmethod
    def from_default_config(cls) -> "WorkloadAdapter":
        """Load the selected requirement config, falling back to the global default."""
        return cls(_load_default_simulation_config())

    def prepare_graph(self, nodes, edges):
        """Let the selected transport expand explicit layout dependencies."""
        if self._communication_simulator.lower() == "mcomm":
            from src.adapters.mcomm_adapter import prepare_moe_ownership_graph
            return prepare_moe_ownership_graph(nodes, edges)
        return nodes, edges

    def _run_compute_simulator(
        self,
        *,
        op: object | None,
        op_name: str,
        op_class: str,
        op_type: str,
        params: dict[str, Any],
        simulator_name: str,
        dependency_context: dict[str, Any],
        runtime_kwargs: dict[str, Any],
        database: object | None,
    ) -> OpSimulationResult:
        """执行计算类算子。

        Args:
            op: 真实的 AIConfigurator op 对象，类型通常是某个具体算子类；当 simulator
                需要访问数据库并直接调用 `op.query(...)` 时必须提供。
            op_name: 算子名字，通常来自 `_name`，用于报错和日志定位。
            op_class: 算子类名，例如 `GEMM`、`ElementWise`、`ContextAttention`。
            params: 算子参数字典，键是参数名，值是已序列化或可序列化的原始参数。
            simulator_name: 计算算子最终要交给哪个 simulator，例如 `aiconfigurator`。
            dependency_context: 依赖上下文字典，至少包含 phase/op_index/op_name 等信息，
                这里会被挂到统一结果里，方便追踪这个算子来自哪一段依赖链。
            runtime_kwargs: 运行时参数字典，包含这次仿真实际要用的输入，例如 `x`、
                `batch_size`、`s`、`prefix` 等。
            database: PerfDatabase 对象；AIC 这类数据库驱动 simulator 需要它来查询性能表。

        Returns:
            统一封装后的 `OpSimulationResult`，其中 `duration_ms` 是算子耗时。

        新仿真器接入提示：
        - 如果新增的是 compute 类 simulator，优先在这里补分支
        - 分支内部只做两件事：build request -> run request
        - 不要把具体算子细节写进 `workload_adapter.py`
        - 具体协议和字段收敛到对应的 `xxx_adapter.py`
        """
        simulator_key = simulator_name.lower()
        result: dict[str, Any]

        if simulator_key == "aiconfigurator":
            from src.adapters.aiconfigurator_adapter import (
                build_aiconfigurator_simulation_request,
                run_aiconfigurator_simulation,
            )

            runtime_kwargs = dict(runtime_kwargs)
            for field in ("supplement_mla_match_policy", "mla_device", "mla_version"):
                if field in self._config:
                    runtime_kwargs[field] = self._config[field]
            request = build_aiconfigurator_simulation_request(
                op=op,
                database=database,
                op_name=op_name,
                op_class=op_class,
                op_type=op_type,
                params=params,
                runtime_kwargs=runtime_kwargs,
            )
            result = run_aiconfigurator_simulation(request)
        elif simulator_key == "analytical":
            from src.adapters.anal_adapter import (
                build_analytical_simulation_request,
                run_analytical_adapter_simulation,
            )

            analytical_runtime_kwargs = dict(runtime_kwargs)
            if self._analytical_calibration_path is not None:
                analytical_runtime_kwargs["analytical_calibration_path"] = self._analytical_calibration_path
            if op is not None:
                # analytical 需要看见真实的 fallback / overlap 子树，才能把 MLA block
                # 展开成 MLAModule / ContextMLA / GenerationMLA / MLABmm 等内部算子。
                analytical_runtime_kwargs.setdefault("live_op", op)
                # AIConfigurator 把整模型 N 层折叠进单个节点（scale_factor=层数），
                # 且 MoE 计算算子内部会把 per-GPU 的 x 乘以 attention_dp_size。这些并行/折叠
                # 语义字段在序列化时被 RUNTIME_CONTROL_PARAM_KEYS 弹掉了，这里从 live op 还原，
                # 供解析模型正确折算等效 token 数（与 empirical 路径语义一致）。
                for _attr in ("attention_dp_size", "scale_factor", "scale_num_tokens"):
                    _val = getattr(op, f"_{_attr}", None)
                    if _val is not None and _attr not in analytical_runtime_kwargs:
                        analytical_runtime_kwargs[_attr] = _val

            request = build_analytical_simulation_request(
                op_name=op_name,
                op_class=op_class,
                op_type=op_type,
                params=params,
                runtime_kwargs=analytical_runtime_kwargs,
            )
            result = run_analytical_adapter_simulation(request)
        elif simulator_key == "gem5":
            from src.adapters.gem5_adapter import (
                build_gem5_simulation_request,
                run_gem5_simulation,
            )

            request = build_gem5_simulation_request(
                op_name=op_name,
                op_class=op_class,
                params=params,
                runtime_kwargs=runtime_kwargs,
            )
            result = run_gem5_simulation(request)
        else:
            raise ValueError(
                f"Unsupported compute simulator '{simulator_name}' for op '{op_name}' "
                f"(class={op_class})."
            )

        return _build_op_simulation_result(
            result=float(result["duration_ms"]),
            simulator_name=simulator_name,
            dependency_context=dependency_context,
            extra_details=dict(result.get("details", {})),
        )

    def _run_communication_simulator(
        self,
        *,
        op: object | None,
        op_name: str,
        op_class: str,
        params: dict[str, Any],
        simulator_name: str,
        dependency_context: dict[str, Any],
        runtime_kwargs: dict[str, Any],
        database: object | None,
    ) -> OpSimulationResult:
        """执行通信类算子。

        Args:
            op: 真实的 AIConfigurator op 对象；当通信算子走 AIC 直接查询时需要。
            op_name: 算子名字，通常来自 `_name`，用于报错和日志定位。
            op_class: 算子类名，例如 `CustomAllReduce`、`P2P`、`MoEDispatch`。
            params: 算子参数字典，通常包含 `tp_size`、`moe_ep_size`、`topk` 等通信相关参数。
            simulator_name: 通信算子要交给哪个 simulator，例如 `MComm` 或 `aiconfigurator`。
            dependency_context: 依赖上下文字典，包含 phase/op_index/op_name 等信息，
                用于把这次通信结果和上层依赖链关联起来。
            runtime_kwargs: 运行时参数字典，通常包含通信拓扑或注入时机相关信息。
            database: PerfDatabase 对象；只有 AIC 通信分支会用到。

        Returns:
            统一封装后的 `OpSimulationResult`，其中 `duration_ms` 是通信耗时。

        新仿真器接入提示：
        - 如果新增的是 communication 类 simulator，先在这里补分支
        - 通信算子如果需要先展开成 traffic plan，就在对应 adapter 里完成
        - `workload_adapter.py` 只负责挑选 simulator，不负责通信语义展开
        """
        simulator_key = simulator_name.lower()
        result: dict[str, Any]

        if simulator_key == "mcomm":
            from src.adapters.mcomm_adapter import build_mcomm_simulation_request, run_mcomm_simulation

            request = build_mcomm_simulation_request(
                op_name=op_name,
                op_class=op_class,
                params=params,
                runtime_kwargs=runtime_kwargs,
            )
            _validate_topology_gpu_capacity(
                op_name=op_name,
                op_class=op_class,
                params=params,
                topology_graph_path=request.topology_graph_path,
            )
            result = run_mcomm_simulation(request)
        elif simulator_key == "aiconfigurator":
            from src.adapters.aiconfigurator_adapter import (
                build_aiconfigurator_simulation_request,
                run_aiconfigurator_simulation,
            )

            request = build_aiconfigurator_simulation_request(
                op=op,
                database=database,
                op_name=op_name,
                op_class=op_class,
                op_type="communication",
                params=params,
                runtime_kwargs=runtime_kwargs,
            )
            result = run_aiconfigurator_simulation(request)
        elif simulator_key == "analytical":
            from src.adapters.anal_adapter import (
                build_analytical_simulation_request,
                run_analytical_adapter_simulation,
            )

            analytical_runtime_kwargs = dict(runtime_kwargs)
            if op is not None:
                analytical_runtime_kwargs.setdefault("live_op", op)

            request = build_analytical_simulation_request(
                op_name=op_name,
                op_class=op_class,
                op_type="communication",
                params=params,
                runtime_kwargs=analytical_runtime_kwargs,
            )
            result = run_analytical_adapter_simulation(request)
        else:
            raise ValueError(
                f"Unsupported communication simulator '{simulator_name}' for op '{op_name}' "
                f"(class={op_class})."
            )

        return _build_op_simulation_result(
            result=float(result["duration_ms"]),
            simulator_name=simulator_name,
            dependency_context=dependency_context,
            extra_details=dict(result.get("details", {})),
        )

    def simulate_scheduled_op(
        self,
        *,
        node_id: str,
        name: str,
        op_class: str,
        op_type: str,
        params: dict[str, Any],
        dependency_context: dict[str, Any],
        simulator_name: str = "default",
        op: object | None = None,
        runtime_kwargs: dict[str, Any] | None = None,
        database: object | None = None,
    ) -> OpSimulationResult:
        """给 core.py 用的统一入口：按 op_type 自动分发到对应 simulator。

        新仿真器接入时，core.py 不需要改分发逻辑，只要：
        - `op_type` 能被 workload 图构建阶段（`src/utils/workload_graph_extractor.py`）正确分类
        - `__init__` 里配置了对应的 simulator 名称
        - `_run_compute_simulator(...)` 或 `_run_communication_simulator(...)`
          里已经支持这个 simulator 名称
        """
        resolved_simulator = self._communication_simulator if op_type == "communication" else self._compute_simulator
        if simulator_name and simulator_name.lower() != "default":
            resolved_simulator = simulator_name
        resolved_runtime_kwargs = dict(runtime_kwargs or {})
        if (
            op_type in {"compute", "fallback"}
            and resolved_simulator.lower() == "analytical"
            and self._analytical_system is not None
        ):
            # The live AIC graph may be sourced from a reference system solely
            # to recover operator shapes. Analytical timing must use the
            # requirement's target hardware instead.
            analytical_system = _resolve_analytical_system(
                configured_system=self._analytical_system,
                runtime_kwargs=resolved_runtime_kwargs,
            )
            resolved_runtime_kwargs["system"] = analytical_system
            resolved_runtime_kwargs["analytical_use_calibration"] = self._analytical_use_calibration
            if self._analytical_precision is not None:
                resolved_runtime_kwargs["precision"] = _resolve_analytical_precision(
                    configured_precision=self._analytical_precision,
                    system=analytical_system,
                )
        return self._simulate_runtime_op(
            op=op,
            op_name=name,
            op_class=op_class,
            op_type=op_type,
            params=params,
            simulator_name=resolved_simulator,
            dependency_context={**dependency_context, "node_id": node_id},
            runtime_kwargs=resolved_runtime_kwargs,
            database=database,
        )

    # Internal dispatch ------------------------------------------------------
    # 这一段只负责“按 op_type / simulator_name 把请求分流”。
    # 真正的调度决策已经在 public API 入口完成，这里不再关心依赖图结构。

    def _simulate_runtime_op(
        self,
        *,
        op: object | None,
        op_name: str,
        op_class: str,
        op_type: str,
        params: dict[str, Any],
        simulator_name: str,
        dependency_context: dict[str, Any],
        runtime_kwargs: dict[str, Any],
        database: object | None,
    ) -> OpSimulationResult:
        """真正的内部分流入口，负责把 op 交给 compute / communication 分支。

        新仿真器接入时，如果某个 op_type 需要单独分支，可以在这里扩展。
        但优先级仍然是：
        1. 先确认 workload 图构建阶段（`src/utils/workload_graph_extractor.py`）的 op 分类正确
        2. 再在 `_run_compute_simulator(...)` / `_run_communication_simulator(...)`
           中接入具体 simulator
        3. 最后才考虑在这里增加新的 op_type 分流
        """
        # 这类节点不是“真实算子”，而是我们为了表达 OverlapOp 的
        # 分叉/汇合关系，在依赖图里人工补出来的 split/join 边界点。
        # 它们只参与依赖维护，不应该交给任何底层仿真器执行，所以耗时记 0。
        if op_type == "overlap_boundary":
            return OpSimulationResult(
                duration_ms=0.0,
                simulator_name="dependency-graph",
                source="dependency-graph",
                details={"boundary": True},
            )

        # 计算算子和通信算子分开调度，后面接真实 simulator 时，
        # 两边可以各自演进，不会把逻辑混在一起。
        if op_type in {"compute", "fallback"}:
            return self._run_compute_simulator(
            op=op,
            op_name=op_name,
            op_class=op_class,
            op_type=op_type,
            params=params,
            simulator_name=simulator_name,
            dependency_context=dependency_context,
            runtime_kwargs=runtime_kwargs,
            database=database,
            )

        if op_type == "communication":
            return self._run_communication_simulator(
                op=op,
                op_name=op_name,
                op_class=op_class,
                params=params,
                simulator_name=simulator_name,
                dependency_context=dependency_context,
                runtime_kwargs=runtime_kwargs,
                database=database,
            )

        raise ValueError(
            f"Unsupported op type '{op_type}' for op '{op_name}' "
            f"(class={op_class}, simulator={simulator_name})."
        )


def _validate_topology_gpu_capacity(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    topology_graph_path: str | None,
) -> None:
    """校验自定义 topology 中可用计算卡数量是否足够当前通信算子使用。"""
    if not topology_graph_path:
        return

    topology_gpu_count = _count_topology_compute_devices(Path(topology_graph_path))
    op_required_gpu_count = _required_gpu_count_for_communication_op(op_class=op_class, params=params)
    if topology_gpu_count < op_required_gpu_count:
        raise ValueError(
            f"Custom topology compute device count is insufficient for op '{op_name}' "
            f"(class={op_class}): topology_compute_device_count={topology_gpu_count}, "
            f"op_required_gpu_count={op_required_gpu_count}, topology={topology_graph_path}"
        )


def _count_topology_compute_devices(path: Path) -> int:
    """统计 node-link topology JSON 里可视为“计算卡”的节点数量。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = json_graph.node_link_graph(payload, directed=False, multigraph=False)
    return sum(1 for node_name, attrs in graph.nodes(data=True) if _is_topology_compute_device(node_name, attrs))


def _is_topology_compute_device(node_name: Any, attrs: dict[str, Any]) -> bool:
    """判断一个 topology 节点是否应被视为计算卡。"""
    role = str(attrs.get("role", "")).strip().lower()
    if role in {"gpu", "compute_device", "accelerator", "compute", "compute_card", "device"}:
        return True
    if bool(attrs.get("is_compute_device")):
        return True
    if bool(attrs.get("is_gpu")):
        return True
    return str(node_name).strip().lower().startswith(("gpu-", "card", "accel-", "device-"))


def _required_gpu_count_for_communication_op(*, op_class: str, params: dict[str, Any]) -> int:
    """根据通信算子参数估算本次通信至少需要多少张 GPU。"""
    if op_class == "CustomAllReduce":
        return max(_as_int_like(params.get("tp_size"), default=1), 1)
    if op_class == "P2P":
        return max(_as_int_like(params.get("pp_size"), default=2), 2)
    if op_class in {"Broadcast", "AllGather", "Gather", "Scatter", "AllToAll", "Reduce", "ReduceScatter", "AllReduce"}:
        explicit_num_gpus = _as_int_like(params.get("num_gpus"), default=0)
        return explicit_num_gpus if explicit_num_gpus > 0 else max(_as_int_like(params.get("tp_size"), default=1), 1)
    if op_class in {"MoEDispatch", "TrtLLMWideEPMoEDispatch"}:
        explicit_num_gpus = _as_int_like(params.get("num_gpus"), default=0)
        if explicit_num_gpus > 0:
            return explicit_num_gpus
        moe_tp_size = max(_as_int_like(params.get("moe_tp_size"), default=1), 1)
        moe_ep_size = max(_as_int_like(params.get("moe_ep_size"), default=1), 1)
        attention_dp_size = max(_as_int_like(params.get("attention_dp_size"), default=1), 1)
        attention_tp_size = max(_as_int_like(params.get("attention_tp_size"), default=0), 0)
        attention_group_gpus = attention_tp_size * attention_dp_size if attention_tp_size > 0 else 1
        return max(moe_tp_size * moe_ep_size, attention_group_gpus, 1)
    return 1


def _as_int_like(value: Any, *, default: int) -> int:
    """把可能是字符串/浮点的数字参数尽量收敛成 int。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
