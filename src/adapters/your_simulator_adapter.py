from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class YourSimulatorRequest:
    """你的新仿真器单次仿真请求。

    这个 dataclass 是模板占位，用来说明新仿真器通常需要把哪些输入打包成 request。
    被 `workload_adapter.py` 里的 `_run_compute_simulator(...)` 或
    `_run_communication_simulator(...)` 调用时，应该先构造它，再交给 run 函数执行。
    """

    # 下面这些字段只是模板，你可以按你的 simulator 语义替换。
    op_name: str
    op_class: str
    params: dict[str, Any]
    runtime_kwargs: dict[str, Any]


# ============================================================================
# 新仿真器接入必备函数
# ============================================================================
#
# 1. build_your_simulation_request(...)
#    - 作用：把上层传下来的原始参数，整理成你的 simulator 能消费的 request
#    - 谁调用：`workload_adapter.py`
#    - 你应该在这里完成：参数归一、默认值补齐、必要的语义转换
#
# 2. run_your_simulation(...)
#    - 作用：真正执行一次仿真
#    - 谁调用：`workload_adapter.py`
#    - 你应该在这里完成：调用底层 simulator / SDK / 服务，并返回统一结果
#
# 可选的附加函数：
# - 如果你的 simulator 需要“先构造负载，再执行负载”，可以再加：
#   - build_your_session(...)
#   - get_your_ops(...)
#   - 但这些都应该保持在 adapter 内部，不要让 core 直接依赖
#
# 接入到 `workload_adapter.py` 时，通常只需要在对应分支里做：
# - build request
# - run request
# - 返回统一格式：{"duration_ms": float, "details": dict[str, Any]}


def build_your_simulation_request(
    *,
    op_name: str,
    op_class: str,
    params: dict[str, Any],
    runtime_kwargs: dict[str, Any] | None = None,
) -> YourSimulatorRequest:
    """构造你的新仿真器请求对象。

    被 `workload_adapter.py` 调用。

    这里建议只做输入整理，不做真正仿真。
    """
    runtime_kwargs = dict(runtime_kwargs or {})
    return YourSimulatorRequest(
        op_name=op_name,
        op_class=op_class,
        params=dict(params),
        runtime_kwargs=runtime_kwargs,
    )


def run_your_simulation(request: YourSimulatorRequest) -> dict[str, Any]:
    """执行一次你的新仿真器仿真。

    被 `workload_adapter.py` 调用。

    这里是你的 simulator 真正接入点：
    - 计算耗时
    - 可选地返回能耗、阶段信息、额外调试信息
    - 最终统一成 `{"duration_ms": ..., "details": {...}}`
    """
    # TODO: 替换成你的真实仿真逻辑
    raise NotImplementedError("your_simulator_adapter.py is a template only.")

