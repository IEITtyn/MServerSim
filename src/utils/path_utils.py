from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_JSON_DIR = REPO_ROOT / "sim_projects" / "workload_configs"
TOPOLOGY_CONFIG_DIR = REPO_ROOT / "sim_projects" / "topology_configs"
SERVING_CONFIG_DIR = REPO_ROOT / "sim_projects" / "serving_configs"


def resolve_repo_config_path(path_like: str | Path, *, default_dir: Path) -> Path:
    """把配置路径解析成仓库内的真实文件路径。

    规则：
    - 传绝对路径时，按绝对路径解析
    - 传单个文件名时，默认去 `default_dir` 下找
    - 传相对路径但带子目录时，按仓库根目录解析
    """
    candidate = Path(str(path_like).strip())
    if not candidate.is_absolute() and candidate.parent == Path("."):
        candidate = default_dir / candidate.name
    elif not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Config file not found: {candidate}")
    return candidate
