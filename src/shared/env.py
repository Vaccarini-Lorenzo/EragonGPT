import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def require_env(name: str) -> str:
    _load_dotenv(ENV_PATH)
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def require_int_env(name: str) -> int:
    value = int(require_env(name))
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def require_non_negative_int_env(name: str) -> int:
    value = int(require_env(name))
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def require_float_env(name: str) -> float:
    value = float(require_env(name))
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def require_positive_float_env(name: str) -> float:
    value = float(require_env(name))
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def require_dropout_env(name: str) -> float:
    value = float(require_env(name))
    if not (0.0 <= value < 1.0):
        raise ValueError(f"{name} must be in [0, 1), got {value}")
    return value


def require_path_env(name: str) -> Path:
    path = Path(require_env(name))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path
