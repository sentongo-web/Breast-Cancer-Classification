import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any


def load_config(config_path: str = "configs/config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        root = Path(__file__).parent.parent.parent
        path = root / config_path
    with open(path) as f:
        return yaml.safe_load(f)


CONFIG = load_config()
