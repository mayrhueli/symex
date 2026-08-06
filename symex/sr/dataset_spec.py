from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class DatasetSpec(BaseModel):
    name: str
    description: str
    source: Literal["sklearn", "synthetic", "openml", "csv"]
    sklearn_dataset: Optional[str] = None
    generator: Optional[str] = None
    openml_id: Optional[int] = None
    openml_name: Optional[str] = None
    openml_version: Optional[int] = None
    # CSV source fields
    csv_path: Optional[str] = None
    group_column: Optional[str] = None
    time_column: Optional[str] = None
    window_size: Optional[int] = None   # enable time-series windowing
    window_step: int = 1
    drop_columns: list[str] = Field(default_factory=list)
    n_samples: Optional[int] = None    # None = use all rows
    noise_std: float = 0.0
    domain_context: str
    pysr_binary_ops: list[str]
    pysr_unary_ops: list[str]
    pysr_parsimony: float = Field(gt=0)
    pysr_maxsize: int = Field(gt=0)
    populations: int = 15
    target_column: str = "target"


def load_dataset_specs(path: str | Path) -> list[DatasetSpec]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [DatasetSpec(**entry) for entry in raw["datasets"]]


def get_spec(name: str, path: str | Path) -> DatasetSpec:
    specs = load_dataset_specs(path)
    for spec in specs:
        if spec.name == name:
            return spec
    known = [s.name for s in specs]
    raise KeyError(f"Dataset '{name}' not found. Known: {known}")