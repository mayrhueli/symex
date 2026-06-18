"""Validate config/dataset_specs.yaml against the DatasetSpec model,
including the four SIMPACT-X paper evaluation datasets."""
from pathlib import Path

import pytest

from symex.sr.dataset_spec import get_spec, load_dataset_specs

CONFIG = Path(__file__).resolve().parent.parent / "config" / "dataset_specs.yaml"

VALID_BINARY = {"+", "-", "*", "/"}
VALID_UNARY = {"sin", "cos", "sqrt", "square", "cube", "abs", "exp", "log"}

PAPER_DATASETS = ["california_housing", "bike_sharing", "energy_efficiency",
                  "compas", "diabetes_linear"]


@pytest.fixture(scope="module")
def specs():
    return load_dataset_specs(CONFIG)


class TestSpecsLoad:
    def test_all_nine_datasets_load(self, specs):
        assert len(specs) == 9

    def test_names_are_unique(self, specs):
        names = [s.name for s in specs]
        assert len(names) == len(set(names))

    def test_all_paper_evaluation_datasets_present(self, specs):
        names = {s.name for s in specs}
        for ds in PAPER_DATASETS:
            assert ds in names, f"paper dataset missing from config: {ds}"


class TestSpecValidity:
    def test_operators_are_known(self, specs):
        for spec in specs:
            assert set(spec.pysr_binary_ops) <= VALID_BINARY, spec.name
            assert set(spec.pysr_unary_ops) <= VALID_UNARY, spec.name

    def test_parsimony_and_maxsize_positive(self, specs):
        for spec in specs:
            assert spec.pysr_parsimony > 0
            assert spec.pysr_maxsize > 0

    def test_every_spec_has_domain_context(self, specs):
        for spec in specs:
            assert len(spec.domain_context.strip()) > 20, spec.name

    def test_source_fields_are_consistent(self, specs):
        for spec in specs:
            if spec.source == "sklearn":
                assert spec.sklearn_dataset, spec.name
            elif spec.source == "synthetic":
                assert spec.generator, spec.name
            elif spec.source == "openml":
                assert spec.openml_id or spec.openml_name, spec.name

    def test_no_exp_log_sin_on_tabular_paper_datasets(self, specs):
        # CLAUDE.md: no numerically opportunistic operators on tabular data.
        for spec in specs:
            if spec.name in PAPER_DATASETS:
                assert not ({"exp", "log", "sin"} & set(spec.pysr_unary_ops)), spec.name

    def test_compas_drops_leakage_columns(self, specs):
        compas = next(s for s in specs if s.name == "compas")
        assert "v_decile_score" in compas.drop_columns


class TestGetSpec:
    def test_get_known_spec(self):
        spec = get_spec("compas", CONFIG)
        assert spec.target_column == "decile_score"

    def test_get_unknown_spec_raises_with_known_names(self):
        with pytest.raises(KeyError, match="diabetes_linear"):
            get_spec("nonexistent", CONFIG)
