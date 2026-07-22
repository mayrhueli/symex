"""Validate DatasetSpec loading and validation logic using a local test fixture.

Tests are self-contained within the symex module — no dependency on
veritas/config/dataset_specs.yaml.
"""
from pathlib import Path

import pytest

from symex.sr.dataset_spec import get_spec, load_dataset_specs

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "dataset_specs.yaml"

VALID_BINARY = {"+", "-", "*", "/"}
VALID_UNARY = {"sin", "cos", "sqrt", "square", "cube", "abs", "exp", "log"}

# Datasets in the fixture that should NOT have numerically opportunistic ops.
RESTRICTED_DATASETS = ["test_medical"]


@pytest.fixture(scope="module")
def specs():
    return load_dataset_specs(FIXTURE)


class TestSpecsLoad:
    def test_all_fixture_datasets_load(self, specs):
        assert len(specs) == 3

    def test_names_are_unique(self, specs):
        names = [s.name for s in specs]
        assert len(names) == len(set(names))

    def test_expected_names_present(self, specs):
        names = {s.name for s in specs}
        assert {"test_linear", "test_nonlinear", "test_medical"} == names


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

    def test_no_exp_log_sin_on_restricted_datasets(self, specs):
        for spec in specs:
            if spec.name in RESTRICTED_DATASETS:
                assert not ({"exp", "log", "sin"} & set(spec.pysr_unary_ops)), spec.name

    def test_nonlinear_dataset_has_trig_ops(self, specs):
        nl = next(s for s in specs if s.name == "test_nonlinear")
        assert "sin" in nl.pysr_unary_ops or "cos" in nl.pysr_unary_ops


class TestGetSpec:
    def test_get_known_spec(self):
        spec = get_spec("test_medical", FIXTURE)
        assert spec.sklearn_dataset == "diabetes"

    def test_get_unknown_spec_raises(self):
        with pytest.raises(KeyError):
            get_spec("nonexistent", FIXTURE)
