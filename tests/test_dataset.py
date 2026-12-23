"""
Tests for the dataset name and pinned revision.

Author: A Taylor
"""

import sys
import types

import pandas as pd
import pytest

from src import dataset
from src.dataset import (
    DATASET_REVISION,
    DEFAULT_DATASET,
    SCENARIO_COLUMNS,
    clean_scenario,
    describe_scenario,
    load_scenarios,
    resolve_dataset,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Start every test without dataset overrides in the environment."""
    monkeypatch.delenv("HF_DATASET", raising=False)
    monkeypatch.delenv("HF_DATASET_REVISION", raising=False)


class TestResolveDataset:
    """Which dataset and revision get loaded. Author: A Taylor."""

    def test_default_is_pinned(self):
        """With nothing set, the project dataset loads at the pinned revision."""
        assert resolve_dataset() == (DEFAULT_DATASET, DATASET_REVISION)

    def test_pinned_revision_is_a_full_commit_hash(self):
        """A shortened hash or a branch name would not be reproducible."""
        assert len(DATASET_REVISION) == 40
        assert int(DATASET_REVISION, 16) >= 0
        assert DATASET_REVISION != dataset.DATASET_V1_REVISION

    def test_explicit_revision_wins(self, monkeypatch):
        """An argument beats the environment, which beats the pin."""
        monkeypatch.setenv("HF_DATASET_REVISION", "from-env")
        assert resolve_dataset()[1] == "from-env"
        assert resolve_dataset(revision="from-arg")[1] == "from-arg"

    def test_other_dataset_is_not_pinned(self, monkeypatch):
        """The pin is a commit of the project dataset and exists nowhere else."""
        assert resolve_dataset("someone/other-dataset") == ("someone/other-dataset", None)
        monkeypatch.setenv("HF_DATASET", "someone/env-dataset")
        assert resolve_dataset() == ("someone/env-dataset", None)

    def test_load_scenarios_passes_the_revision(self, monkeypatch):
        """load_scenarios should hand the resolved revision to load_dataset."""
        calls = {}

        class FakeDataset:
            def to_pandas(self):
                return pd.DataFrame({"material_name": ["Silicon"]})

        def fake_load_dataset(name, split, revision):
            calls.update(name=name, split=split, revision=revision)
            return FakeDataset()

        monkeypatch.setitem(
            sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset)
        )
        df = load_scenarios()
        assert calls == {
            "name": DEFAULT_DATASET, "split": "train", "revision": DATASET_REVISION,
        }
        assert list(df["material_name"]) == ["Silicon"]


class TestScenarioInputs:
    """The scenario values a user can state. Author: A Taylor."""

    def test_computed_columns_are_not_inputs(self):
        """Columns that largely determine the label must not be offered as inputs."""
        assert SCENARIO_COLUMNS == [
            "set_point_k", "excursion_low_k", "excursion_high_k",
            "total_dose_krad", "wavelength_stability_required",
        ]

    def test_clean_scenario_keeps_usable_numbers(self):
        """Missing, non-numeric and non-finite values should be dropped."""
        cleaned = clean_scenario({
            "set_point_k": "138",
            "excursion_low_k": None,
            "excursion_high_k": float("nan"),
            "total_dose_krad": float("inf"),
            "wavelength_stability_required": 5.7e-6,
            "delta_n": 0.01,
            "instrument": "Interferometer",
        })
        assert cleaned == {"set_point_k": 138.0, "wavelength_stability_required": 5.7e-6}
        assert clean_scenario(None) == {}
        assert clean_scenario({"set_point_k": True}) == {}

    def test_describe_scenario_states_values_with_units(self):
        """Each given value should become one labeled line."""
        assert describe_scenario({"set_point_k": 138.0, "total_dose_krad": 3000}) == [
            "Chip set point: 138 K",
            "Total ionizing dose: 3000 krad(Si)",
        ]
        assert describe_scenario({}) == []
