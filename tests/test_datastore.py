"""
Tests for the thermal scenario data store.

Author: A Taylor
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.datastore import ThermalDataStore


@pytest.fixture
def sample_df():
    """Create a small synthetic scenario DataFrame for testing."""
    np.random.seed(7)
    n = 50
    materials = ["Silicon", "Silicon Nitride", "Polymer", "Indium Phosphide"]
    instruments = ["Spectrometer", "Laser Communication Terminal"]
    environments = ["Mars Transit", "Jovian System", "Outer Solar System"]
    effects = ["Spectral Drift", "Waveguide Misalignment", "Coupling Loss"]
    strategies = ["Passive", "Active", "Hybrid"]

    return pd.DataFrame({
        "material_name": np.random.choice(materials, n),
        "instrument": np.random.choice(instruments, n),
        "environment_location": np.random.choice(environments, n),
        "thermal_effect": np.random.choice(effects, n),
        "strategy_type": np.random.choice(strategies, n),
        "strategy_description": ["Use a multi-layer thermal control approach."] * n,
    })


@pytest.fixture
def built_store(sample_df):
    """Return a data store built from the sample DataFrame."""
    return ThermalDataStore().build(sample_df)


class TestThermalDataStore:
    """Test suite for ThermalDataStore. Author: A Taylor."""

    def test_query_before_build_raises(self):
        """Querying an empty store should raise RuntimeError."""
        with pytest.raises(RuntimeError):
            ThermalDataStore().query("anything")

    def test_query_returns_top_k(self, built_store):
        """query should return exactly top_k results."""
        results = built_store.query("Silicon spectrometer Mars spectral drift", top_k=5)
        assert len(results) == 5
        assert all("similarity" in r for r in results)

    def test_results_sorted_by_similarity(self, built_store):
        """Results should be ordered by descending similarity."""
        results = built_store.query("Indium Phosphide Jovian coupling loss", top_k=10)
        sims = [r["similarity"] for r in results]
        assert sims == sorted(sims, reverse=True)

    def test_relevant_scenario_ranks_first(self, built_store):
        """A query matching a known field should surface that field on top."""
        results = built_store.query("Laser Communication Terminal", top_k=3)
        assert results[0]["instrument"] == "Laser Communication Terminal"

    def test_top_k_larger_than_corpus_is_clamped(self, built_store, sample_df):
        """Asking for more results than exist should return the whole corpus."""
        results = built_store.query("Silicon", top_k=999)
        assert len(results) == len(sample_df)

    def test_query_batch_matches_query(self, built_store):
        """query_batch must return the same hits as repeated query() calls."""
        texts = [
            "Silicon spectrometer Mars spectral drift",
            "Indium Phosphide Jovian coupling loss",
            "Laser Communication Terminal",
        ]
        batch = built_store.query_batch(texts, top_k=3, chunk_size=2)
        assert len(batch) == len(texts)
        for text, hits in zip(texts, batch):
            single = built_store.query(text, top_k=3)
            assert len(hits) == len(single) == 3
            for a, b in zip(hits, single):
                assert abs(a["similarity"] - b["similarity"]) < 1e-9
        # A distinctive query should surface the matching instrument on top.
        assert batch[2][0]["instrument"] == "Laser Communication Terminal"

    def test_save_load_roundtrip(self, built_store):
        """A loaded store should return the same top result as the original."""
        query = "Polymer Outer Solar System waveguide misalignment"
        original = built_store.query(query, top_k=1)[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "store.pkl")
            built_store.save(path)
            loaded = ThermalDataStore().load(path)
            restored = loaded.query(query, top_k=1)[0]

        assert original["instrument"] == restored["instrument"]
        assert abs(original["similarity"] - restored["similarity"]) < 1e-9

    def test_build_empty_dataframe_raises(self):
        """Building a data store from an empty DataFrame should raise ValueError."""
        with pytest.raises(ValueError, match="empty DataFrame"):
            ThermalDataStore().build(pd.DataFrame())

    def test_non_positive_top_k_returns_empty(self, built_store):
        """top_k <= 0 should return empty results instead of slicing all records."""
        assert built_store.query("Silicon", top_k=0) == []
        assert built_store.query("Silicon", top_k=-2) == []
        assert built_store.query_batch(["Silicon", "Polymer"], top_k=0) == [[], []]

    def test_invalid_chunk_size_raises(self, built_store):
        """Non-positive chunk_size in query_batch should raise ValueError."""
        with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
            built_store.query_batch(["Silicon"], top_k=2, chunk_size=0)

    def test_results_include_mitigation_text(self, built_store):
        """Retrieval results should carry the dataset's strategy_description."""
        hit = built_store.query("Silicon Mars", top_k=1)[0]
        assert hit["strategy_description"] == "Use a multi-layer thermal control approach."

    def test_results_include_scenario_values(self, sample_df):
        """Version 2 scenario values should be returned and stay JSON-serializable."""
        import json

        df = sample_df.copy()
        df["set_point_k"] = 138.0
        df["excursion_low_k"] = 138.0
        df["excursion_high_k"] = 284.0
        df["total_dose_krad"] = 200.0
        df["wavelength_stability_required"] = 5.7e-6
        df["delta_n"] = -0.00582  # computed column: must not be surfaced
        hit = ThermalDataStore().build(df).query("Silicon Mars", top_k=1)[0]

        assert hit["set_point_k"] == 138.0
        assert hit["excursion_high_k"] == 284.0
        assert hit["total_dose_krad"] == 200.0
        assert hit["wavelength_stability_required"] == pytest.approx(5.7e-6)
        assert "delta_n" not in hit
        json.dumps(hit)


@pytest.fixture
def tied_df():
    """Six scenarios that are identical as text and differ only in conditions."""
    return pd.DataFrame({
        "material_name": ["Silicon"] * 6 + ["Polymer"],
        "instrument": ["Interferometer"] * 7,
        "environment_location": ["Mars Transit"] * 7,
        "thermal_effect": ["spectral drift"] * 7,
        "strategy_type": ["Passive", "Active", "Hybrid", "Active", "Passive", "Hybrid", "Hybrid"],
        "strategy_description": [f"plan {i}" for i in range(7)],
        "set_point_k": [300.0, 290.0, 80.0, 120.0, 280.0, 100.0, 90.0],
        "excursion_low_k": [140.0, 130.0, 80.0, 120.0, 150.0, 100.0, 90.0],
        "excursion_high_k": [300.0, 290.0, 285.0, 295.0, 280.0, 300.0, 290.0],
        "total_dose_krad": [20.0, 25.0, 200.0, 150.0, 10.0, 3000.0, 180.0],
        "wavelength_stability_required": [1e-4, 1e-7, 5e-6, 2e-6, 1.5e-4, 1e-6, 4e-6],
    })


class TestScenarioRanking:
    """Ordering of equally similar scenarios. Author: A Taylor."""

    QUERY = "Silicon Interferometer Mars Transit spectral drift"

    def test_ties_follow_the_stated_conditions(self, tied_df):
        """Among equal text matches, the closest operating conditions come first."""
        store = ThermalDataStore().build(tied_df)
        cold = store.query(self.QUERY, top_k=2, scenario={"set_point_k": 85})
        warm = store.query(self.QUERY, top_k=2, scenario={"set_point_k": 299})

        assert [hit["strategy_description"] for hit in cold] == ["plan 2", "plan 5"]
        assert [hit["strategy_description"] for hit in warm] == ["plan 0", "plan 1"]
        assert cold[0]["similarity"] == pytest.approx(cold[1]["similarity"])
        assert cold[0]["scenario_match"] >= cold[1]["scenario_match"]

    def test_text_match_still_comes_first(self, tied_df):
        """Closer conditions must not lift a worse text match above a better one."""
        store = ThermalDataStore().build(tied_df)
        # The Polymer row has the closest set point but is a worse text match.
        hits = store.query(self.QUERY, top_k=6, scenario={"set_point_k": 90})
        assert all(hit["material_name"] == "Silicon" for hit in hits)
        hits = store.query(self.QUERY, top_k=7, scenario={"set_point_k": 90})
        assert hits[-1]["material_name"] == "Polymer"

    def test_exact_conditions_match_fully(self, tied_df):
        """A stored scenario's own conditions should find it with a full match."""
        store = ThermalDataStore().build(tied_df)
        own = tied_df.iloc[3].to_dict()
        hit = store.query(self.QUERY, top_k=1, scenario=own)[0]
        assert hit["strategy_description"] == "plan 3"
        assert hit["scenario_match"] == 1.0

    def test_conditions_are_compared_on_a_common_scale(self, tied_df):
        """A dose in the thousands must not drown out the other conditions."""
        store = ThermalDataStore().build(tied_df)
        hit = store.query(
            self.QUERY, top_k=1,
            scenario={"set_point_k": 300, "wavelength_stability_required": 1e-4,
                      "total_dose_krad": 2900},
        )[0]
        assert hit["strategy_description"] == "plan 0"

    def test_without_conditions_ties_keep_dataset_order(self, tied_df):
        """Text-only ranking should be deterministic and report no scenario_match."""
        store = ThermalDataStore().build(tied_df)
        for scenario in (None, {}, {"set_point_k": None}, {"set_point_k": "cold"}):
            hits = store.query(self.QUERY, top_k=3, scenario=scenario)
            assert [hit["strategy_description"] for hit in hits] == ["plan 0", "plan 1", "plan 2"]
            assert all("scenario_match" not in hit for hit in hits)

    def test_missing_stored_value_ranks_behind_a_known_close_one(self, tied_df):
        """A record without the value should not beat one whose value is close."""
        df = tied_df.copy()
        df.loc[0, "set_point_k"] = float("nan")
        store = ThermalDataStore().build(df)
        hits = store.query(self.QUERY, top_k=6, scenario={"set_point_k": 290})
        order = [hit["strategy_description"] for hit in hits]
        assert order[0] == "plan 1"
        assert order.index("plan 0") > order.index("plan 4")

    def test_store_without_scenario_columns_ignores_conditions(self, built_store):
        """Data without the scenario columns should rank by text as before."""
        hits = built_store.query("Silicon Mars", top_k=3, scenario={"set_point_k": 120})
        assert len(hits) == 3
        assert all("scenario_match" not in hit for hit in hits)

    def test_batch_matches_single_with_conditions(self, tied_df):
        """query_batch should rank exactly like query for each text and scenario."""
        store = ThermalDataStore().build(tied_df)
        scenarios = [{"set_point_k": 85}, None, {"total_dose_krad": 3000}]
        batch = store.query_batch([self.QUERY] * 3, top_k=3, scenarios=scenarios)
        for scenario, hits in zip(scenarios, batch):
            assert hits == store.query(self.QUERY, top_k=3, scenario=scenario)

    def test_batch_rejects_mismatched_scenarios(self, tied_df):
        """One scenario entry is needed per text."""
        store = ThermalDataStore().build(tied_df)
        with pytest.raises(ValueError, match="one entry per text"):
            store.query_batch([self.QUERY, self.QUERY], scenarios=[{}])

    def test_save_load_keeps_scenario_ranking(self, tied_df):
        """A reloaded store should rank by conditions like the original."""
        store = ThermalDataStore().build(tied_df)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "store.pkl")
            store.save(path)
            loaded = ThermalDataStore().load(path)
        scenario = {"set_point_k": 85, "total_dose_krad": 190}
        assert loaded.query(self.QUERY, top_k=3, scenario=scenario) == store.query(
            self.QUERY, top_k=3, scenario=scenario
        )

    def test_index_saved_before_scenario_ranking_still_loads(self, tied_df):
        """An older pickle should load and rank by text only."""
        import joblib

        store = ThermalDataStore().build(tied_df)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "old.pkl")
            joblib.dump(
                {"vectorizer": store.vectorizer, "matrix": store.matrix,
                 "records": store.records},
                path,
            )
            loaded = ThermalDataStore().load(path)
        hits = loaded.query(self.QUERY, top_k=2, scenario={"set_point_k": 85})
        assert [hit["strategy_description"] for hit in hits] == ["plan 0", "plan 1"]
