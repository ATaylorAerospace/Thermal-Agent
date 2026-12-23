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
