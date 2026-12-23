"""
Tests for the agent tool definitions and dispatcher.

Author: A Taylor
"""

import numpy as np
import pandas as pd
import pytest

from src.datastore import ThermalDataStore
from src.strategy_classifier import StrategyClassifier
from src.tools import TOOL_SPECS, ToolDispatcher


@pytest.fixture
def sample_df():
    """Create a small synthetic scenario DataFrame."""
    np.random.seed(11)
    n = 80
    materials = ["Silicon", "Silicon Nitride", "Polymer", "Indium Phosphide"]
    instruments = ["Spectrometer", "Laser Communication Terminal", "Waveguide Sensor Array"]
    environments = ["Mars Transit", "Jovian System", "Outer Solar System"]
    effects = ["Spectral Drift", "Waveguide Misalignment", "Coupling Loss"]
    strategies = ["Passive", "Active", "Hybrid"]

    return pd.DataFrame({
        "material_name": np.random.choice(materials, n),
        "instrument": np.random.choice(instruments, n),
        "environment_location": np.random.choice(environments, n),
        "thermal_effect": np.random.choice(effects, n),
        "strategy_type": np.random.choice(strategies, n),
    })


@pytest.fixture
def full_dispatcher(sample_df):
    """Return a dispatcher wired with a trained classifier and built store."""
    clf = StrategyClassifier()
    clf.train(sample_df)
    store = ThermalDataStore().build(sample_df)
    return ToolDispatcher(classifier=clf, datastore=store)


class TestToolSpecs:
    """Validate the tool specifications. Author: A Taylor."""

    def test_specs_have_required_fields(self):
        """Each tool spec should declare name, description, and schema."""
        names = set()
        for spec in TOOL_SPECS:
            tool = spec["toolSpec"]
            assert tool["name"]
            assert tool["description"]
            assert "json" in tool["inputSchema"]
            names.add(tool["name"])
        assert names == {
            "simulate_thermal_drift",
            "classify_strategy",
            "search_thermal_knowledge",
        }


class TestToolDispatcher:
    """Test suite for ToolDispatcher. Author: A Taylor."""

    def test_simulate_returns_risk(self):
        """The simulate tool should return a physics evaluation dict."""
        dispatcher = ToolDispatcher()
        result = dispatcher.dispatch(
            "simulate_thermal_drift",
            {"material": "Indium Phosphide", "environment": "Jovian System"},
        )
        assert result["risk"] in {"Low", "Moderate", "High", "Critical"}
        assert "delta_n" in result and "strain" in result

    def test_classify_returns_prediction(self, full_dispatcher):
        """The classify tool should return a strategy and probabilities."""
        result = full_dispatcher.dispatch(
            "classify_strategy",
            {
                "material": "Silicon",
                "instrument": "Spectrometer",
                "environment": "Mars Transit",
                "thermal_effect": "Spectral Drift",
            },
        )
        assert result["predicted_strategy"] in {"Passive", "Active", "Hybrid"}
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6

    def test_search_returns_scenarios(self, full_dispatcher):
        """The search tool should return retrieved scenarios."""
        result = full_dispatcher.dispatch(
            "search_thermal_knowledge",
            {"query": "Spectrometer Mars spectral drift", "top_k": 2},
        )
        assert len(result["scenarios"]) == 2

    def test_missing_components_return_error(self):
        """Tools backed by missing components should return an error dict."""
        dispatcher = ToolDispatcher()  # no classifier, no datastore
        assert "error" in dispatcher.dispatch(
            "classify_strategy",
            {"material": "Silicon", "instrument": "Spectrometer",
             "environment": "Mars Transit", "thermal_effect": "Spectral Drift"},
        )
        assert "error" in dispatcher.dispatch(
            "search_thermal_knowledge", {"query": "anything"}
        )

    def test_unknown_tool_raises(self):
        """Dispatching an unknown tool should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown tool"):
            ToolDispatcher().dispatch("nonexistent_tool", {})

    def test_search_handles_none_and_non_positive_top_k(self, full_dispatcher):
        """top_k=None should default to 3 and non-positive top_k should clamp to 1."""
        res_none = full_dispatcher.dispatch(
            "search_thermal_knowledge",
            {"query": "Spectrometer Mars", "top_k": None},
        )
        assert len(res_none["scenarios"]) == 3

        res_zero = full_dispatcher.dispatch(
            "search_thermal_knowledge",
            {"query": "Spectrometer Mars", "top_k": 0},
        )
        assert len(res_zero["scenarios"]) == 1

    def test_simulate_accepts_uppercase_delta_t_key(self):
        """simulate_thermal_drift should accept either delta_t or delta_T."""
        dispatcher = ToolDispatcher()
        res = dispatcher.dispatch(
            "simulate_thermal_drift",
            {"material": "Silicon", "environment": "Mars Transit", "delta_T": 275},
        )
        assert res["delta_T"] == 275.0

    def test_classify_resolves_earlier_environment_name(self):
        """The classifier should receive the dataset's environment name."""

        class RecordingClassifier:
            def predict_proba(
                self, material, instrument, environment, thermal_effect, scenario=None
            ):
                self.environment = environment
                return {"Passive": 0.2, "Active": 0.3, "Hybrid": 0.5}

        classifier = RecordingClassifier()
        result = ToolDispatcher(classifier=classifier).dispatch(
            "classify_strategy",
            {"material": "Silicon", "instrument": "Interferometer",
             "environment": "Outer Solar System", "thermal_effect": "Spectral Drift"},
        )
        assert classifier.environment == "Outer Solar System (beyond Saturn)"
        assert result["predicted_strategy"] == "Hybrid"

    def test_classify_passes_scenario_inputs(self):
        """Stated scenario values should reach the classifier; junk should not."""

        class RecordingClassifier:
            numeric_cols = [
                "set_point_k", "excursion_low_k", "excursion_high_k",
                "total_dose_krad", "wavelength_stability_required",
            ]

            def predict_proba(
                self, material, instrument, environment, thermal_effect, scenario=None
            ):
                self.scenario = scenario
                return {"Passive": 0.2, "Active": 0.3, "Hybrid": 0.5}

        classifier = RecordingClassifier()
        result = ToolDispatcher(classifier=classifier).dispatch(
            "classify_strategy",
            {
                "material": "Silicon", "instrument": "Interferometer",
                "environment": "Mars Transit", "thermal_effect": "Spectral Drift",
                "set_point_k": 138, "total_dose_krad": "200",
                "excursion_low_k": None, "excursion_high_k": "warm",
                "delta_n": 0.01,
            },
        )
        assert classifier.scenario == {"set_point_k": 138.0, "total_dose_krad": 200.0}
        assert result["scenario_inputs_used"] == ["set_point_k", "total_dose_krad"]

    def test_classify_drops_inputs_an_older_model_does_not_take(self):
        """A model saved without scenario inputs should be sent categories only."""

        class CategoryOnlyClassifier:
            numeric_cols = []

            def predict_proba(
                self, material, instrument, environment, thermal_effect, scenario=None
            ):
                self.scenario = scenario
                return {"Passive": 0.6, "Active": 0.3, "Hybrid": 0.1}

        classifier = CategoryOnlyClassifier()
        result = ToolDispatcher(classifier=classifier).dispatch(
            "classify_strategy",
            {"material": "Silicon", "instrument": "Interferometer",
             "environment": "Mars Transit", "thermal_effect": "Spectral Drift",
             "set_point_k": 138},
        )
        assert classifier.scenario == {}
        assert result["scenario_inputs_used"] == []

    def test_classify_schema_offers_only_statable_inputs(self):
        """The tool must not accept the dataset's computed, label-revealing columns."""
        spec = next(
            t["toolSpec"] for t in ToolDispatcher().tool_specs
            if t["toolSpec"]["name"] == "classify_strategy"
        )
        schema = spec["inputSchema"]["json"]
        assert schema["required"] == [
            "material", "instrument", "environment", "thermal_effect",
        ]
        for name in ("set_point_k", "excursion_low_k", "excursion_high_k",
                     "total_dose_krad", "wavelength_stability_required"):
            assert schema["properties"][name]["type"] == "number"
        for leaked in ("delta_n", "thermal_strain", "allowed_drift_k",
                       "passive_residual_k", "decision_basis"):
            assert leaked not in schema["properties"]

    def test_search_passes_scenario_inputs(self):
        """Stated scenario values should reach the data store; junk should not."""

        class RecordingStore:
            def query(self, text, top_k=3, scenario=None):
                self.call = (text, top_k, scenario)
                return [{"instrument": "Interferometer", "similarity": 0.9}]

        store = RecordingStore()
        result = ToolDispatcher(datastore=store).dispatch(
            "search_thermal_knowledge",
            {"query": "Silicon Interferometer", "top_k": 2, "set_point_k": 138,
             "total_dose_krad": "unknown", "delta_n": 0.01},
        )
        assert store.call == ("Silicon Interferometer", 2, {"set_point_k": 138.0})
        assert len(result["scenarios"]) == 1

    def test_search_schema_offers_the_same_inputs_as_the_classifier(self):
        """Both tools should take the same optional operating conditions."""
        specs = {t["toolSpec"]["name"]: t["toolSpec"]["inputSchema"]["json"]
                 for t in ToolDispatcher().tool_specs}
        search = specs["search_thermal_knowledge"]
        assert search["required"] == ["query"]
        for name in ("set_point_k", "excursion_low_k", "excursion_high_k",
                     "total_dose_krad", "wavelength_stability_required"):
            assert search["properties"][name] == specs["classify_strategy"]["properties"][name]
        assert "delta_n" not in search["properties"]
