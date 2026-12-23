"""
Tests for the XGBoost strategy classifier.

Author: A Taylor
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.strategy_classifier import StrategyClassifier


@pytest.fixture
def sample_df():
    """Create a minimal synthetic DataFrame for testing."""
    np.random.seed(42)
    n = 200
    materials = ["Silicon", "Silicon Nitride", "Polymer", "Indium Phosphide"]
    instruments = ["Spectrometer", "Laser Communication Terminal", "Waveguide Sensor Array", "Photonic Signal Processor"]
    environments = ["Near Earth Deep Space", "Mars Transit", "Jovian System", "Outer Solar System"]
    effects = ["Spectral Drift", "Waveguide Misalignment", "Mechanical Cracking", "Coupling Loss"]
    strategies = ["Passive", "Active", "Hybrid"]

    df = pd.DataFrame({
        "material_name": np.random.choice(materials, n),
        "instrument": np.random.choice(instruments, n),
        "environment_location": np.random.choice(environments, n),
        "thermal_effect": np.random.choice(effects, n),
        "strategy_type": np.random.choice(strategies, n),
    })
    return df


@pytest.fixture
def trained_classifier(sample_df):
    """Return a classifier trained on the sample DataFrame."""
    clf = StrategyClassifier()
    clf.train(sample_df)
    return clf


class TestStrategyClassifier:
    """Test suite for StrategyClassifier. Author: A Taylor."""

    def test_prepare_features_output_shape(self, sample_df):
        """prepare_features should return DataFrame with correct shape."""
        clf = StrategyClassifier()
        encoded = clf.prepare_features(sample_df)
        assert encoded.shape[0] == len(sample_df)
        assert encoded.shape[1] == len(clf.FEATURE_COLS)

    def test_prediction_returns_valid_strategy(self, trained_classifier):
        """predict should return one of the valid strategy strings."""
        valid_strategies = {"Passive", "Active", "Hybrid"}
        result = trained_classifier.predict(
            "Silicon", "Spectrometer", "Mars Transit", "Spectral Drift"
        )
        assert result in valid_strategies

    def test_probability_dict_sums_to_one(self, trained_classifier):
        """predict_proba values should sum to approximately 1.0."""
        proba = trained_classifier.predict_proba(
            "Polymer", "Waveguide Sensor Array", "Jovian System", "Mechanical Cracking"
        )
        assert isinstance(proba, dict)
        total = sum(proba.values())
        assert abs(total - 1.0) < 1e-6

    def test_unseen_category_degrades_gracefully(self, trained_classifier):
        """Unseen category values must yield a prediction, not raise."""
        result = trained_classifier.predict(
            "Unobtanium", "Alien Scope", "Andromeda", "Quantum Drift"
        )
        assert result in {"Passive", "Active", "Hybrid"}
        proba = trained_classifier.predict_proba(
            "Unobtanium", "Alien Scope", "Andromeda", "Quantum Drift"
        )
        assert abs(sum(proba.values()) - 1.0) < 1e-6

    def test_predict_proba_batch_matches_single(self, trained_classifier, sample_df):
        """Batch probabilities must match the per-row path exactly."""
        subset = sample_df.head(5)
        batch = trained_classifier.predict_proba_batch(subset)
        assert len(batch) == len(subset)
        for (_, row), proba in zip(subset.iterrows(), batch):
            single = trained_classifier.predict_proba(
                row["material_name"], row["instrument"],
                row["environment_location"], row["thermal_effect"],
            )
            for cls in single:
                assert abs(single[cls] - proba[cls]) < 1e-9

    def test_save_load_roundtrip(self, trained_classifier):
        """Model should produce same predictions after save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pkl")
            trained_classifier.save(path)

            loaded = StrategyClassifier()
            loaded.load(path)

            original = trained_classifier.predict(
                "Indium Phosphide", "Photonic Signal Processor",
                "Outer Solar System", "Coupling Loss"
            )
            restored = loaded.predict(
                "Indium Phosphide", "Photonic Signal Processor",
                "Outer Solar System", "Coupling Loss"
            )
            assert original == restored


@pytest.fixture(scope="module")
def scenario_df():
    """Rows whose label depends on a numeric input the categories cannot see.

    The strategy is Hybrid on a cold chip and Passive on a warm one, whatever
    the categories are, so the categories alone are uninformative.
    """
    rng = np.random.default_rng(0)
    n = 600
    cold = rng.random(n) < 0.5
    return pd.DataFrame({
        "material_name": rng.choice(["Silicon", "Polymer"], n),
        "instrument": rng.choice(["Interferometer", "Infrared Spectrometer"], n),
        "environment_location": rng.choice(["Mars Transit", "Jovian System"], n),
        "thermal_effect": rng.choice(["drift", "cracking"], n),
        "set_point_k": np.where(cold, rng.uniform(60, 150, n), rng.uniform(273, 303, n)),
        "excursion_low_k": rng.uniform(40, 60, n),
        "excursion_high_k": rng.uniform(303, 320, n),
        "total_dose_krad": rng.uniform(1, 300, n),
        "wavelength_stability_required": rng.uniform(1e-7, 1e-4, n),
        "delta_n": rng.uniform(0, 0.1, n),  # computed column: must stay unused
        "strategy_type": np.where(cold, "Hybrid", "Passive"),
    })


@pytest.fixture(scope="module")
def scenario_classifier(scenario_df):
    """A classifier trained with the numeric scenario inputs."""
    clf = StrategyClassifier()
    clf.accuracy = clf.train(scenario_df)
    return clf


class TestScenarioInputs:
    """Numeric scenario inputs next to the categories. Author: A Taylor."""

    ARGS = ("Silicon", "Interferometer", "Mars Transit", "drift")

    def test_numeric_inputs_are_statable_values_only(self, scenario_classifier):
        """The model takes the five statable inputs, never a computed column."""
        assert scenario_classifier.numeric_cols == [
            "set_point_k", "excursion_low_k", "excursion_high_k",
            "total_dose_krad", "wavelength_stability_required",
        ]
        assert "delta_n" not in StrategyClassifier.NUMERIC_COLS

    def test_training_without_numeric_columns_uses_categories_only(self, trained_classifier):
        """Data without the scenario columns should give a category-only model."""
        assert trained_classifier.numeric_cols == []
        result = trained_classifier.predict(
            "Silicon", "Spectrometer", "Mars Transit", "Spectral Drift",
            scenario={"set_point_k": 120},
        )
        assert result in {"Passive", "Active", "Hybrid"}

    def test_scenario_input_changes_the_prediction(self, scenario_classifier):
        """The same categories should resolve differently for a cold and a warm chip."""
        cold = scenario_classifier.predict(*self.ARGS, scenario={"set_point_k": 90})
        warm = scenario_classifier.predict(*self.ARGS, scenario={"set_point_k": 295})
        assert (cold, warm) == ("Hybrid", "Passive")

    def test_reports_accuracy_with_and_without_inputs(self, scenario_classifier):
        """Training should report both holdout figures, and the inputs should help."""
        accuracy = scenario_classifier.accuracy
        assert accuracy["all_inputs"] > 0.95
        assert accuracy["categories_only"] < 0.75

    def test_missing_inputs_give_an_undecided_prediction(self, scenario_classifier):
        """With no numeric input the model should not lean hard either way."""
        proba = scenario_classifier.predict_proba(*self.ARGS)
        assert abs(sum(proba.values()) - 1.0) < 1e-6
        assert max(proba.values()) < 0.8
        same = scenario_classifier.predict_proba(
            *self.ARGS, scenario={"set_point_k": None, "total_dose_krad": "unknown"}
        )
        assert same == proba

    def test_batch_matches_single_with_scenario_inputs(
        self, scenario_classifier, scenario_df
    ):
        """The batch path should use the numeric columns like the per-row path."""
        subset = scenario_df.head(5)
        batch = scenario_classifier.predict_proba_batch(subset)
        for (_, row), proba in zip(subset.iterrows(), batch):
            single = scenario_classifier.predict_proba(
                row["material_name"], row["instrument"],
                row["environment_location"], row["thermal_effect"],
                scenario=row.to_dict(),
            )
            for cls in single:
                assert abs(single[cls] - proba[cls]) < 1e-6

    def test_save_load_keeps_scenario_inputs(self, scenario_classifier):
        """A reloaded model should still take the numeric inputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pkl")
            scenario_classifier.save(path)
            loaded = StrategyClassifier()
            loaded.load(path)
        assert loaded.numeric_cols == scenario_classifier.numeric_cols
        assert loaded.predict(*self.ARGS, scenario={"set_point_k": 90}) == "Hybrid"

    def test_model_saved_before_scenario_inputs_still_loads(self, trained_classifier):
        """A pickle without the numeric_cols entry should load as category-only."""
        import joblib

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "old.pkl")
            joblib.dump({
                "model": trained_classifier.model,
                "encoders": trained_classifier.encoders,
                "target_encoder": trained_classifier.target_encoder,
            }, path)
            loaded = StrategyClassifier()
            loaded.load(path)
        assert loaded.numeric_cols == []
        assert loaded.predict(
            "Silicon", "Spectrometer", "Mars Transit", "Spectral Drift",
            scenario={"set_point_k": 120},
        ) in {"Passive", "Active", "Hybrid"}
