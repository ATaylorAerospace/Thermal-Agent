"""
Tests for the physics-based thermal drift simulator.

Author: A Taylor
"""

import math

import pytest

from src.simulator import (
    ENVIRONMENT_DELTA_T,
    MATERIAL_PROPERTIES,
    ThermalDriftSimulator,
    normalize_environment,
)


@pytest.fixture
def simulator():
    """Return a ThermalDriftSimulator instance."""
    return ThermalDriftSimulator()


class TestThermalDriftSimulator:
    """Test suite for ThermalDriftSimulator. Author: A Taylor."""

    def test_all_materials_return_valid_dict(self, simulator):
        """Each material-environment combination should return a valid result dict."""
        for material in simulator.get_all_materials():
            for environment in simulator.get_all_environments():
                result = simulator.evaluate(material, environment)
                assert isinstance(result, dict)
                assert "delta_n" in result
                assert "strain" in result
                assert "risk" in result
                assert "recommended_strategy_hint" in result
                assert isinstance(result["delta_n"], float)
                assert isinstance(result["strain"], float)

    def test_risk_classification_low(self, simulator):
        """Small delta_T should produce Low risk for Silicon Nitride."""
        result = simulator.evaluate("Silicon Nitride", "Near Earth Deep Space", delta_T=1)
        assert result["risk"] == "Low"

    def test_risk_classification_boundaries(self, simulator):
        """Verify risk increases with larger temperature swings."""
        risks_seen = set()
        for dt in [1, 50, 200, 1000]:
            result = simulator.evaluate("Indium Phosphide", "Outer Solar System", delta_T=dt)
            risks_seen.add(result["risk"])
        # With extreme delta_T we should see at least two different risk levels
        assert len(risks_seen) >= 2

    def test_environment_delta_t_lookup(self, simulator):
        """Default delta_T should match ENVIRONMENT_DELTA_T values."""
        for env, expected_dt in ENVIRONMENT_DELTA_T.items():
            result = simulator.evaluate("Silicon", env)
            assert result["delta_T"] == expected_dt

    def test_invalid_material_raises_value_error(self, simulator):
        """Unknown material should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown material"):
            simulator.evaluate("Unobtanium", "Mars Transit")

    def test_invalid_environment_raises_value_error(self, simulator):
        """Unknown environment with no delta_T override should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown environment"):
            simulator.evaluate("Silicon", "Alpha Centauri")

    def test_custom_delta_t_override(self, simulator):
        """Custom delta_T should override the environment default."""
        result = simulator.evaluate("Silicon", "Near Earth Deep Space", delta_T=500)
        assert result["delta_T"] == 500

    def test_refractive_index_shift_formula(self, simulator):
        """Verify delta_n = dn/dT * delta_T."""
        material = "Silicon"
        delta_T = 100
        expected = MATERIAL_PROPERTIES[material]["dn_dT"] * delta_T
        actual = simulator.compute_refractive_index_shift(material, delta_T)
        assert abs(actual - expected) < 1e-12

    def test_mechanical_strain_formula(self, simulator):
        """Verify strain = alpha * delta_T."""
        material = "Polymer"
        delta_T = 200
        expected = MATERIAL_PROPERTIES[material]["alpha"] * delta_T
        actual = simulator.compute_mechanical_strain(material, delta_T)
        assert abs(actual - expected) < 1e-12

    @pytest.mark.parametrize("bad_dt", [-10.0, math.nan, math.inf, -math.inf])
    def test_invalid_delta_t_raises_value_error(self, simulator, bad_dt):
        """Negative or non-finite delta_T must raise ValueError."""
        with pytest.raises(ValueError, match="delta_T must be a finite non-negative"):
            simulator.evaluate("Silicon", "Mars Transit", delta_T=bad_dt)
        with pytest.raises(ValueError, match="delta_T must be a finite non-negative"):
            simulator.compute_refractive_index_shift("Silicon", bad_dt)
        with pytest.raises(ValueError, match="delta_T must be a finite non-negative"):
            simulator.compute_mechanical_strain("Silicon", bad_dt)

    def test_classify_risk_rejects_nan(self, simulator):
        """Non-finite delta_n or strain must raise ValueError instead of returning Low."""
        with pytest.raises(ValueError, match="finite numbers"):
            simulator.classify_risk(math.nan, 0.0)
        with pytest.raises(ValueError, match="finite numbers"):
            simulator.classify_risk(0.0, math.inf)

    def test_material_constants_match_dataset_sources(self):
        """Constants should be the sourced room-temperature values of dataset v2."""
        expected = {
            "Silicon": (1.87e-4, 2.556e-6),
            "Silicon Nitride": (2.45e-5, 3.27e-6),
            "Polymer": (-1.21e-4, 5.2e-5),
            "Indium Phosphide": (2.02e-4, 4.6e-6),
        }
        assert set(MATERIAL_PROPERTIES) == set(expected)
        for material, (dn_dt, alpha) in expected.items():
            assert MATERIAL_PROPERTIES[material]["dn_dT"] == pytest.approx(dn_dt)
            assert MATERIAL_PROPERTIES[material]["alpha"] == pytest.approx(alpha)

    def test_negative_thermo_optic_coefficient_is_rated_by_magnitude(self, simulator):
        """The polymer's index falls as it warms; risk must follow the magnitude."""
        result = simulator.evaluate("Polymer", "Mars Transit", delta_T=1)
        assert result["delta_n"] == pytest.approx(-1.21e-4)
        assert simulator.classify_risk(-0.06, 0.0) == simulator.classify_risk(0.06, 0.0)
        assert simulator.classify_risk(-0.06, 0.0) == "Critical"

    def test_polymer_is_critical_in_every_environment(self, simulator):
        """A 52 ppm/K expansion exceeds the strain threshold at every default swing."""
        for environment in simulator.get_all_environments():
            assert simulator.evaluate("Polymer", environment)["risk"] == "Critical"

    def test_environment_names_match_dataset(self, simulator):
        """Environment names should be the dataset's environment_location values."""
        assert simulator.get_all_environments() == [
            "Near Earth Deep Space",
            "Mars Transit",
            "Jovian System",
            "Outer Solar System (beyond Saturn)",
        ]

    def test_earlier_environment_name_is_still_accepted(self, simulator):
        """The pre-v2 name should resolve to the dataset's name."""
        assert normalize_environment("Outer Solar System") == (
            "Outer Solar System (beyond Saturn)"
        )
        assert normalize_environment("Mars Transit") == "Mars Transit"
        result = simulator.evaluate("Silicon", "Outer Solar System")
        assert result["environment"] == "Outer Solar System (beyond Saturn)"
        assert result["delta_T"] == 240
