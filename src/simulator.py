"""
Physics-based thermal drift simulator for deep-space photonic chips.

Author: A Taylor
"""

import math

# Room-temperature values near 1550 nm, as used by version 2 of the dataset.
# The dataset evaluates each coefficient at the chip's operating temperature;
# the simulator keeps one constant per material.
MATERIAL_PROPERTIES: dict[str, dict[str, float]] = {
    "Silicon": {
        "dn_dT": 1.87e-4,  # NASA GSFC CHARMS, Frey et al. 2006, 1.5 um at 295 K
        "alpha": 2.556e-6,  # Middelmann et al. 2015, 293 K
    },
    "Silicon Nitride": {
        "dn_dT": 2.45e-5,  # Arbabi and Goddard, Opt. Lett. 38, 3878 (2013)
        "alpha": 3.27e-6,  # Appl. Opt. 51, 7229 (2012), thin film
    },
    # SU-8 is the reference polymer. Its index falls as it warms.
    "Polymer": {
        "dn_dT": -1.21e-4,  # Polymers 16, 2297 (2024)
        "alpha": 5.2e-5,  # 52 ppm/K
    },
    "Indium Phosphide": {
        "dn_dT": 2.02e-4,  # Della Corte et al., Appl. Phys. Lett. 77, 1614 (2000)
        "alpha": 4.6e-6,
    },
}

# Keys match the dataset's environment_location values.
ENVIRONMENT_DELTA_T: dict[str, int] = {
    "Near Earth Deep Space": 120,
    "Mars Transit": 150,
    "Jovian System": 180,
    "Outer Solar System (beyond Saturn)": 240,
}

# Earlier names that are still accepted as input.
ENVIRONMENT_ALIASES: dict[str, str] = {
    "Outer Solar System": "Outer Solar System (beyond Saturn)",
}


def normalize_environment(environment: str) -> str:
    """Return the dataset's name for an environment.

    Args:
        environment: Environment name, possibly an earlier alias.

    Returns:
        The canonical name, or the input unchanged if it is not an alias.
    """
    return ENVIRONMENT_ALIASES.get(environment, environment)


class ThermalDriftSimulator:
    """Simulates thermal drift effects on photonic integrated circuits.

    Author: A Taylor
    """

    def _validate_material(self, material: str) -> None:
        """Validate that the material name is recognized.

        Args:
            material: Material name to validate.

        Raises:
            ValueError: If the material is not in MATERIAL_PROPERTIES.
        """
        if material not in MATERIAL_PROPERTIES:
            raise ValueError(
                f"Unknown material: {material}. "
                f"Valid materials: {list(MATERIAL_PROPERTIES.keys())}"
            )

    @staticmethod
    def _validate_delta_t(delta_T: float) -> float:
        """Validate that the temperature swing is a finite non-negative number.

        Args:
            delta_T: Temperature change in Kelvin.

        Returns:
            Validated temperature change as a float.

        Raises:
            ValueError: If delta_T is not finite or is negative.
        """
        value = float(delta_T)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"delta_T must be a finite non-negative number, got {delta_T!r}.")
        return value

    def compute_refractive_index_shift(self, material: str, delta_T: float) -> float:
        """Compute refractive index shift: delta_n = dn/dT * delta_T.

        Args:
            material: Material name (must be a key in MATERIAL_PROPERTIES).
            delta_T: Temperature change in Kelvin.

        Returns:
            Refractive index shift (float).

        Raises:
            ValueError: If the material is not recognized or delta_T is invalid.
        """
        self._validate_material(material)
        dt = self._validate_delta_t(delta_T)
        dn_dT = MATERIAL_PROPERTIES[material]["dn_dT"]
        return dn_dT * dt

    def compute_mechanical_strain(self, material: str, delta_T: float) -> float:
        """Compute mechanical strain: epsilon = alpha * delta_T.

        Args:
            material: Material name (must be a key in MATERIAL_PROPERTIES).
            delta_T: Temperature change in Kelvin.

        Returns:
            Mechanical strain (float).

        Raises:
            ValueError: If the material is not recognized or delta_T is invalid.
        """
        self._validate_material(material)
        dt = self._validate_delta_t(delta_T)
        alpha = MATERIAL_PROPERTIES[material]["alpha"]
        return alpha * dt

    def classify_risk(self, delta_n: float, strain: float) -> str:
        """Classify thermal risk based on refractive index shift and strain.

        Only the magnitudes matter, so a negative shift is rated like a
        positive one of the same size.

        Args:
            delta_n: Refractive index shift.
            strain: Mechanical strain.

        Returns:
            Risk level string: 'Low', 'Moderate', 'High', or 'Critical'.

        Raises:
            ValueError: If delta_n or strain is not finite.
        """
        if not (math.isfinite(delta_n) and math.isfinite(strain)):
            raise ValueError("delta_n and strain must be finite numbers.")
        if abs(delta_n) > 0.05 or abs(strain) > 5e-4:
            return "Critical"
        elif abs(delta_n) > 0.01 or abs(strain) > 2e-4:
            return "High"
        elif abs(delta_n) > 0.003 or abs(strain) > 5e-5:
            return "Moderate"
        else:
            return "Low"

    def evaluate(
        self, material: str, environment: str, delta_T: float | None = None
    ) -> dict:
        """Run a full thermal evaluation for a material-environment combination.

        Args:
            material: Material name.
            environment: Environment name (used to look up default delta_T).
                An earlier alias is replaced by the dataset's name.
            delta_T: Optional temperature change override in Kelvin.

        Returns:
            Dict with keys: material, environment, delta_T, delta_n, strain,
            risk, recommended_strategy_hint. delta_n is negative for a
            material whose index falls as it warms.
        """
        environment = normalize_environment(environment)
        if delta_T is None:
            if environment not in ENVIRONMENT_DELTA_T:
                raise ValueError(
                    f"Unknown environment: {environment}. "
                    f"Valid environments: {list(ENVIRONMENT_DELTA_T.keys())}"
                )
            delta_T = ENVIRONMENT_DELTA_T[environment]
        else:
            delta_T = self._validate_delta_t(delta_T)

        delta_n = self.compute_refractive_index_shift(material, delta_T)
        strain = self.compute_mechanical_strain(material, delta_T)
        risk = self.classify_risk(delta_n, strain)

        if risk == "Critical":
            strategy_hint = "Hybrid"
        elif risk == "High":
            strategy_hint = "Active"
        elif risk == "Moderate":
            strategy_hint = "Passive"
        else:
            strategy_hint = "Passive"

        return {
            "material": material,
            "environment": environment,
            "delta_T": delta_T,
            "delta_n": delta_n,
            "strain": strain,
            "risk": risk,
            "recommended_strategy_hint": strategy_hint,
        }

    @staticmethod
    def get_all_materials() -> list[str]:
        """Return a list of all supported material names.

        Returns:
            List of material name strings.
        """
        return list(MATERIAL_PROPERTIES.keys())

    @staticmethod
    def get_all_environments() -> list[str]:
        """Return a list of all supported environment names.

        Returns:
            List of environment name strings.
        """
        return list(ENVIRONMENT_DELTA_T.keys())
