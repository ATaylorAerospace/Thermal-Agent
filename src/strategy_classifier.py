"""
XGBoost classifier for Passive/Active/Hybrid strategy prediction.

Author: A Taylor
"""

import argparse
import logging
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.dataset import SCENARIO_COLUMNS, clean_scenario

logger = logging.getLogger(__name__)


class StrategyClassifier:
    """XGBoost-based classifier for thermal mitigation strategy prediction.

    Predicts Passive, Active, or Hybrid strategies from the material,
    instrument, environment, and thermal effect, plus any of the numeric
    scenario inputs (set point, temperature excursion, dose, required
    stability) that are known.

    The numeric inputs are used when the training data has them. Training
    then also sees copies of each row with numeric inputs hidden, so a
    prediction stays meaningful when only some of them, or none, are given.

    Author: A Taylor
    """

    FEATURE_COLS: ClassVar[list[str]] = [
        "material_name",
        "instrument",
        "environment_location",
        "thermal_effect",
    ]
    # Optional numeric inputs; a missing one is passed to XGBoost as NaN.
    NUMERIC_COLS: ClassVar[list[str]] = list(SCENARIO_COLUMNS)
    # Chance that a numeric input is hidden in the partly masked training copy.
    MASK_PROBABILITY: ClassVar[float] = 0.5

    def __init__(self):
        """Initialize the classifier and label encoders."""
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
        )
        self.encoders = {col: LabelEncoder() for col in self.FEATURE_COLS}
        self.target_encoder = LabelEncoder()
        # The NUMERIC_COLS the fitted model takes (those in its training data).
        self.numeric_cols = []
        self._is_fitted = False

    def _check_is_fitted(self):
        """Verify the classifier has been trained or loaded before prediction.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Classifier is not fitted. Call train() or load() before predict()."
            )

    def prepare_features(self, df):
        """Fit the label encoders and encode categorical columns for training.

        Warning:
            This FITS the encoders on ``df`` — it is intended for the training
            path only. Calling it on a loaded/fitted classifier overwrites the
            fitted encoders; use ``_encode_features`` semantics (via
            ``predict``/``predict_proba``) for inference instead.

        Args:
            df: DataFrame with raw categorical features, and optionally some
                of the NUMERIC_COLS.

        Returns:
            DataFrame with the encoded categorical features, followed by the
            numeric scenario columns that ``df`` has.
        """
        encoded = pd.DataFrame(index=df.index)
        for col in self.FEATURE_COLS:
            if col in df.columns:
                encoded[col] = self.encoders[col].fit_transform(df[col])
            else:
                logger.warning("Column %s not found in DataFrame", col)
                encoded[col] = 0
        self.numeric_cols = [col for col in self.NUMERIC_COLS if col in df.columns]
        for col in self.numeric_cols:
            encoded[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        return encoded

    def _encode_features(self, df):
        """Transform features using already-fitted encoders.

        Category values not seen during training map to the sentinel code -1
        instead of raising, so novel-but-reasonable inputs degrade to a
        best-effort prediction rather than a tool error. A numeric scenario
        input that is absent or not a number becomes NaN, which the model
        reads as "not given".
        """
        encoded = pd.DataFrame(index=df.index)
        for col in self.FEATURE_COLS:
            if col in df.columns:
                classes = pd.Index(self.encoders[col].classes_)
                encoded[col] = classes.get_indexer(df[col])
            else:
                encoded[col] = 0
        for col in self.numeric_cols:
            if col in df.columns:
                encoded[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            else:
                encoded[col] = np.nan
        return encoded

    def _with_hidden_inputs(self, X, y):
        """Add training copies in which numeric scenario inputs are hidden.

        A model trained only on complete rows has never seen a missing value
        and predicts poorly when one is left out. Two copies are added: one
        with every numeric input hidden, and one with each hidden at random.

        Args:
            X: Encoded training features.
            y: Encoded training labels.

        Returns:
            Tuple of (features, labels) three times the original length, or
            the inputs unchanged when the model has no numeric inputs.
        """
        if not self.numeric_cols:
            return X, y
        none_given = X.copy()
        none_given[self.numeric_cols] = np.nan
        rng = np.random.default_rng(42)
        hidden = rng.random((len(X), len(self.numeric_cols))) < self.MASK_PROBABILITY
        some_given = X.copy()
        some_given[self.numeric_cols] = some_given[self.numeric_cols].mask(hidden)
        return (
            pd.concat([X, none_given, some_given], ignore_index=True),
            np.concatenate([y, y, y]),
        )

    def _row(self, material, instrument, environment, thermal_effect, scenario):
        """Build the one-row DataFrame for a single prediction."""
        row = {
            "material_name": material,
            "instrument": instrument,
            "environment_location": environment,
            "thermal_effect": thermal_effect,
        }
        row.update(clean_scenario(scenario))
        return pd.DataFrame([row])

    def train(self, df):
        """Fit the classifier on the provided DataFrame.

        Holds out 20% of the rows and reports accuracy on them. When the model
        has numeric scenario inputs it reports two figures: with every input
        given, and with only the four categories given.

        Args:
            df: DataFrame with feature columns and 'strategy_type' target.

        Returns:
            Dict of holdout accuracies: 'all_inputs', and 'categories_only'
            when the model has numeric scenario inputs.
        """
        logger.info("Preparing features for %d samples", len(df))
        X = self.prepare_features(df)
        y = self.target_encoder.fit_transform(df["strategy_type"])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_fit, y_fit = self._with_hidden_inputs(X_train, y_train)

        logger.info("Training XGBoost classifier...")
        self.model.fit(X_fit, y_fit)
        self._is_fitted = True

        y_pred = self.model.predict(X_test)
        target_names = self.target_encoder.classes_

        report = classification_report(y_test, y_pred, target_names=target_names)
        logger.info("Classification Report:\n%s", report)
        print(report)

        cm = confusion_matrix(y_test, y_pred)
        logger.info("Confusion Matrix:\n%s", cm)

        accuracy = {"all_inputs": float((y_pred == y_test).mean())}
        if self.numeric_cols:
            categories_only = X_test.copy()
            categories_only[self.numeric_cols] = np.nan
            accuracy["categories_only"] = float(
                (self.model.predict(categories_only) == y_test).mean()
            )
            summary = (
                f"Holdout accuracy: {accuracy['all_inputs']:.1%} with every scenario "
                f"input given, {accuracy['categories_only']:.1%} with the four "
                "categories only."
            )
        else:
            summary = f"Holdout accuracy: {accuracy['all_inputs']:.1%}."
        logger.info(summary)
        print(summary)
        return accuracy

    def predict(self, material, instrument, environment, thermal_effect, scenario=None):
        """Predict strategy for a single input combination.

        Args:
            material: Chip material name.
            instrument: Instrument name.
            environment: Environment location.
            thermal_effect: Thermal effect type.
            scenario: Optional dict with any of the NUMERIC_COLS.

        Returns:
            Predicted strategy string.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._check_is_fitted()
        row = self._row(material, instrument, environment, thermal_effect, scenario)
        pred = self.model.predict(self._encode_features(row))
        return self.target_encoder.inverse_transform(pred)[0]

    def predict_proba(
        self, material, instrument, environment, thermal_effect, scenario=None
    ):
        """Predict strategy probabilities for a single input combination.

        Args:
            material: Chip material name.
            instrument: Instrument name.
            environment: Environment location.
            thermal_effect: Thermal effect type.
            scenario: Optional dict with any of the NUMERIC_COLS (set point,
                excursion limits, dose, required stability). Values the model
                was not trained on are ignored.

        Returns:
            Dict mapping strategy name to probability. These are the model's
            raw softmax outputs; no calibration step is applied.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._check_is_fitted()
        row = self._row(material, instrument, environment, thermal_effect, scenario)
        proba = self.model.predict_proba(self._encode_features(row))[0]
        classes = self.target_encoder.classes_
        return {cls: float(p) for cls, p in zip(classes, proba)}

    def predict_proba_batch(self, df):
        """Predict strategy probabilities for a batch of inputs at once.

        One vectorized XGBoost call for the whole DataFrame — orders of
        magnitude faster than per-row predict_proba when building SFT traces.

        Args:
            df: DataFrame containing the FEATURE_COLS columns, and optionally
                some of the NUMERIC_COLS.

        Returns:
            List of dicts (one per row, in order) mapping strategy name to
            probability.

        Raises:
            RuntimeError: If the model has not been fitted.
        """
        self._check_is_fitted()
        X = self._encode_features(df)
        proba = self.model.predict_proba(X)
        classes = self.target_encoder.classes_
        return [
            {cls: float(p) for cls, p in zip(classes, row)} for row in proba
        ]

    def save(self, path):
        """Save the trained model and encoders to disk.

        Args:
            path: File path for the saved model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "encoders": self.encoders,
            "target_encoder": self.target_encoder,
            "numeric_cols": self.numeric_cols,
        }, path)
        logger.info("Model saved to %s", path)

    def load(self, path):
        """Load a trained model and encoders from disk.

        Args:
            path: File path of the saved model.
        """
        data = joblib.load(path)
        self.model = data["model"]
        self.encoders = data["encoders"]
        self.target_encoder = data["target_encoder"]
        # Models saved before the scenario inputs existed take categories only.
        self.numeric_cols = data.get("numeric_cols", [])
        self._is_fitted = True
        logger.info("Model loaded from %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
    parser = argparse.ArgumentParser(description="Strategy classifier training. Author: A Taylor")
    parser.add_argument("--dataset", type=str, default=None, help="HuggingFace dataset id")
    parser.add_argument("--revision", type=str, default=None,
                        help="Dataset commit (defaults to the pinned revision)")
    parser.add_argument("--save_path", type=str, default="results/strategy_classifier.pkl")
    args = parser.parse_args()

    from src.dataset import load_scenarios  # lazy: needs the datasets library

    df = load_scenarios(args.dataset, revision=args.revision)

    classifier = StrategyClassifier()
    classifier.train(df)
    classifier.save(args.save_path)
    logger.info("Done — model saved to %s", args.save_path)
