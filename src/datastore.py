"""
Thermal scenario data store — retrieval over the deep-space thermal dataset.

Provides the knowledge layer that the ThermalAgent queries instead of relying
on a fine-tuned model. Scenarios from the HuggingFace dataset are indexed with
TF-IDF vectors and retrieved by cosine similarity.

The store is intentionally backend-agnostic: the same ``query`` interface can
be backed by a managed vector store (e.g. Amazon Bedrock Knowledge Bases) in
production by swapping the implementation, without changing the agent or tools.

Author: A Taylor
"""

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.dataset import SCENARIO_COLUMNS, clean_scenario

logger = logging.getLogger(__name__)

# Columns combined into the searchable text for each scenario.
TEXT_COLUMNS = ["instrument", "material_name", "environment_location", "thermal_effect"]
# Columns surfaced back to the agent in retrieval results.
# The scenario values show the conditions under which each strategy was chosen.
RESULT_COLUMNS = TEXT_COLUMNS + [
    "strategy_type",
    "strategy_description",
    "set_point_k",
    "excursion_low_k",
    "excursion_high_k",
    "total_dose_krad",
    "wavelength_stability_required",
]
# Text similarities closer than this count as a tie.
TIE_TOLERANCE = 1e-9
# Distance charged for a scenario value the stored row does not have.
UNKNOWN_DISTANCE = 0.5


class ThermalDataStore:
    """Retrievable store of thermal mitigation scenarios.

    Indexes scenario records with TF-IDF and returns the most similar prior
    scenarios for a free-text query. Acts as the agent's knowledge base.

    Many stored scenarios share the same instrument, material, environment
    and thermal effect, so they match a query equally well as text. When the
    caller also states operating conditions (set point, temperature limits,
    dose, required stability), equally similar scenarios are ordered by how
    close their conditions are. Without them, ties keep the dataset's order.

    Author: A Taylor
    """

    def __init__(self):
        """Initialize an empty data store."""
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        self.records = None  # list[dict] of scenario metadata
        # Operating conditions per record, as each value's percentile within
        # its column (NaN where missing), and the sorted values they came from.
        self.scenario_percentiles = None
        self.scenario_sorted = None

    @staticmethod
    def _texts_from_df(df):
        """Build the searchable text for every row with vectorized string ops.

        Args:
            df: DataFrame containing some or all of the TEXT_COLUMNS.

        Returns:
            List of descriptive strings, one per row.
        """
        combined = None
        for col in TEXT_COLUMNS:
            if col not in df.columns:
                continue
            part = df[col].fillna("").astype(str).replace("nan", "", regex=False)
            combined = part if combined is None else combined + " " + part
        if combined is None:
            return [""] * len(df)
        # Collapse the extra whitespace left by empty fields.
        return combined.str.split().str.join(" ").tolist()

    @staticmethod
    def _percentile(sorted_values, values):
        """Return the position of values within a sorted column, from 0 to 1.

        Percentiles make the five conditions comparable: a dose spanning three
        decades and a temperature spanning 250 K both become a 0-to-1 scale.
        Equal values always get the same percentile.
        """
        if len(sorted_values) == 0:
            return np.full(np.shape(values), np.nan)
        left = np.searchsorted(sorted_values, values, side="left")
        right = np.searchsorted(sorted_values, values, side="right")
        return (left + right) / (2.0 * len(sorted_values))

    def _index_scenarios(self, df):
        """Store each record's operating conditions for tie-breaking."""
        self.scenario_sorted = []
        percentiles = np.full((len(df), len(SCENARIO_COLUMNS)), np.nan)
        for j, col in enumerate(SCENARIO_COLUMNS):
            if col not in df.columns:
                self.scenario_sorted.append(np.empty(0))
                continue
            values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            known = np.isfinite(values)
            sorted_values = np.sort(values[known])
            self.scenario_sorted.append(sorted_values)
            percentiles[known, j] = self._percentile(sorted_values, values[known])
        self.scenario_percentiles = percentiles

    def _usable_scenario(self, scenario):
        """Return the stated conditions this store can compare, as {column index: value}."""
        if self.scenario_percentiles is None:
            return {}
        cleaned = clean_scenario(scenario)
        return {
            j: cleaned[col]
            for j, col in enumerate(SCENARIO_COLUMNS)
            if col in cleaned and len(self.scenario_sorted[j]) > 0
        }

    def _scenario_distance(self, usable, indices):
        """Mean percentile distance between the stated conditions and some records.

        Args:
            usable: Result of _usable_scenario (must not be empty).
            indices: Record indices to score.

        Returns:
            Array of distances from 0 (same conditions) to 1, one per index.
        """
        total = np.zeros(len(indices))
        for j, value in usable.items():
            stored = self.scenario_percentiles[indices, j]
            gap = np.abs(stored - self._percentile(self.scenario_sorted[j], value))
            total += np.where(np.isnan(stored), UNKNOWN_DISTANCE, gap)
        # Rounded so equal gaps tie exactly instead of on floating-point noise.
        return np.round(total / len(usable), 9)

    def _rank(self, scores, top_k, usable):
        """Pick the top_k records: best text match first, then closest conditions.

        Args:
            scores: Text similarity of the query to every record.
            top_k: Number of records to return.
            usable: Result of _usable_scenario; empty for text-only ranking.

        Returns:
            Tuple of (record indices in rank order, their scenario distances
            or None when no conditions were compared).
        """
        if top_k <= 0 or scores.shape[0] == 0:
            return np.empty(0, dtype=int), None
        top_k = min(top_k, scores.shape[0])
        # Everything that could make the cut, including all records tied with
        # the last place. A partition (O(n)) finds the cut-off score.
        cutoff = np.partition(scores, -top_k)[-top_k]
        candidates = np.flatnonzero(scores >= cutoff - TIE_TOLERANCE)
        tie_group = -np.round(scores[candidates] / TIE_TOLERANCE)
        distance = self._scenario_distance(usable, candidates) if usable else None
        # Last key sorts first: text match, then conditions, then dataset order.
        keys = (candidates, tie_group) if distance is None else (candidates, distance, tie_group)
        order = np.lexsort(keys)[:top_k]
        return candidates[order], (None if distance is None else distance[order])

    def _hits(self, scores, top_k, usable):
        """Build the result records for one query."""
        indices, distances = self._rank(scores, top_k, usable)
        hits = []
        for position, idx in enumerate(indices):
            record = dict(self.records[idx])
            record["similarity"] = float(scores[idx])
            if distances is not None:
                record["scenario_match"] = round(1.0 - float(distances[position]), 4)
            hits.append(record)
        return hits

    def build(self, df):
        """Build the TF-IDF index from a DataFrame of scenarios.

        Args:
            df: DataFrame containing at least the TEXT_COLUMNS.

        Returns:
            self, to allow chaining.

        Raises:
            ValueError: If df is None or empty.
        """
        if df is None or len(df) == 0:
            raise ValueError("Cannot build data store from an empty DataFrame.")
        texts = self._texts_from_df(df)
        self.matrix = self.vectorizer.fit_transform(texts)

        available = [c for c in RESULT_COLUMNS if c in df.columns]
        self.records = df[available].to_dict(orient="records")
        self._index_scenarios(df)
        logger.info("Built data store index over %d scenarios", len(self.records))
        return self

    def query(self, text, top_k=3, scenario=None):
        """Retrieve the most similar scenarios for a free-text query.

        Args:
            text: Free-text description of the scenario to match.
            top_k: Number of scenarios to return.
            scenario: Optional dict with any of the operating conditions in
                src.dataset.SCENARIO_COLUMNS. Scenarios that match the text
                equally well are then ordered by how close their conditions
                are, and each result carries a 'scenario_match' from 0 to 1.

        Returns:
            List of dicts, each a scenario record plus a 'similarity' score,
            sorted by descending similarity.

        Raises:
            RuntimeError: If the store has not been built or loaded.
        """
        if self.matrix is None or self.records is None:
            raise RuntimeError("Data store is empty. Call build() or load() first.")
        if top_k <= 0:
            return []

        query_vec = self.vectorizer.transform([text])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        return self._hits(scores, top_k, self._usable_scenario(scenario))

    def query_batch(self, texts, top_k=3, chunk_size=256, scenarios=None):
        """Retrieve similar scenarios for many queries in vectorized chunks.

        Each chunk is a single sparse matrix product against the index —
        orders of magnitude faster than repeated query() calls when building
        SFT traces. chunk_size bounds the dense score block held in memory.

        Args:
            texts: List of free-text scenario descriptions.
            top_k: Number of scenarios to return per query.
            chunk_size: Number of queries scored per chunk.
            scenarios: Optional list, one entry per text, of operating
                conditions as accepted by query().

        Returns:
            List with one entry per query, each a list of scenario dicts with
            'similarity' scores sorted by descending similarity.

        Raises:
            RuntimeError: If the store has not been built or loaded.
            ValueError: If chunk_size is not a positive integer, or scenarios
                does not have one entry per text.
        """
        if self.matrix is None or self.records is None:
            raise RuntimeError("Data store is empty. Call build() or load() first.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if scenarios is not None and len(scenarios) != len(texts):
            raise ValueError("scenarios must have one entry per text.")
        if top_k <= 0:
            return [[] for _ in texts]

        results = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start:start + chunk_size]
            query_mat = self.vectorizer.transform(chunk)
            score_block = cosine_similarity(query_mat, self.matrix)
            for offset, scores in enumerate(score_block):
                scenario = scenarios[start + offset] if scenarios is not None else None
                results.append(self._hits(scores, top_k, self._usable_scenario(scenario)))
        return results

    def save(self, path):
        """Persist the built index to disk.

        Args:
            path: File path for the saved index.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "records": self.records,
                "scenario_percentiles": self.scenario_percentiles,
                "scenario_sorted": self.scenario_sorted,
            },
            path,
        )
        logger.info("Data store saved to %s", path)

    def load(self, path):
        """Load a previously built index from disk.

        Args:
            path: File path of the saved index.

        Returns:
            self, to allow chaining.
        """
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]
        self.records = data["records"]
        # An index saved before scenario ranking existed ranks by text only.
        self.scenario_percentiles = data.get("scenario_percentiles")
        self.scenario_sorted = data.get("scenario_sorted")
        logger.info("Data store loaded from %s (%d scenarios)", path, len(self.records))
        return self

    @classmethod
    def from_huggingface(cls, dataset_name=None, split="train", revision=None):
        """Build a data store directly from a HuggingFace dataset.

        Args:
            dataset_name: HuggingFace dataset identifier. Defaults to the
                HF_DATASET env var or the project default.
            split: Dataset split to load.
            revision: Dataset commit to load. Defaults to HF_DATASET_REVISION
                or the revision pinned in src/dataset.py.

        Returns:
            A built ThermalDataStore.
        """
        from src.dataset import load_scenarios  # lazy: needs the datasets library

        return cls().build(load_scenarios(dataset_name, revision=revision, split=split))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
    parser = argparse.ArgumentParser(
        description="Build the thermal scenario data store. Author: A Taylor"
    )
    parser.add_argument("--dataset", type=str, default=None, help="HuggingFace dataset id")
    parser.add_argument("--revision", type=str, default=None,
                        help="Dataset commit (defaults to the pinned revision)")
    parser.add_argument("--save_path", type=str, default="results/thermal_datastore.pkl")
    args = parser.parse_args()

    store = ThermalDataStore.from_huggingface(args.dataset, revision=args.revision)
    store.save(args.save_path)
    logger.info("Done — data store saved to %s", args.save_path)
