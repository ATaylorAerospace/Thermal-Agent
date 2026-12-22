"""
Source dataset and pinned revision for the Thermal Advisor.

Every component that reads the HuggingFace dataset goes through this module,
so the data store, the classifier, and the fine-tuning traces are all built
from the same commit of the data and a rebuild gives the same artifacts.

Author: A Taylor
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "Taylor658/deep-space-optical-chip-thermal-dataset"

# Version 2: 40,000 distinct rows, 26 columns, rule-derived strategy label.
DATASET_REVISION = "dbd0c44c5ed7777ec12f74d0b6df0cd61dc97fa5"
# Version 1, kept so an old result can be reproduced.
DATASET_V1_REVISION = "58c9ade174a0bcfdad860428973e4ee5f15f2fd5"


def resolve_dataset(name=None, revision=None):
    """Work out which dataset and which revision of it to load.

    The name comes from the argument, then the HF_DATASET environment
    variable, then the project default. The revision comes from the argument,
    then HF_DATASET_REVISION, then the pinned revision. The pin belongs to the
    project's own dataset, so another dataset loads its latest revision unless
    one is given.

    Args:
        name: HuggingFace dataset id, or None for the configured default.
        revision: Commit hash, branch, or tag, or None for the configured pin.

    Returns:
        Tuple of (dataset name, revision or None for the latest).
    """
    name = name or os.getenv("HF_DATASET") or DEFAULT_DATASET
    revision = revision or os.getenv("HF_DATASET_REVISION")
    if not revision and name == DEFAULT_DATASET:
        revision = DATASET_REVISION
    return name, revision or None


def load_scenarios(name=None, revision=None, split="train"):
    """Load the scenario dataset as a pandas DataFrame.

    Args:
        name: HuggingFace dataset id, or None for the configured default.
        revision: Commit hash, branch, or tag, or None for the configured pin.
        split: Dataset split to load.

    Returns:
        DataFrame with one scenario per row.
    """
    from datasets import load_dataset  # optional/heavy dependency

    name, revision = resolve_dataset(name, revision)
    logger.info(
        "Loading dataset from HuggingFace: %s (revision %s)", name, revision or "latest"
    )
    return load_dataset(name, split=split, revision=revision).to_pandas()
