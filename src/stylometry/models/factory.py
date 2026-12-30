"""Build a model from its short name (used by the command line)."""

from collections.abc import Callable

from stylometry.models.base import StyleModel
from stylometry.models.delta import BurrowsDelta
from stylometry.models.ensemble import StackingModel, VotingModel
from stylometry.models.random_forest import RandomForestModel
from stylometry.models.svm_model import SVMModel
from stylometry.models.transformer import TransformerModel
from stylometry.models.xgboost_model import XGBoostModel


def _members(seed: int) -> list[tuple[str, StyleModel]]:
    return [
        ("svm", SVMModel(random_state=seed)),
        ("forest", RandomForestModel(random_state=seed)),
        ("delta", BurrowsDelta("cosine")),
    ]


_BUILDERS: dict[str, Callable[[int], StyleModel]] = {
    "delta": lambda seed: BurrowsDelta(),
    "cosine-delta": lambda seed: BurrowsDelta("cosine"),
    "eder-delta": lambda seed: BurrowsDelta("eder"),
    "svm": lambda seed: SVMModel(random_state=seed),
    "svm-rbf": lambda seed: SVMModel("rbf", C=10.0, random_state=seed),
    "random-forest": lambda seed: RandomForestModel(random_state=seed),
    "xgboost": lambda seed: XGBoostModel(random_state=seed),
    "voting": lambda seed: VotingModel(_members(seed)),
    "stacking": lambda seed: StackingModel(_members(seed), random_state=seed),
    "transformer": lambda seed: TransformerModel(random_state=seed),
}

MODEL_NAMES: tuple[str, ...] = tuple(_BUILDERS)


def create_model(name: str, seed: int = 0) -> StyleModel:
    """Return an unfitted model with default settings.

    Raises:
        ValueError: If ``name`` is not one of :data:`MODEL_NAMES`.
    """
    if name not in _BUILDERS:
        raise ValueError(f"unknown model {name!r}, choose from {', '.join(MODEL_NAMES)}")
    return _BUILDERS[name](seed)
