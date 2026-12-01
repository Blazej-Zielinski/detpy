from enum import Enum


class PUpdateStrategy(Enum):
    """Linear schedule for the current-to-pBest fraction p(nfes)."""
    DECREASING = "decreasing"
    INCREASING = "increasing"
