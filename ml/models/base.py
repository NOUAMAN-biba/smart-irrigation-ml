"""Model specification base contracts (Phase 2 ready)."""

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for a controlled Scikit-learn / XGBoost model."""

    key: str
    display_name: str
    family: str
    estimator_name: str
    description: str
    requires_scaling: bool
    default_hyperparameters: dict[str, Any] = field(default_factory=dict)
    search_space: dict[str, list[Any]] = field(default_factory=dict)
    builder: Callable[[dict[str, Any] | None], Any] | None = None

    def build_unfitted_pipeline(self, overrides: dict[str, Any] | None = None) -> Any:
        """Instantiate an unfitted Pipeline for chronological training or CV."""
        if self.builder is None:
            raise NotImplementedError(f"No builder registered for {self.key}")
        params = dict(self.default_hyperparameters)
        if overrides:
            params.update(overrides)
        return self.builder(params)
