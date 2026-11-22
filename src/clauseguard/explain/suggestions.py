"""Template action suggestions (``configs/suggestions.yaml``) for high-severity clauses."""

from __future__ import annotations

from functools import cache

from pydantic import BaseModel, ConfigDict, Field

from clauseguard.config import _read_yaml, load_taxonomy

CONFIG_FILE = "suggestions.yaml"


class SuggestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[str] = Field(min_length=1)
    points: list[str] = Field(min_length=1)


class SuggestionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: SuggestionSpec
    labels: dict[str, SuggestionSpec] = Field(default_factory=dict)


@cache
def load_suggestions() -> SuggestionConfig:
    config = SuggestionConfig.model_validate(_read_yaml(CONFIG_FILE))
    unknown = set(config.labels) - set(load_taxonomy().labels)
    if unknown:
        raise ValueError(f"{CONFIG_FILE}: unknown labels {sorted(unknown)}")
    return config


def template_suggestions(label: str) -> tuple[list[str], list[str]]:
    """(questions, points) for a clause whose primary label is ``label``."""
    config = load_suggestions()
    spec = config.labels.get(label, config.default)
    return list(spec.questions), list(spec.points)
