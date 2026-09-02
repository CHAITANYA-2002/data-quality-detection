"""Declarative data contract for the housing dataset.

The contract is the single source of truth for tier 1 validation, for the
corruption injectors and for feature extraction. Bounds are domain bounds, not
bounds fitted to the sample: fitting them to the sample would make every held-out
extreme value a false positive and would leak test information into the rules.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CategoricalSpec",
    "CrossFieldSpec",
    "NumericSpec",
    "TableSchema",
    "HOUSING_SCHEMA",
]


@dataclass(frozen=True, slots=True)
class NumericSpec:
    """Contract for one numeric column."""

    name: str
    minimum: float
    maximum: float
    integer: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.minimum > self.maximum:
            raise ValueError(f"{self.name}: minimum {self.minimum} exceeds maximum {self.maximum}")


@dataclass(frozen=True, slots=True)
class CategoricalSpec:
    """Contract for one categorical column."""

    name: str
    categories: tuple[str, ...]
    nullable: bool = False

    def __post_init__(self) -> None:
        if not self.categories:
            raise ValueError(f"{self.name}: category vocabulary must not be empty")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError(f"{self.name}: duplicate categories in vocabulary")


@dataclass(frozen=True, slots=True)
class CrossFieldSpec:
    """Contract for an invariant that spans two columns.

    ``left <op> right`` must hold for every row. Only relations that are true for
    100% of the reference data are encoded here; anything softer belongs to the
    model, not to the rule engine.
    """

    name: str
    left: str
    right: str
    op: str  # one of "<=", "<", ">=", ">"
    description: str

    def __post_init__(self) -> None:
        if self.op not in {"<=", "<", ">=", ">"}:
            raise ValueError(f"{self.name}: unsupported operator {self.op!r}")


@dataclass(frozen=True, slots=True)
class TableSchema:
    """Full table contract: numeric columns, categorical columns, cross-field rules."""

    numeric: tuple[NumericSpec, ...]
    categorical: tuple[CategoricalSpec, ...]
    cross_field: tuple[CrossFieldSpec, ...] = ()

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.numeric)

    @property
    def categorical_columns(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.categorical)

    @property
    def columns(self) -> tuple[str, ...]:
        return self.numeric_columns + self.categorical_columns

    def numeric_spec(self, name: str) -> NumericSpec:
        for spec in self.numeric:
            if spec.name == name:
                return spec
        raise KeyError(f"{name!r} is not a numeric column in this schema")

    def categorical_spec(self, name: str) -> CategoricalSpec:
        for spec in self.categorical:
            if spec.name == name:
                return spec
        raise KeyError(f"{name!r} is not a categorical column in this schema")

    def missing_columns(self, present: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        """Return contract columns absent from ``present``, preserving contract order."""
        seen = set(present)
        return tuple(column for column in self.columns if column not in seen)


# Domain bounds. `price` is deliberately permissive at the low end so that a
# "price recorded in thousands" defect (price / 1000) stays inside the contract
# and must be caught by the model rather than by a range rule -- that separation
# is what makes the two-tier evaluation meaningful.
HOUSING_SCHEMA = TableSchema(
    numeric=(
        NumericSpec("price", minimum=1_000, maximum=1_000_000_000),
        NumericSpec("area", minimum=100, maximum=1_000_000),
        NumericSpec("bedrooms", minimum=0, maximum=30),
        NumericSpec("bathrooms", minimum=0, maximum=20),
        NumericSpec("stories", minimum=1, maximum=100),
        NumericSpec("parking", minimum=0, maximum=20),
    ),
    categorical=(
        CategoricalSpec("mainroad", ("yes", "no")),
        CategoricalSpec("guestroom", ("yes", "no")),
        CategoricalSpec("basement", ("yes", "no")),
        CategoricalSpec("hotwaterheating", ("yes", "no")),
        CategoricalSpec("airconditioning", ("yes", "no")),
        CategoricalSpec("prefarea", ("yes", "no")),
        CategoricalSpec("furnishingstatus", ("furnished", "semi-furnished", "unfurnished")),
    ),
    cross_field=(
        CrossFieldSpec(
            name="bathrooms_le_bedrooms",
            left="bathrooms",
            right="bedrooms",
            op="<=",
            description="A dwelling never has more bathrooms than bedrooms in this dataset.",
        ),
    ),
)
