"""dqd - two-tier data-quality defect detection for tabular data.

Tier 1 is a deterministic schema contract (:mod:`dqd.rules`) that catches every
defect expressible as a type, nullability, range, category or cross-field
constraint. Tier 2 is a supervised model (:mod:`dqd.model`) trained on features
derived from the raw record (:mod:`dqd.features`) to catch the residual: defects
that satisfy every hard rule but are still wrong.
"""

from dqd.schema import HOUSING_SCHEMA, TableSchema

__all__ = ["HOUSING_SCHEMA", "TableSchema", "__version__"]
__version__ = "1.0.0"
