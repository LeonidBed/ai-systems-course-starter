"""TODO for an individual assignment: adapt the two enums and two optional fields."""
from enum import Enum
from typing import Annotated
from pydantic import BaseModel, ConfigDict, StringConstraints

class Category(str, Enum):
    billing = "billing"
    technical_bug = "technical_bug"
    account_access = "account_access"
    feature_request = "feature_request"

class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"

class Response(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    category: Category
    priority: Priority
    # Required keys, nullable values. Do not give defaults.
    error_code: Annotated[str, StringConstraints(min_length=1)] | None
    affected_module: Annotated[str, StringConstraints(min_length=1)] | None
    summary: Annotated[str, StringConstraints(min_length=15, max_length=250)]

ENUM_FIELDS = {"category": list(Category), "priority": list(Priority)}
OPTIONAL_FIELDS = ("error_code", "affected_module")
