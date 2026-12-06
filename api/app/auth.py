"""Role seam. Today the role comes from a header; real sign-in (OAuth) replaces
this one module in the MVP."""

from enum import StrEnum
from typing import Annotated

from fastapi import Header


class Role(StrEnum):
    reviewer = "reviewer"  # DEP reviewer
    contractor = "contractor"  # plugging contractor


def get_role(x_role: Annotated[Role, Header()] = Role.reviewer) -> Role:
    return x_role
