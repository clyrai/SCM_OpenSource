"""Framework-neutral identity context for embedded SCM integrations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SCMContext:
    user_id: str
    thread_id: str = "default"
