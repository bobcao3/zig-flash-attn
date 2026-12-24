from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class InterSequenceMetadata:
    """Prepared sequence visibility. Callers must leave the contents unchanged."""

    _tensors: tuple[Tensor, Tensor, Tensor]
