"""``KernelOptions``: everything besides the callback and the shapes that selects a kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from modax._methods import Method, Rodas5P

if TYPE_CHECKING:
    from modax._sensitivity import SensitivitySpec

# One warp per block: the trajectories in a block step adaptively and so
# diverge, and a warp is the granularity at which that divergence is free.
DEFAULT_TRAJECTORIES_PER_BLOCK = 32


@dataclass(frozen=True)
class KernelOptions:
    """The method and the launch options of one solve.

    It is hashable and every kernel builder caches on it, so two solves with
    equal options and the same callback share one kernel. :func:`modax.solve`
    builds it once, and only the sensitivity rule changes it, swapping in
    ``spec``. The sparsity pattern belongs to the system
    (:class:`~modax._generated.System`).

    Attributes:
        method: The solve's method.
        trajectories_per_block: Threads per CUDA block, one trajectory each.
        max_registers: The kernel's cap on registers per thread.
        save_history: ``False`` keeps the final state in place of the history.
        cache: Keep the compiled kernel on disk (:mod:`modax._kernel_cache`).
        spec: The forward-sensitivity system to integrate, or ``None``.
    """

    method: Method = Rodas5P()
    trajectories_per_block: int = DEFAULT_TRAJECTORIES_PER_BLOCK
    max_registers: int | None = None
    save_history: bool = True
    cache: bool = False
    spec: SensitivitySpec | None = None

    def __post_init__(self) -> None:
        if self.trajectories_per_block < 1:
            raise ValueError(
                "trajectories_per_block must be positive, "
                f"got {self.trajectories_per_block}"
            )
