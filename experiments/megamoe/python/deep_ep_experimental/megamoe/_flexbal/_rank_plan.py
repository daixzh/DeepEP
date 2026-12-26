"""Ascend/MoonEP rank planner adapters. Diagnostic materialization is explicit."""
from functools import cached_property
import numpy as np
from .._rank_plan import _RankWorkspace
from .balancing_plan import (
    _locality_source_quota, _proportional_source_quota, _source_quota, plan_from_quota,
)


class DeviceRankPlan(_RankWorkspace):
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False, fixed_owner=False,
                 locality=False):
        quota_fn = (
            _locality_source_quota if locality
            else (_proportional_source_quota if proportional else _source_quota)
        )
        super().__init__(physical_ids, mapping, work, home, capacity, quota_fn)
        self._fixed_owner = fixed_owner
        self.uses_physical = True

    @property
    def planner_status(self):
        return self._work[-self._world:]

    def source_counts(self):
        return self._counts(0)

    @cached_property
    def _status(self):
        status = self.planner_status.tolist()
        if -2 in status:
            raise ValueError("FlexBal placement exceeds max_recv_tokens")
        if min(status) < 0:
            raise ValueError("FlexBal placement requires more replica slots than available")
        return status

    @cached_property
    def is_identity(self):
        return not self._fixed_owner and not any(self._status)

    @cached_property
    def snapshot(self):
        self._status
        return self._snapshot(plan_from_quota)


class HostRankPlan:
    """Host-solved FixedOwnerPlan materialized onto NPU with the same contract as DeviceRankPlan."""

    def __init__(self, plan, physical_ids, device, *, fixed_owner=False):
        import torch

        self.snapshot = plan
        self.physical_ids = physical_ids
        self.mapping = torch.from_numpy(np.ascontiguousarray(plan.physical_to_logical, dtype=np.int32).copy()).to(device)
        self._source_counts = torch.from_numpy(np.ascontiguousarray(plan.source_counts, dtype=np.int32).copy()).to(device)
        self._fixed_owner = fixed_owner
        self.uses_physical = True

    @property
    def is_identity(self):
        return not self._fixed_owner and self.snapshot.is_identity

    def source_counts(self):
        return self._source_counts
