# Copyright (c) 2026, Wanhao Zhang

"""Compatibility names for the public CPU planner, including late-bound instrumentation."""

from .. import balancing_plan as _planner

__all__ = [
    "FixedOwnerPlan", "V4StepTimeParams", "identity_plan", "plan_expert_balance",
    "plan_from_quota", "plan_v4_minimax", "remap_physical_ids", "remap_physical_ids_fast",
    "_locality_source_quota", "_proportional_source_quota", "_source_quota",
]


def __getattr__(name):
    if name in __all__:
        return getattr(_planner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
