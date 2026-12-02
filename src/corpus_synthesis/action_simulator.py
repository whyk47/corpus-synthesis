#!/usr/bin/env python3
"""Palantir AIP-style Digital Twin State Mutation & Simulation Loop (CS12).

Executes a sequential plan of KineticActionType interventions against a digital
twin of organizational state. Preconditions are evaluated dynamically at the
moment of execution against the current (already mutated) state, so downstream
actions see the financial and operational consequences of upstream actions.
A rejected action is logged as an explicit bottleneck and does NOT halt the
sequence: later actions are still evaluated against the unchanged state, so a
single run surfaces every bottleneck in the plan.

Each successfully executed action:
  1. applies its state mutations to the twin (via simulate_action),
  2. contributes capital outlay to accumulated_capex (any 'subtract' mutation
     on a financial property is counted as CapEx spend),
  3. appends its second-order risks to the identified risk register,
  4. emits an audit event with the action's declared event type.

Timeline snapshots are taken at year boundaries (Year 0 = baseline; Year N =
state after all actions scheduled in year N). Actions map to years one-per-year
from Year 1; if the plan outgrows the horizon, surplus actions collapse into
the final year.

Story: CS12 (Corpus Synthesis Strategic Casing Architecture)
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from .kinetic_ontology import (
    METRIC_ALIASES,
    KineticActionType,
    resolve_mutation_value,
    simulate_action,
    validate_action,
)

# ---------------------------------------------------------------------------
# CapEx Attribution
# ---------------------------------------------------------------------------

# Top-level state properties whose subtraction represents capital outlay.
# Derived from the ontology's own alias tables so renamed metrics keep working.
FINANCIAL_PROPERTIES: frozenset = frozenset(
    {
        "capex_budget",
        *METRIC_ALIASES["capex_budget"],
        "unencumbered_cash_reserve",
        *METRIC_ALIASES["unencumbered_cash_reserve"],
    }
)


def _fmt_number(value: Any) -> str:
    """Format a numeric value with thousands separators for report tables."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value.is_integer():
            return f"{value:,.0f}"
        return f"{value:,.4f}"
    return str(value)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class StrategicActionSimulator:
    """Digital twin simulator for multi-year strategic action sequences.

    Holds a mutable copy of the organization's baseline state and applies
    kinetic actions sequentially, verifying preconditions dynamically at each
    step, mutating state properties, and logging second-order risks.
    """

    def __init__(self, initial_state: Dict[str, Any]) -> None:
        """Initialise the digital twin with baseline financial/operational metrics.

        Attributes:
            initial_state: Frozen baseline snapshot; every sequence run restarts
                from this state so repeated runs are deterministic.
            state: Live twin state, mutated by executed actions.
            audit_log: Audit events from the most recent simulation run.
        """
        self.initial_state: Dict[str, Any] = copy.deepcopy(initial_state)
        self.state: Dict[str, Any] = copy.deepcopy(initial_state)
        self.audit_log: List[Dict[str, Any]] = []

    # -- Public API ---------------------------------------------------------

    def simulate_action_sequence(
        self,
        actions_with_params: List[Tuple[KineticActionType, Dict[str, Any]]],
        horizon_years: int = 3,
    ) -> Dict[str, Any]:
        """Run a sequential action plan over the digital twin.

        Args:
            actions_with_params: Ordered (action, params) pairs. Action i is
                scheduled for year i+1 (capped at the horizon).
            horizon_years: Multi-year strategic horizon (>= 1).

        Returns:
            dict with keys:
              is_feasible (bool): True only if every action passed its gates.
              timeline_states (dict): "Year 0".."Year N" -> state snapshots.
              accumulated_capex (float): Total capital outlay of executed actions.
              identified_risks (list[dict]): Second-order risks with severity
                  and mitigation lever, per executed action.
              bottlenecks (list[str]): Explicit rejection diagnostics.
              audit_log (list[dict]): Per-step audit events.
              horizon_years (int), final_state (dict).
        """
        horizon = max(1, int(horizon_years))
        # Restart the twin from baseline for a deterministic, repeatable run.
        self.state = copy.deepcopy(self.initial_state)
        audit_log: List[Dict[str, Any]] = []
        identified_risks: List[Dict[str, Any]] = []
        bottlenecks: List[str] = []
        accumulated_capex = 0.0
        timeline: Dict[str, Dict[str, Any]] = {"Year 0": copy.deepcopy(self.state)}

        for index, (action, params) in enumerate(actions_with_params):
            year = min(index + 1, horizon)
            passed, failures = validate_action(action, self.state, params)

            if not passed:
                bottlenecks.append(
                    f"Year {year}: {action.action_name} rejected at the "
                    f"precondition gate - " + "; ".join(failures)
                )
                audit_log.append(
                    {
                        "year": year,
                        "action": action.action_name,
                        "target_entity_type": action.target_entity_type,
                        "event_type": "ACTION_REJECTED",
                        "status": "REJECTED",
                        "failures": list(failures),
                    }
                )
                # State is unchanged by a rejected action, but the year-boundary
                # snapshot still reflects it.
                timeline[f"Year {year}"] = copy.deepcopy(self.state)
                continue

            capex_spend = self._capex_spend(action, params, self.state)
            self.state = simulate_action(action, self.state, params)
            accumulated_capex += capex_spend
            for risk in action.second_order_risks:
                identified_risks.append(
                    {
                        "year": year,
                        "action": action.action_name,
                        "risk_description": risk.risk_description,
                        "severity": risk.severity,
                        "mitigation_lever": risk.mitigation_lever,
                    }
                )
            audit_log.append(
                {
                    "year": year,
                    "action": action.action_name,
                    "target_entity_type": action.target_entity_type,
                    "event_type": action.audit_event_type,
                    "status": "EXECUTED",
                    "capex_spend": capex_spend,
                }
            )
            timeline[f"Year {year}"] = copy.deepcopy(self.state)

        # Years with no scheduled action hold the state carried into them.
        for year in range(1, horizon + 1):
            timeline.setdefault(f"Year {year}", copy.deepcopy(self.state))

        self.audit_log = audit_log
        return {
            "is_feasible": len(bottlenecks) == 0,
            "horizon_years": horizon,
            "timeline_states": timeline,
            "accumulated_capex": float(accumulated_capex),
            "identified_risks": identified_risks,
            "bottlenecks": bottlenecks,
            "audit_log": audit_log,
            "final_state": copy.deepcopy(self.state),
        }

    def generate_executive_feasibility_report(
        self, simulation_result: Dict[str, Any]
    ) -> str:
        """Emit a clean Markdown executive feasibility summary of a run.

        Args:
            simulation_result: The dict returned by simulate_action_sequence.
        """
        horizon: int = simulation_result["horizon_years"]
        timeline: Dict[str, Dict[str, Any]] = simulation_result["timeline_states"]
        bottlenecks: List[str] = simulation_result["bottlenecks"]
        risks: List[Dict[str, Any]] = simulation_result["identified_risks"]
        audit_log: List[Dict[str, Any]] = simulation_result["audit_log"]
        capex: float = simulation_result["accumulated_capex"]
        feasible: bool = simulation_result["is_feasible"]

        executed = sum(1 for e in audit_log if e["status"] == "EXECUTED")
        total = len(audit_log)
        lines: List[str] = []
        add = lines.append

        add("# Executive Feasibility Report: Digital Twin Simulation")
        add("")
        add(f"**Verdict:** {'FEASIBLE' if feasible else 'NOT FEASIBLE'}")
        add(f"**Horizon:** {horizon} year(s)")
        add(f"**Actions:** {executed} of {total} passed the precondition gates")
        add("")

        # -- Action sequence -------------------------------------------------
        add("## Action Sequence")
        add("")
        add("| Year | Action | Target Entity | Status |")
        add("|---:|---|---|---|")
        for event in audit_log:
            add(
                f"| {event['year']} | {event['action']} | "
                f"{event.get('target_entity_type', '-')} | {event['status']} |"
            )
        add("")

        # -- State timeline ----------------------------------------------------
        add("## State Timeline")
        add("")
        year_keys = [f"Year {y}" for y in range(horizon + 1)]
        baseline = timeline.get("Year 0", {})
        metric_keys = [
            k
            for k, v in baseline.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        add("| Metric | " + " | ".join(year_keys) + " |")
        add("|---|" + "---:|" * len(year_keys))
        for metric in metric_keys:
            row = [
                _fmt_number(timeline[y].get(metric, "-")) for y in year_keys
            ]
            add(f"| {metric} | " + " | ".join(row) + " |")
        add("")

        # -- Financial exposure ------------------------------------------------
        add("## Financial Exposure")
        add("")
        add(f"- Accumulated CapEx: {_fmt_number(capex)}")
        final_state = timeline.get(year_keys[-1], {})
        for cash_key in ("unencumbered_cash_reserve", "capex_budget"):
            if cash_key in baseline and cash_key in final_state:
                add(
                    f"- {cash_key.replace('_', ' ')}: "
                    f"{_fmt_number(baseline[cash_key])} (Year 0) -> "
                    f"{_fmt_number(final_state[cash_key])} (Year {horizon})"
                )
        add("")

        # -- Risk register -----------------------------------------------------
        add("## Second-Order Risk Register")
        add("")
        if risks:
            add("| Year | Action | Severity | Risk | Mitigation Lever |")
            add("|---:|---|---|---|---|")
            for risk in risks:
                add(
                    f"| {risk['year']} | {risk['action']} | {risk['severity']} "
                    f"| {risk['risk_description']} | {risk['mitigation_lever']} |"
                )
        else:
            add("No second-order risks identified.")
        add("")

        # -- Bottlenecks -------------------------------------------------------
        add("## Bottlenecks")
        add("")
        if bottlenecks:
            for bottleneck in bottlenecks:
                add(f"- {bottleneck}")
        else:
            add("None.")
        add("")

        # -- Recommendation ------------------------------------------------------
        add("## Recommendation")
        add("")
        if feasible:
            add(
                "Proceed with the sequenced execution as planned; monitor the "
                "second-order risk register at each year boundary."
            )
        else:
            add(
                f"Do not approve the plan as sequenced. Resolve the "
                f"{len(bottlenecks)} bottleneck(s) above and re-run the digital "
                f"twin before committing capital."
            )
            add("")
        return "\n".join(lines)

    # -- Internal helpers ------------------------------------------------------

    def _capex_spend(
        self,
        action: KineticActionType,
        params: Dict[str, Any],
        state: Dict[str, Any],
    ) -> float:
        """Sum capital outlay implied by an action's subtract mutations on
        financial properties (CapEx budget and cash reserves).

        Mutation values are resolved against params first, then the state, so
        '$capex_required' binds to the action parameter when present.
        """
        spend = 0.0
        for mutation in action.state_mutations:
            if mutation.mutation_type.strip().lower() != "subtract":
                continue
            top_level = mutation.target_property.split(".")[0]
            if top_level not in FINANCIAL_PROPERTIES:
                continue
            resolved = resolve_mutation_value(mutation.value, state, params)
            if isinstance(resolved, (int, float)) and not isinstance(resolved, bool):
                spend += float(resolved)
        return spend
