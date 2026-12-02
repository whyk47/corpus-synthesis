#!/usr/bin/env python3
"""Unit tests for the Digital Twin State Mutation & Simulation Loop (CS12).

Tests:
  - Sequential capacity expansion and depot procurement (feasible plan)
  - Budget exhaustion failure (CapEx exceeding available cash reserve / budget)
  - Dynamic precondition re-check against already-mutated state
  - Timeline tracking and multi-year metric evolution
  - Second-order risk register and audit log
  - Deterministic re-runs and executive feasibility report
"""

import copy
import sys
from pathlib import Path
import unittest

from corpus_synthesis.action_simulator import StrategicActionSimulator
from corpus_synthesis.kinetic_ontology import get_standard_casing_actions


def make_baseline() -> dict:
    """Baseline digital twin state for a mid-size logistics operator."""
    return {
        "capex_budget": 20_000_000,
        "unencumbered_cash_reserve": 15_000_000,
        "capacity_units": 100,
        "automated_depot_count": 0,
        "throughput_capacity": 2000,
    }


def expand_capacity_params(
    capex_required: float = 5_000_000,
    additional_capacity_units: int = 50,
    expected_roi: float = 0.18,
    timeline_months: int = 12,
) -> dict:
    return {
        "capex_required": capex_required,
        "expected_roi": expected_roi,
        "timeline_months": timeline_months,
        "additional_capacity_units": additional_capacity_units,
    }


def depot_params(
    depot_cost: float = 8_000_000,
    logistics_throughput: int = 6000,
    payback_period_years: float = 3.0,
    throughput_capacity_added: int = 500,
) -> dict:
    return {
        "depot_cost": depot_cost,
        "logistics_throughput": logistics_throughput,
        "payback_period_years": payback_period_years,
        "throughput_capacity_added": throughput_capacity_added,
    }


class TestSequentialExpansionAndDepot(unittest.TestCase):
    """A feasible Year 1 capacity expansion followed by Year 2 depot procurement."""

    def setUp(self):
        self.actions = get_standard_casing_actions()
        self.sim = StrategicActionSimulator(make_baseline())
        self.result = self.sim.simulate_action_sequence(
            [
                (
                    self.actions["ExpandCapacity"],
                    expand_capacity_params(),
                ),
                (
                    self.actions["ProcureAutomatedDepot"],
                    depot_params(),
                ),
            ],
            horizon_years=3,
        )

    def test_plan_is_feasible(self):
        self.assertTrue(self.result["is_feasible"])
        self.assertEqual(self.result["bottlenecks"], [])

    def test_state_mutations_applied_in_sequence(self):
        final = self.result["final_state"]
        self.assertEqual(final["capacity_units"], 150)  # 100 + 50
        self.assertEqual(final["capex_budget"], 15_000_000)  # 20M - 5M
        self.assertEqual(final["unencumbered_cash_reserve"], 7_000_000)  # 15M - 8M
        self.assertEqual(final["automated_depot_count"], 1)
        self.assertEqual(final["throughput_capacity"], 2500)  # 2000 + 500

    def test_accumulated_capex_sums_both_outlays(self):
        self.assertAlmostEqual(self.result["accumulated_capex"], 13_000_000)

    def test_risk_register_carries_severity_and_lever(self):
        risks = self.result["identified_risks"]
        self.assertEqual(len(risks), 4)  # 2 per action
        for risk in risks:
            self.assertIn(risk["severity"], {"low", "medium", "high", "critical"})
            self.assertTrue(risk["mitigation_lever"])
        self.assertEqual(risks[0]["action"], "ExpandCapacity")
        self.assertEqual(risks[2]["action"], "ProcureAutomatedDepot")

    def test_audit_log_records_both_events(self):
        events = self.result["audit_log"]
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["status"], "EXECUTED")
        self.assertEqual(
            events[0]["event_type"], "EXPAND_CAPACITY_ACTION_COMMITTED"
        )
        self.assertEqual(events[1]["year"], 2)
        self.assertEqual(events[1]["event_type"], "PROCURE_AUTOMATED_DEPOT_ACTION_COMMITTED")

    def test_initial_state_isolated_from_twin(self):
        """Mutating the twin must not corrupt the caller's baseline dict."""
        self.assertEqual(self.sim.initial_state["capex_budget"], 20_000_000)


class TestBudgetExhaustionFailure(unittest.TestCase):
    """CapEx demand exceeding the available reserve is a bottleneck rejection."""

    def setUp(self):
        self.actions = get_standard_casing_actions()

    def test_capex_over_budget_rejected(self):
        sim = StrategicActionSimulator(make_baseline())
        result = sim.simulate_action_sequence(
            [
                (
                    self.actions["ExpandCapacity"],
                    expand_capacity_params(capex_required=25_000_000),
                ),
            ],
            horizon_years=3,
        )
        self.assertFalse(result["is_feasible"])
        self.assertEqual(len(result["bottlenecks"]), 1)
        self.assertIn("capex_budget", result["bottlenecks"][0])
        # State must be untouched by a rejected action.
        self.assertEqual(result["final_state"]["capex_budget"], 20_000_000)
        self.assertEqual(result["final_state"]["capacity_units"], 100)
        self.assertEqual(result["accumulated_capex"], 0.0)
        self.assertEqual(result["identified_risks"], [])
        self.assertEqual(result["audit_log"][0]["status"], "REJECTED")
        self.assertTrue(result["audit_log"][0]["failures"])

    def test_cash_reserve_gate_blocks_overdrawn_depot(self):
        """Depot cost must fit within the unencumbered cash reserve."""
        thin = make_baseline()
        thin["unencumbered_cash_reserve"] = 9_000_000  # below the 10M gate
        sim = StrategicActionSimulator(thin)
        result = sim.simulate_action_sequence(
            [
                (
                    self.actions["ProcureAutomatedDepot"],
                    depot_params(depot_cost=8_000_000),
                ),
            ],
            horizon_years=1,
        )
        self.assertFalse(result["is_feasible"])
        self.assertIn("unencumbered_cash_reserve", result["bottlenecks"][0])
        self.assertEqual(result["final_state"]["automated_depot_count"], 0)

    def test_downstream_plan_continues_after_rejection(self):
        """A rejected action must not halt the sequence; later actions are
        still evaluated against the unchanged state."""
        sim = StrategicActionSimulator(make_baseline())
        result = sim.simulate_action_sequence(
            [
                (
                    self.actions["ExpandCapacity"],
                    expand_capacity_params(capex_required=25_000_000),  # fails
                ),
                (
                    self.actions["ProcureAutomatedDepot"],
                    depot_params(),  # passes on the untouched baseline
                ),
            ],
            horizon_years=3,
        )
        self.assertFalse(result["is_feasible"])
        self.assertEqual(len(result["bottlenecks"]), 1)
        self.assertEqual(result["final_state"]["unencumbered_cash_reserve"], 7_000_000)
        self.assertEqual(result["final_state"]["automated_depot_count"], 1)
        self.assertAlmostEqual(result["accumulated_capex"], 8_000_000)


class TestDynamicPreconditionRecheck(unittest.TestCase):
    """Preconditions bind to the live twin, not the baseline snapshot."""

    def test_upstream_spend_breaks_downstream_gate(self):
        actions = get_standard_casing_actions()
        tight = make_baseline()
        tight["capex_budget"] = 12_000_000
        sim = StrategicActionSimulator(tight)
        result = sim.simulate_action_sequence(
            [
                (actions["ExpandCapacity"], expand_capacity_params(capex_required=7_000_000)),
                (actions["ExpandCapacity"], expand_capacity_params(capex_required=6_000_000)),
            ],
            horizon_years=2,
        )
        # 6M < 12M baseline, yet the Year 2 gate fails because Year 1 left 5M.
        self.assertFalse(result["is_feasible"])
        self.assertEqual(len(result["bottlenecks"]), 1)
        self.assertIn("Year 2", result["bottlenecks"][0])
        self.assertEqual(result["final_state"]["capex_budget"], 5_000_000)
        self.assertEqual(result["final_state"]["capacity_units"], 150)  # only Y1 applied


class TestTimelineTracking(unittest.TestCase):
    """Year 0..N snapshots and multi-year metric evolution."""

    def setUp(self):
        self.actions = get_standard_casing_actions()
        self.sim = StrategicActionSimulator(make_baseline())
        self.result = self.sim.simulate_action_sequence(
            [
                (self.actions["ExpandCapacity"], expand_capacity_params(capex_required=4_000_000, additional_capacity_units=40)),
                (self.actions["ExpandCapacity"], expand_capacity_params(capex_required=5_000_000, additional_capacity_units=60)),
                (self.actions["ProcureAutomatedDepot"], depot_params(depot_cost=6_000_000, throughput_capacity_added=800)),
            ],
            horizon_years=3,
        )
        self.timeline = self.result["timeline_states"]

    def test_all_year_snapshots_present(self):
        for year in range(4):
            self.assertIn(f"Year {year}", self.timeline)

    def test_year_zero_is_untouched_baseline(self):
        self.assertEqual(self.timeline["Year 0"], make_baseline())

    def test_capacity_evolves_year_by_year(self):
        self.assertEqual(self.timeline["Year 0"]["capacity_units"], 100)
        self.assertEqual(self.timeline["Year 1"]["capacity_units"], 140)
        self.assertEqual(self.timeline["Year 2"]["capacity_units"], 200)
        self.assertEqual(self.timeline["Year 3"]["capacity_units"], 200)

    def test_capex_budget_decays_year_by_year(self):
        self.assertEqual(self.timeline["Year 0"]["capex_budget"], 20_000_000)
        self.assertEqual(self.timeline["Year 1"]["capex_budget"], 16_000_000)
        self.assertEqual(self.timeline["Year 2"]["capex_budget"], 11_000_000)
        self.assertEqual(self.timeline["Year 3"]["capex_budget"], 11_000_000)

    def test_depot_metrics_land_in_year_three(self):
        self.assertEqual(self.timeline["Year 2"]["automated_depot_count"], 0)
        self.assertEqual(self.timeline["Year 3"]["automated_depot_count"], 1)
        self.assertEqual(self.timeline["Year 2"]["throughput_capacity"], 2000)
        self.assertEqual(self.timeline["Year 3"]["throughput_capacity"], 2800)
        self.assertEqual(self.timeline["Year 3"]["unencumbered_cash_reserve"], 9_000_000)

    def test_snapshots_are_isolated_copies(self):
        """Mutating a snapshot must not corrupt the twin or other snapshots."""
        self.timeline["Year 1"]["capacity_units"] = 999_999
        self.assertEqual(self.result["final_state"]["capacity_units"], 200)
        self.assertEqual(self.timeline["Year 2"]["capacity_units"], 200)

    def test_short_plan_fills_remaining_years(self):
        """Years with no scheduled action carry the final state forward."""
        actions = get_standard_casing_actions()
        sim = StrategicActionSimulator(make_baseline())
        result = sim.simulate_action_sequence(
            [
                (actions["ExpandCapacity"], expand_capacity_params(additional_capacity_units=25)),
            ],
            horizon_years=3,
        )
        timeline = result["timeline_states"]
        self.assertEqual(timeline["Year 1"]["capacity_units"], 125)
        self.assertEqual(timeline["Year 2"]["capacity_units"], 125)
        self.assertEqual(timeline["Year 3"]["capacity_units"], 125)

    def test_overlong_plan_collapses_into_final_year(self):
        """Actions beyond the horizon collapse into the final year."""
        actions = get_standard_casing_actions()
        sim = StrategicActionSimulator(make_baseline())
        result = sim.simulate_action_sequence(
            [
                (actions["ExpandCapacity"], expand_capacity_params(additional_capacity_units=10)),
                (actions["ExpandCapacity"], expand_capacity_params(additional_capacity_units=10)),
                (actions["ExpandCapacity"], expand_capacity_params(additional_capacity_units=10)),
                (actions["ExpandCapacity"], expand_capacity_params(additional_capacity_units=10)),
            ],
            horizon_years=2,
        )
        self.assertIn("Year 2", result["timeline_states"])
        self.assertNotIn("Year 3", result["timeline_states"])
        # Both Year-2 actions (index 2 and 3) land in the final snapshot.
        self.assertEqual(result["final_state"]["capacity_units"], 140)


class TestDeterminismAndReport(unittest.TestCase):
    """Repeated runs from the same baseline; executive report shape."""

    def setUp(self):
        self.actions = get_standard_casing_actions()
        self.baseline = make_baseline()
        self.sequence = [
            (self.actions["ExpandCapacity"], expand_capacity_params()),
            (self.actions["ProcureAutomatedDepot"], depot_params()),
        ]

    def test_repeated_runs_are_deterministic(self):
        sim = StrategicActionSimulator(copy.deepcopy(self.baseline))
        first = sim.simulate_action_sequence(copy.deepcopy(self.sequence))
        second = sim.simulate_action_sequence(copy.deepcopy(self.sequence))
        self.assertEqual(first["final_state"], second["final_state"])
        self.assertEqual(first["is_feasible"], second["is_feasible"])
        # Baseline untouched by either run.
        self.assertEqual(self.baseline["capex_budget"], 20_000_000)

    def test_feasible_report_shape(self):
        sim = StrategicActionSimulator(copy.deepcopy(self.baseline))
        result = sim.simulate_action_sequence(copy.deepcopy(self.sequence))
        report = sim.generate_executive_feasibility_report(result)
        self.assertIn("# Executive Feasibility Report", report)
        self.assertIn("**Verdict:** FEASIBLE", report)
        self.assertIn("## State Timeline", report)
        self.assertIn("## Second-Order Risk Register", report)
        self.assertIn("Accumulated CapEx: 13,000,000", report)
        self.assertIn("ExpandCapacity", report)
        self.assertIn("ProcureAutomatedDepot", report)

    def test_infeasible_report_flags_bottlenecks(self):
        sim = StrategicActionSimulator(copy.deepcopy(self.baseline))
        failing = [
            (self.actions["ExpandCapacity"], expand_capacity_params(capex_required=25_000_000)),
        ]
        result = sim.simulate_action_sequence(failing)
        report = sim.generate_executive_feasibility_report(result)
        self.assertIn("**Verdict:** NOT FEASIBLE", report)
        self.assertIn("capex_budget", report)
        self.assertIn("Do not approve the plan as sequenced", report)

    def test_report_is_ascii_only(self):
        sim = StrategicActionSimulator(copy.deepcopy(self.baseline))
        result = sim.simulate_action_sequence(copy.deepcopy(self.sequence))
        report = sim.generate_executive_feasibility_report(result)
        report.encode("ascii")  # raises if a non-ASCII char slips in


if __name__ == "__main__":
    unittest.main()
