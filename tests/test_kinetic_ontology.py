#!/usr/bin/env python3
"""Unit tests for Palantir AIP-style Kinetic Ontology & Action Type Engine.

Tests:
  - Model definitions & validation (ActionPrecondition, StateMutation, SecondOrderRisk, KineticActionType)
  - Precondition validation & diagnostics (validate_action)
  - State mutation simulation & idempotency (simulate_action)
  - Operator coverage (>=, <=, ==, !=, in, not in, >, <, contains)
  - Standard Strategic Casing Action library (ExpandCapacity, ProcureAutomatedDepot, AdjustPricingTier, ImplementVendorSLA)
"""

import copy
import sys
from pathlib import Path
import unittest
from pydantic import ValidationError

from corpus_synthesis.kinetic_ontology import (
    ActionPrecondition,
    CostDrivers,
    KineticActionType,
    PhaseDefinition,
    ScopeEnvelope,
    SecondOrderRisk,
    StateMutation,
    StrategicPillarDefinition,
    ValueCreationEngine,
    evaluate_operator,
    get_standard_casing_actions,
    resolve_metric,
    resolve_mutation_value,
    resolve_threshold,
    simulate_action,
    validate_action,
)


class TestKineticOntologyModels(unittest.TestCase):
    """Test Pydantic model instantiation, constraints, and validation."""

    def test_action_precondition_valid(self):
        pc = ActionPrecondition(
            metric_name="capex_budget",
            operator=">=",
            threshold_value=1_000_000,
            rationale="Must have sufficient funds.",
        )
        self.assertEqual(pc.metric_name, "capex_budget")
        self.assertEqual(pc.operator, ">=")
        self.assertEqual(pc.threshold_value, 1_000_000)

    def test_action_precondition_invalid_operator(self):
        with self.assertRaises(ValidationError):
            ActionPrecondition(
                metric_name="roi",
                operator="invalid_op",
                threshold_value=0.15,
                rationale="Should fail.",
            )

    def test_state_mutation_valid(self):
        mut = StateMutation(
            target_property="capacity_units",
            mutation_type="add",
            value=500,
            description="Add 500 units",
        )
        self.assertEqual(mut.target_property, "capacity_units")
        self.assertEqual(mut.mutation_type, "add")
        self.assertEqual(mut.value, 500)

    def test_state_mutation_invalid_type(self):
        with self.assertRaises(ValidationError):
            StateMutation(
                target_property="status",
                mutation_type="unsupported_transform",
                value="active",
            )

    def test_second_order_risk_severity_normalization(self):
        risk = SecondOrderRisk(
            risk_description="Supplier bankruptcy",
            severity="HIGH",
            mitigation_lever="Dual-sourcing",
        )
        self.assertEqual(risk.severity, "high")

    def test_second_order_risk_invalid_severity(self):
        with self.assertRaises(ValidationError):
            SecondOrderRisk(
                risk_description="Uncontrollable market collapse",
                severity="catastrophic",
                mitigation_lever="None",
            )

    def test_kinetic_action_type_serialization(self):
        action = KineticActionType(
            action_name="TestIntervention",
            target_entity_type="Company",
            description="Test action",
            required_parameters={"lead_time_days": "Lead time in days"},
            preconditions=[
                ActionPrecondition(
                    metric_name="cash",
                    operator=">=",
                    threshold_value=1000,
                    rationale="Liquidity buffer",
                )
            ],
            state_mutations=[
                StateMutation(
                    target_property="cash",
                    mutation_type="subtract",
                    value=500,
                    description="Spend cash",
                )
            ],
            second_order_risks=[
                SecondOrderRisk(
                    risk_description="Cash depletion",
                    severity="medium",
                    mitigation_lever="Revolving credit line",
                )
            ],
            audit_event_type="TEST_ACTION_EXECUTED",
        )
        dump = action.model_dump()
        self.assertEqual(dump["action_name"], "TestIntervention")
        self.assertEqual(len(dump["preconditions"]), 1)
        self.assertEqual(len(dump["state_mutations"]), 1)
        self.assertEqual(len(dump["second_order_risks"]), 1)


class TestOperatorEvaluation(unittest.TestCase):
    """Test relational, numerical, and membership operators."""

    def test_relational_operators(self):
        self.assertTrue(evaluate_operator(10, ">=", 10))
        self.assertTrue(evaluate_operator(12, ">=", 10))
        self.assertFalse(evaluate_operator(8, ">=", 10))

        self.assertTrue(evaluate_operator(5, "<=", 5))
        self.assertTrue(evaluate_operator(4, "<=", 5))
        self.assertFalse(evaluate_operator(6, "<=", 5))

        self.assertTrue(evaluate_operator(10, ">", 9))
        self.assertFalse(evaluate_operator(10, ">", 10))

        self.assertTrue(evaluate_operator(8, "<", 10))
        self.assertFalse(evaluate_operator(10, "<", 10))

        self.assertTrue(evaluate_operator("ACTIVE", "==", "ACTIVE"))
        self.assertFalse(evaluate_operator("ACTIVE", "==", "INACTIVE"))

        self.assertTrue(evaluate_operator(100, "!=", 200))
        self.assertFalse(evaluate_operator(100, "!=", 100))

    def test_membership_operators(self):
        self.assertTrue(evaluate_operator("SG", "in", ["SG", "MY", "ID"]))
        self.assertFalse(evaluate_operator("US", "in", ["SG", "MY", "ID"]))

        self.assertTrue(evaluate_operator("CN", "not in", ["SG", "MY", "ID"]))
        self.assertFalse(evaluate_operator("MY", "not in", ["SG", "MY", "ID"]))

        self.assertTrue(evaluate_operator(["alpha", "beta"], "contains", "alpha"))
        self.assertFalse(evaluate_operator(["alpha", "beta"], "contains", "gamma"))


class TestStandardCasingActionsValidation(unittest.TestCase):
    """Test validation of all 4 standard casing kinetic actions."""

    def setUp(self):
        self.actions = get_standard_casing_actions()

    def test_standard_actions_catalog_completeness(self):
        required_keys = {
            "ExpandCapacity",
            "ProcureAutomatedDepot",
            "AdjustPricingTier",
            "ImplementVendorSLA",
        }
        self.assertEqual(set(self.actions.keys()), required_keys)

    def test_expand_capacity_success(self):
        action = self.actions["ExpandCapacity"]
        target_state = {
            "capex_budget": 5_000_000,
            "capacity_units": 10_000,
        }
        params = {
            "capex_required": 3_000_000,
            "expected_roi": 0.22,
            "timeline_months": 12,
            "additional_capacity_units": 4_000,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertTrue(valid)
        self.assertEqual(diagnostics, [])

    def test_expand_capacity_precondition_failures(self):
        action = self.actions["ExpandCapacity"]
        target_state = {
            "capex_budget": 2_000_000,  # Below required 3M
        }
        params = {
            "capex_required": 3_000_000,
            "expected_roi": 0.10,  # Below 15% hurdle
            "timeline_months": 24,  # Exceeds 18 months limit
            "additional_capacity_units": 1_000,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertFalse(valid)
        self.assertEqual(len(diagnostics), 3)

        # Check explicit failure messages
        self.assertTrue(any("capex_budget" in d for d in diagnostics))
        self.assertTrue(any("expected_roi" in d for d in diagnostics))
        self.assertTrue(any("timeline_months" in d for d in diagnostics))

    def test_procure_automated_depot_success(self):
        action = self.actions["ProcureAutomatedDepot"]
        target_state = {
            "unencumbered_cash_reserve": 15_000_000,
            "automated_depot_count": 1,
            "throughput_capacity": 8_000,
        }
        params = {
            "depot_cost": 6_000_000,
            "logistics_throughput": 7_500,
            "payback_period_years": 2.8,
            "throughput_capacity_added": 10_000,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertTrue(valid)
        self.assertEqual(diagnostics, [])

    def test_procure_automated_depot_precondition_failures(self):
        action = self.actions["ProcureAutomatedDepot"]
        target_state = {
            "unencumbered_cash_reserve": 8_000_000,  # Below $10M
        }
        params = {
            "depot_cost": 5_000_000,
            "logistics_throughput": 3_500,  # Below 5,000 threshold
            "payback_period_years": 4.5,  # Exceeds 3.5 years
            "throughput_capacity_added": 5_000,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertFalse(valid)
        self.assertEqual(len(diagnostics), 3)
        self.assertTrue(any("unencumbered_cash_reserve" in d for d in diagnostics))
        self.assertTrue(any("logistics_throughput" in d for d in diagnostics))
        self.assertTrue(any("payback_period_years" in d for d in diagnostics))

    def test_adjust_pricing_tier_success(self):
        action = self.actions["AdjustPricingTier"]
        target_state = {
            "unit_price": 100.0,
            "pricing_tier_adjusted": False,
        }
        params = {
            "price_elasticity": -0.75,
            "churn_rate_projected": 0.035,
            "competitive_parity_ratio": 1.05,
            "price_delta_amount": 8.0,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertTrue(valid)
        self.assertEqual(diagnostics, [])

    def test_adjust_pricing_tier_precondition_failures(self):
        action = self.actions["AdjustPricingTier"]
        target_state = {"unit_price": 100.0}
        params = {
            "price_elasticity": -2.1,  # Too elastic (below -1.5)
            "churn_rate_projected": 0.08,  # Churn > 5% tolerance
            "competitive_parity_ratio": 1.25,  # Above 1.10 competitive parity corridor
            "price_delta_amount": 25.0,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertFalse(valid)
        self.assertEqual(len(diagnostics), 3)
        self.assertTrue(any("price_elasticity" in d for d in diagnostics))
        self.assertTrue(any("churn_rate_projected" in d for d in diagnostics))
        self.assertTrue(any("competitive_parity_ratio" in d for d in diagnostics))

    def test_implement_vendor_sla_success(self):
        action = self.actions["ImplementVendorSLA"]
        target_state = {
            "vendors_under_sla": 4,
            "sla_governance_active": False,
        }
        params = {
            "alternative_supplier_count": 3,
            "penalty_clause_feasibility": True,
            "sla_coverage_delta": 2,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertTrue(valid)
        self.assertEqual(diagnostics, [])

    def test_implement_vendor_sla_precondition_failures(self):
        action = self.actions["ImplementVendorSLA"]
        target_state = {"vendors_under_sla": 2}
        params = {
            "alternative_supplier_count": 1,  # Below 2 suppliers minimum
            "penalty_clause_feasibility": False,  # Not feasible
            "sla_coverage_delta": 1,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertFalse(valid)
        self.assertEqual(len(diagnostics), 2)
        self.assertTrue(any("alternative_supplier_count" in d for d in diagnostics))
        self.assertTrue(any("penalty_clause_feasibility" in d for d in diagnostics))

    def test_missing_required_parameter_diagnostic(self):
        action = self.actions["ExpandCapacity"]
        target_state = {"capex_budget": 10_000_000}
        params = {
            # "capex_required" omitted deliberately
            "expected_roi": 0.20,
            "timeline_months": 10,
            "additional_capacity_units": 1_000,
        }
        valid, diagnostics = validate_action(action, target_state, params)
        self.assertFalse(valid)
        self.assertTrue(any("Missing required parameter 'capex_required'" in d for d in diagnostics))

    def test_missing_metric_diagnostic(self):
        action = KineticActionType(
            action_name="CustomCheck",
            target_entity_type="Company",
            preconditions=[
                ActionPrecondition(
                    metric_name="non_existent_metric",
                    operator=">=",
                    threshold_value=100,
                    rationale="Must exist",
                )
            ],
        )
        valid, diagnostics = validate_action(action, {}, {})
        self.assertFalse(valid)
        self.assertTrue(any("non_existent_metric' not found" in d for d in diagnostics))


class TestStateMutationSimulation(unittest.TestCase):
    """Test digital twin state mutation execution and idempotency."""

    def setUp(self):
        self.actions = get_standard_casing_actions()

    def test_state_immutability(self):
        action = self.actions["ExpandCapacity"]
        original_state = {
            "capex_budget": 5_000_000,
            "capacity_units": 10_000,
        }
        state_copy = copy.deepcopy(original_state)
        params = {
            "capex_required": 2_000_000,
            "expected_roi": 0.20,
            "timeline_months": 12,
            "additional_capacity_units": 3_000,
        }
        new_state = simulate_action(action, original_state, params)

        # Original state must remain untouched
        self.assertEqual(original_state, state_copy)
        self.assertEqual(original_state["capex_budget"], 5_000_000)

        # New state must reflect mutations
        self.assertEqual(new_state["capex_budget"], 3_000_000)
        self.assertEqual(new_state["capacity_units"], 13_000)

    def test_procure_automated_depot_simulation(self):
        action = self.actions["ProcureAutomatedDepot"]
        target_state = {
            "unencumbered_cash_reserve": 20_000_000,
            "automated_depot_count": 2,
            "throughput_capacity": 15_000,
        }
        params = {
            "depot_cost": 7_000_000,
            "logistics_throughput": 8_000,
            "payback_period_years": 2.5,
            "throughput_capacity_added": 12_000,
        }
        simulated = simulate_action(action, target_state, params)
        self.assertEqual(simulated["unencumbered_cash_reserve"], 13_000_000)
        self.assertEqual(simulated["automated_depot_count"], 3)
        self.assertEqual(simulated["throughput_capacity"], 27_000)

    def test_adjust_pricing_tier_simulation(self):
        action = self.actions["AdjustPricingTier"]
        target_state = {
            "unit_price": 50.0,
            "pricing_tier_adjusted": False,
        }
        params = {
            "price_elasticity": -0.8,
            "churn_rate_projected": 0.02,
            "competitive_parity_ratio": 1.02,
            "price_delta_amount": 5.5,
        }
        simulated = simulate_action(action, target_state, params)
        self.assertEqual(simulated["unit_price"], 55.5)
        self.assertTrue(simulated["pricing_tier_adjusted"])

    def test_implement_vendor_sla_simulation(self):
        action = self.actions["ImplementVendorSLA"]
        target_state = {
            "vendors_under_sla": 3,
            "sla_governance_active": False,
        }
        params = {
            "alternative_supplier_count": 4,
            "penalty_clause_feasibility": True,
            "sla_coverage_delta": 5,
        }
        simulated = simulate_action(action, target_state, params)
        self.assertEqual(simulated["vendors_under_sla"], 8)
        self.assertTrue(simulated["sla_governance_active"])

    def test_dot_path_nested_state_mutation(self):
        action = KineticActionType(
            action_name="NestedUpdate",
            target_entity_type="Company",
            state_mutations=[
                StateMutation(
                    target_property="financials.balance_sheet.cash",
                    mutation_type="subtract",
                    value="$spend_amount",
                    description="Deduct cash",
                ),
                StateMutation(
                    target_property="operations.metrics.active_nodes",
                    mutation_type="add",
                    value=2,
                    description="Increment active nodes",
                ),
                StateMutation(
                    target_property="meta.tags",
                    mutation_type="append",
                    value="transformed",
                    description="Tag state",
                ),
            ],
        )
        initial_state = {
            "financials": {"balance_sheet": {"cash": 1000}},
            "operations": {"metrics": {"active_nodes": 5}},
            "meta": {"tags": ["initial"]},
        }
        params = {"spend_amount": 250}
        simulated = simulate_action(action, initial_state, params)
        self.assertEqual(simulated["financials"]["balance_sheet"]["cash"], 750)
        self.assertEqual(simulated["operations"]["metrics"]["active_nodes"], 7)
        self.assertEqual(simulated["meta"]["tags"], ["initial", "transformed"])

    def test_multiplication_and_division_mutations(self):
        action = KineticActionType(
            action_name="ScaleMetrics",
            target_entity_type="ProductLine",
            state_mutations=[
                StateMutation(
                    target_property="multiplier_val",
                    mutation_type="multiply",
                    value=1.5,
                ),
                StateMutation(
                    target_property="divisor_val",
                    mutation_type="divide",
                    value=2.0,
                ),
            ],
        )
        initial_state = {"multiplier_val": 10.0, "divisor_val": 20.0}
        simulated = simulate_action(action, initial_state, {})
        self.assertAlmostEqual(simulated["multiplier_val"], 15.0)
        self.assertAlmostEqual(simulated["divisor_val"], 10.0)

    def test_action_convenience_methods(self):
        action = self.actions["ExpandCapacity"]
        target_state = {"capex_budget": 5_000_000, "capacity_units": 1000}
        params = {
            "capex_required": 1_000_000,
            "expected_roi": 0.25,
            "timeline_months": 8,
            "additional_capacity_units": 500,
        }
        # Test action.validate()
        valid, diags = action.validate(target_state, params)
        self.assertTrue(valid)
        self.assertEqual(diags, [])

        # Test action.simulate()
        updated = action.simulate(target_state, params)
        self.assertEqual(updated["capex_budget"], 4_000_000)
        self.assertEqual(updated["capacity_units"], 1500)


class TestScopeEnvelopeAndValueCreation(unittest.TestCase):
    """Test ScopeEnvelope (Time * Resources), ValueCreationEngine, and StrategicPillar models."""

    def test_scope_envelope_instantiation(self):
        cost = CostDrivers(
            capex_outlay=5_000_000.0,
            annual_opex=400_000.0,
            headcount_fte=15,
            partner_commitments=500_000.0,
        )
        phase1 = PhaseDefinition(
            phase_number=1,
            phase_name="Pilot & Infrastructure",
            start_month=0,
            end_month=6,
            milestones=["Setup initial hub", "Contract 3PL"],
            go_no_go_gate="SLA verified across 100 test runs",
        )
        scope = ScopeEnvelope(
            timeline_months=18,
            implementation_phases=[phase1],
            payback_horizon_years=2.0,
            cost_drivers=cost,
        )
        self.assertEqual(scope.timeline_months, 18)
        self.assertEqual(len(scope.implementation_phases), 1)
        self.assertEqual(scope.cost_drivers.capex_outlay, 5_000_000.0)
        self.assertEqual(scope.cost_drivers.headcount_fte, 15)

    def test_value_creation_engine(self):
        vce = ValueCreationEngine(
            volume_drivers=["Capture +15% regional market share via HoReCa"],
            pricing_drivers=["Shift mix to premium craft (+20% ASP)"],
            unit_contribution_margin=4.50,
            projected_annual_revenue=12_000_000.0,
            projected_roi=0.28,
        )
        self.assertEqual(len(vce.volume_drivers), 1)
        self.assertEqual(len(vce.pricing_drivers), 1)
        self.assertEqual(vce.projected_roi, 0.28)

    def test_strategic_pillar_definition(self):
        actions = get_standard_casing_actions()
        action = actions["ExpandCapacity"]
        pillar = StrategicPillarDefinition(
            pillar_id="pillar_1",
            stage_title="Stage 1. How should Carlsberg expand distribution? (Scale direct HoReCa routes)",
            core_headline="Scale direct HoReCa distribution across high-density urban hubs.",
            actions=[action],
            scope_envelope=action.scope_envelope,
            value_creation=action.value_creation,
            governance_lead="Chief Commercial Officer",
            mitigated_bottlenecks=["bn_capacity_wall"],
        )
        self.assertEqual(pillar.pillar_id, "pillar_1")
        self.assertIn("bn_capacity_wall", pillar.mitigated_bottlenecks)
        self.assertIsNotNone(pillar.scope_envelope)
        self.assertEqual(pillar.scope_envelope.timeline_months, 18)

    def test_standard_actions_have_rich_scope_and_governance(self):
        actions = get_standard_casing_actions()
        for name, action in actions.items():
            self.assertIsNotNone(action.scope_envelope, f"{name} missing scope_envelope")
            self.assertIsNotNone(action.value_creation, f"{name} missing value_creation")
            self.assertIsNotNone(action.primary_sponsor, f"{name} missing primary_sponsor")
            self.assertIsNotNone(action.internal_operator, f"{name} missing internal_operator")
            self.assertGreater(action.scope_envelope.timeline_months, 0)
            self.assertGreater(len(action.scope_envelope.implementation_phases), 0)
            self.assertGreater(len(action.value_creation.volume_drivers), 0)
            self.assertGreater(len(action.value_creation.pricing_drivers), 0)


if __name__ == "__main__":
    unittest.main()
