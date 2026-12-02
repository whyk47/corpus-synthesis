#!/usr/bin/env python3
"""Palantir AIP-style Kinetic Ontology & Action Type Validation Engine.

Defines executable business actions (KineticActionType) with explicit precondition
gates (operational, financial, feasibility limits), state mutation specifications,
second-order risk profiles, and digital twin simulation.

Story: CS10 & CS11 (Corpus Synthesis Strategic Casing Architecture)
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Metric Synonyms & Aliases for Resilient State Resolution
# ---------------------------------------------------------------------------

METRIC_ALIASES: Dict[str, List[str]] = {
    "capex_budget": ["available_capex", "budget_capex", "capex_reserve"],
    "capex_required": ["capex", "required_capex", "capital_expenditure"],
    "expected_roi": ["roi", "projected_roi", "hurdle_roi", "return_on_investment"],
    "timeline_months": ["timeline", "project_timeline_months", "duration_months", "months"],
    "unencumbered_cash_reserve": ["cash_reserve", "unencumbered_cash", "cash", "available_cash"],
    "logistics_throughput": [
        "logistics_throughput_demand",
        "throughput_pallets_per_day",
        "daily_throughput",
        "throughput_units",
    ],
    "payback_period_years": ["payback_period", "payback_years", "payback"],
    "price_elasticity": ["elasticity", "price_elasticity_coefficient", "ped"],
    "churn_rate_projected": [
        "churn_tolerance",
        "projected_churn",
        "churn_rate",
        "projected_churn_pct",
        "customer_churn",
    ],
    "competitive_parity_ratio": [
        "competitive_parity",
        "competitive_parity_index",
        "parity_ratio",
        "parity_index",
    ],
    "alternative_supplier_count": [
        "supplier_count",
        "alternative_suppliers",
        "qualified_suppliers",
    ],
    "penalty_clause_feasibility": [
        "penalty_clause_feasible",
        "penalty_feasibility",
        "penalty_clause_enforceable",
    ],
    "annual_opex": ["opex", "operating_expenditure", "recurring_opex", "operating_costs"],
    "headcount_fte": ["headcount", "fte", "staffing", "fte_count", "personnel"],
    "partner_commitments": ["partner_spend", "partner_cost", "contract_commitments", "partner_contracts"],
    "unit_contribution_margin": ["contribution_margin", "unit_margin", "cm_per_unit", "gross_margin"],
    "projected_annual_revenue": ["annual_revenue", "projected_revenue", "revenue_run_rate", "target_revenue"],
}

_SENTINEL = object()


# ---------------------------------------------------------------------------
# Pydantic Core Models
# ---------------------------------------------------------------------------

class ActionPrecondition(BaseModel):
    """Precondition gate governing executable business actions.

    Attributes:
        metric_name: Target metric or parameter name to evaluate.
        operator: Comparison operator ('>=', '<=', '==', '!=', 'in', 'not in', '>', '<').
        threshold_value: Target threshold value or parameter reference (e.g. '$capex_required').
        rationale: Explicit business or operational rationale justifying the precondition.
    """

    metric_name: str
    operator: str = Field(
        description="Comparison operator: '>=', '<=', '==', '!=', 'in', 'not in', '>', '<'"
    )
    threshold_value: Any
    rationale: str

    @field_validator("operator")
    @classmethod
    def validate_operator(cls, v: str) -> str:
        clean = v.strip().lower()
        valid_ops = {">=", "<=", "==", "!=", "in", "not in", ">", "<", "=", "<>", "contains"}
        if clean not in valid_ops:
            raise ValueError(
                f"Unsupported operator '{v}'. Must be one of: {sorted(valid_ops)}"
            )
        return clean


class StateMutation(BaseModel):
    """State mutation defining digital twin transitions upon action execution.

    Attributes:
        target_property: State property key or dot-path (e.g. 'capacity_units' or 'financials.capex').
        mutation_type: Operation type ('add', 'subtract', 'set', 'multiply', 'divide', 'append').
        value: Mutation value or parameter reference (e.g. '$additional_capacity_units').
        description: Functional description of the state transformation.
    """

    target_property: str
    mutation_type: str = Field(
        description="'add', 'subtract', 'set', 'multiply', 'divide', 'append', or 'remove'"
    )
    value: Any
    description: str = ""

    @field_validator("mutation_type")
    @classmethod
    def validate_mutation_type(cls, v: str) -> str:
        clean = v.strip().lower()
        valid_types = {"add", "subtract", "set", "multiply", "divide", "append", "remove"}
        if clean not in valid_types:
            raise ValueError(
                f"Unsupported mutation_type '{v}'. Must be one of: {sorted(valid_types)}"
            )
        return clean


class SecondOrderRisk(BaseModel):
    """Identified second-order consequence or vulnerability introduced by the action.

    Attributes:
        risk_description: Description of the second-order vulnerability or market reaction.
        severity: Severity classification ('low', 'medium', 'high', 'critical').
        mitigation_lever: Specific operational or strategic lever designed to neutralize the risk.
    """

    risk_description: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    mitigation_lever: str

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, v: Any) -> str:
        if isinstance(v, str):
            v_lower = v.strip().lower()
            if v_lower in {"low", "medium", "high", "critical"}:
                return v_lower
        return v


class PhaseDefinition(BaseModel):
    """Execution phase milestone within an implementation plan.

    Attributes:
        phase_number: Ordinal phase index (e.g. 1, 2, 3).
        phase_name: Descriptive phase title (e.g. 'Phase 1: Pilot & Infrastructure Foundation').
        start_month: Starting month offset (e.g. 0).
        end_month: Completion month offset (e.g. 6).
        milestones: List of concrete deliverables or operational checkpoints.
        go_no_go_gate: Quantitative decision gate required to unlock subsequent phase funding.
    """

    phase_number: int = 1
    phase_name: str
    start_month: int = 0
    end_month: int = 6
    milestones: List[str] = Field(default_factory=list)
    go_no_go_gate: str = ""


class CostDrivers(BaseModel):
    """Resource inputs and financial cost drivers governing execution.

    Attributes:
        capex_outlay: Upfront capital expenditure (USD).
        annual_opex: Recurring annual operating expenditure (USD/year).
        headcount_fte: Dedicated full-time employee staffing required.
        partner_commitments: Guaranteed financial or volume commitments to external partners (USD).
    """

    capex_outlay: float = 0.0
    annual_opex: float = 0.0
    headcount_fte: int = 0
    partner_commitments: float = 0.0


class ScopeEnvelope(BaseModel):
    """Defined boundary of an intervention: Scope = Time * Resources.

    Attributes:
        timeline_months: Total implementation duration in months.
        implementation_phases: Ordered execution phases with go/no-go gates.
        payback_horizon_years: Expected capital payback period in years.
        cost_drivers: Sourced resource and cost driver specifications.
    """

    timeline_months: int = 12
    implementation_phases: List[PhaseDefinition] = Field(default_factory=list)
    payback_horizon_years: float = 2.0
    cost_drivers: CostDrivers = Field(default_factory=CostDrivers)


class ValueCreationEngine(BaseModel):
    """Symmetrical revenue and margin value creation levers.

    Attributes:
        volume_drivers: Levers expanding quantity/reach (e.g. customer acquisition, account penetration, retention).
        pricing_drivers: Levers improving realization/mix (e.g. premium tiering, ASP expansion, discount discipline).
        unit_contribution_margin: Incremental gross/contribution margin per unit or transaction.
        projected_annual_revenue: Anticipated annualized gross revenue run-rate (USD).
        projected_roi: Projected return on investment (decimal, e.g. 0.25 for 25%).
    """

    volume_drivers: List[str] = Field(default_factory=list)
    pricing_drivers: List[str] = Field(default_factory=list)
    unit_contribution_margin: Optional[float] = None
    projected_annual_revenue: Optional[float] = None
    projected_roi: Optional[float] = None


class KineticActionType(BaseModel):
    """Palantir AIP Kinetic Action Type representation with Scope & Governance.

    Defines an executable, bound business intervention with precondition validation,
    state mutation simulation, second-order risk auditing, scope envelope,
    value creation drivers, governance ownership, and adversarial benchmarks.
    """

    action_name: str
    target_entity_type: str = Field(
        description="Target entity type, e.g. 'Company', 'BusinessUnit', 'LogisticsDepot', 'ProductLine'"
    )
    description: str = ""
    required_parameters: Dict[str, str] = Field(default_factory=dict)
    preconditions: List[ActionPrecondition] = Field(default_factory=list)
    state_mutations: List[StateMutation] = Field(default_factory=list)
    second_order_risks: List[SecondOrderRisk] = Field(default_factory=list)
    audit_event_type: str = "ACTION_EXECUTED"

    # Enhanced Scope & Business Architecture (Scope = Time * Resources)
    scope_envelope: Optional[ScopeEnvelope] = None
    value_creation: Optional[ValueCreationEngine] = None

    # Governance & Ownership
    primary_sponsor: Optional[str] = Field(
        default=None,
        description="Executive P&L owner accountable for results (e.g., Chief Commercial Officer, COO, CFO)",
    )
    internal_operator: Optional[str] = Field(
        default=None,
        description="Frontline operational unit leading tactical execution (e.g., Route-to-Market Field Ops, Digital Logistics)",
    )

    # Multi-Party Ecosystem
    ecosystem_partners: List[str] = Field(
        default_factory=list,
        description="External partners required for execution (e.g., 3PL carriers, CDMO, tier-1 suppliers, distributors)",
    )
    contract_mechanism: Optional[str] = Field(
        default=None,
        description="Contractual mechanism binding external partners (e.g., 3-year SLA with liquidated damages, revenue-share JV)",
    )

    # Epistemic Rigour & Adversarial Benchmarks
    mitigates_bottleneck: Optional[str] = Field(
        default=None,
        description="Specific bottleneck or constraint resolved by this action",
    )
    benchmark_success: Optional[str] = Field(
        default=None,
        description="Empirical precedent demonstrating successful execution",
    )
    benchmark_antipattern: Optional[str] = Field(
        default=None,
        description="Cautionary industry precedent or pitfall to avoid",
    )
    evidence_tier: Literal["empirical_observed", "proxy_transferred", "heuristic_assumed"] = "empirical_observed"
    is_trivial_baseline: bool = False

    def validate(
        self, target_state: Dict[str, Any], params: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """Convenience method delegating to validate_action."""
        return validate_action(self, target_state, params)

    def simulate(
        self, target_state: Dict[str, Any], params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Convenience method delegating to simulate_action."""
        return simulate_action(self, target_state, params)


class StrategicPillarDefinition(BaseModel):
    """Represents an issue tree strategic pillar (Stage N recommendation workstream).

    Attributes:
        pillar_id: Unique string identifier (e.g. 'pillar_1').
        stage_title: Standardized issue tree title: 'Stage N. [question answered] ([brief answer])'.
        core_headline: Validated topic sentence (<= 14 words target, 20 max, no machinery).
        actions: Sequence of KineticActionType interventions implementing this pillar.
        scope_envelope: Aggregated Scope = Time * Resources envelope across actions.
        value_creation: Aggregated volume, price, and contribution margin drivers.
        governance_lead: Executive P&L sponsor.
        mitigated_bottlenecks: List of Bottleneck IDs resolved by this pillar.
    """

    pillar_id: str
    stage_title: str
    core_headline: str
    actions: List[KineticActionType] = Field(default_factory=list)
    scope_envelope: Optional[ScopeEnvelope] = None
    value_creation: Optional[ValueCreationEngine] = None
    governance_lead: Optional[str] = None
    mitigated_bottlenecks: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Path Navigation & Resolution Helpers
# ---------------------------------------------------------------------------

def _get_by_path(data: Dict[str, Any], path: str) -> Any:
    """Retrieve value from dict supporting top-level keys and dot-delimited paths."""
    if not isinstance(data, dict):
        return _SENTINEL
    if path in data:
        return data[path]
    parts = path.split(".")
    curr: Any = data
    for p in parts:
        if isinstance(curr, dict) and p in curr:
            curr = curr[p]
        else:
            return _SENTINEL
    return curr


def _set_by_path(data: Dict[str, Any], path: str, value: Any) -> None:
    """Set value in dict supporting top-level keys and dot-delimited paths."""
    parts = path.split(".")
    curr = data
    for p in parts[:-1]:
        if p not in curr or not isinstance(curr[p], dict):
            curr[p] = {}
        curr = curr[p]
    curr[parts[-1]] = value


def resolve_metric(
    key: str,
    target_state: Dict[str, Any],
    params: Dict[str, Any],
    aliases: Optional[Dict[str, List[str]]] = None,
) -> Tuple[bool, Any]:
    """Resolves a metric name from action params or entity target_state.

    Prioritizes explicit action params first, then target_state, then known synonyms.
    """
    # 1. Direct check in params
    val = _get_by_path(params, key)
    if val is not _SENTINEL:
        return True, val

    # 2. Direct check in target_state
    val = _get_by_path(target_state, key)
    if val is not _SENTINEL:
        return True, val

    # 3. Check aliases if configured
    alias_dict = aliases or METRIC_ALIASES
    if key in alias_dict:
        for alias in alias_dict[key]:
            val = _get_by_path(params, alias)
            if val is not _SENTINEL:
                return True, val
            val = _get_by_path(target_state, alias)
            if val is not _SENTINEL:
                return True, val

    return False, None


def resolve_threshold(
    threshold_value: Any,
    target_state: Dict[str, Any],
    params: Dict[str, Any],
) -> Any:
    """Resolves dynamic threshold values.

    If threshold_value is a reference starting with '$' (e.g. '$capex_required'),
    it looks up the corresponding parameter or state value.
    """
    if isinstance(threshold_value, str) and threshold_value.startswith("$"):
        var_name = threshold_value[1:]
        found, val = resolve_metric(var_name, target_state, params)
        if found:
            return val
    elif isinstance(threshold_value, str) and threshold_value in params:
        return params[threshold_value]
    return threshold_value


def resolve_mutation_value(
    val: Any,
    target_state: Dict[str, Any],
    params: Dict[str, Any],
) -> Any:
    """Resolves mutation values, handling parameter references ('$param_name' or direct param key)."""
    if isinstance(val, str):
        if val.startswith("$"):
            var_name = val[1:]
            found, resolved = resolve_metric(var_name, target_state, params)
            if found:
                return resolved
        elif val in params:
            return params[val]
    return val


def evaluate_operator(actual: Any, operator: str, threshold: Any) -> bool:
    """Evaluates a relational or membership comparison operator."""
    op = operator.strip().lower()
    if op in (">=", "gte"):
        return actual >= threshold
    elif op in ("<=", "lte"):
        return actual <= threshold
    elif op in (">", "gt"):
        return actual > threshold
    elif op in ("<", "lt"):
        return actual < threshold
    elif op in ("==", "=", "eq"):
        return actual == threshold
    elif op in ("!=", "<>", "ne"):
        return actual != threshold
    elif op in ("in",):
        return actual in threshold
    elif op in ("not in", "notin"):
        return actual not in threshold
    elif op in ("contains",):
        return threshold in actual
    else:
        raise ValueError(f"Unsupported comparison operator: '{operator}'")


# ---------------------------------------------------------------------------
# Validation & Simulation Core Functions
# ---------------------------------------------------------------------------

def validate_action(
    action: KineticActionType,
    target_state: Dict[str, Any],
    params: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Evaluates all preconditions against the entity's current state and action parameters.

    Returns:
        (True, []) if all required parameters are present and all preconditions pass.
        (False, [list of explicit diagnostic failure reasons]) if any checks fail.
    """
    failures: List[str] = []

    # 1. Validate presence of required parameters
    for param_name, desc in action.required_parameters.items():
        found, _ = resolve_metric(param_name, target_state, params, METRIC_ALIASES)
        if not found:
            failures.append(
                f"Missing required parameter '{param_name}': {desc}"
            )

    # 2. Evaluate each precondition gate
    for precondition in action.preconditions:
        found, actual = resolve_metric(
            precondition.metric_name, target_state, params, METRIC_ALIASES
        )
        if not found:
            failures.append(
                f"Precondition metric '{precondition.metric_name}' not found in target state or action parameters. "
                f"Rationale: {precondition.rationale}"
            )
            continue

        threshold = resolve_threshold(
            precondition.threshold_value, target_state, params
        )

        try:
            passed = evaluate_operator(actual, precondition.operator, threshold)
        except Exception as exc:
            failures.append(
                f"Precondition comparison error on '{precondition.metric_name}': cannot evaluate "
                f"{actual!r} {precondition.operator} {threshold!r} ({exc}). Rationale: {precondition.rationale}"
            )
            continue

        if not passed:
            failures.append(
                f"Precondition failed for '{precondition.metric_name}': actual value {actual!r} "
                f"is not {precondition.operator} {threshold!r}. Rationale: {precondition.rationale}"
            )

    return (len(failures) == 0, failures)


def simulate_action(
    action: KineticActionType,
    target_state: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Applies state mutations to return the updated digital twin state.

    Performs a deep copy of target_state to ensure pure, idempotent execution.
    """
    new_state = copy.deepcopy(target_state)

    for mutation in action.state_mutations:
        resolved_val = resolve_mutation_value(mutation.value, new_state, params)
        m_type = mutation.mutation_type.strip().lower()
        curr_val = _get_by_path(new_state, mutation.target_property)
        if curr_val is _SENTINEL:
            curr_val = None

        if m_type == "set":
            _set_by_path(new_state, mutation.target_property, resolved_val)
        elif m_type == "add":
            base = curr_val if curr_val is not None else 0
            _set_by_path(new_state, mutation.target_property, base + resolved_val)
        elif m_type == "subtract":
            base = curr_val if curr_val is not None else 0
            _set_by_path(new_state, mutation.target_property, base - resolved_val)
        elif m_type == "multiply":
            base = curr_val if curr_val is not None else 1
            _set_by_path(new_state, mutation.target_property, base * resolved_val)
        elif m_type == "divide":
            base = curr_val if curr_val is not None else 1
            _set_by_path(new_state, mutation.target_property, base / resolved_val)
        elif m_type == "append":
            base = list(curr_val) if isinstance(curr_val, (list, tuple)) else ([] if curr_val is None else [curr_val])
            base.append(resolved_val)
            _set_by_path(new_state, mutation.target_property, base)
        elif m_type == "remove":
            if isinstance(curr_val, list):
                if resolved_val in curr_val:
                    curr_val.remove(resolved_val)
                _set_by_path(new_state, mutation.target_property, curr_val)
            elif isinstance(curr_val, dict):
                curr_val.pop(str(resolved_val), None)
                _set_by_path(new_state, mutation.target_property, curr_val)
        else:
            raise ValueError(f"Unsupported mutation_type: '{mutation.mutation_type}'")

    return new_state


# ---------------------------------------------------------------------------
# Standard Strategic Casing Action Library
# ---------------------------------------------------------------------------

def get_standard_casing_actions() -> Dict[str, KineticActionType]:
    """Factory function producing standard strategic casing kinetic actions.

    Includes:
      1. ExpandCapacity: Checks CapEx budget, minimum ROI hurdle rate, and execution timeline <= 18 months.
      2. ProcureAutomatedDepot: Checks unencumbered cash reserve >= $10M, logistics throughput threshold,
         and payback period <= 3.5 years.
      3. AdjustPricingTier: Checks price elasticity bounds, churn tolerance <= 5%, and competitive parity.
      4. ImplementVendorSLA: Checks alternative supplier count >= 2 and penalty clause feasibility.
    """
    actions: Dict[str, KineticActionType] = {}

    # 1. ExpandCapacity
    actions["ExpandCapacity"] = KineticActionType(
        action_name="ExpandCapacity",
        target_entity_type="BusinessUnit",
        description=(
            "Expands production or operational capacity across manufacturing/distribution facilities "
            "subject to CapEx budget allocation, return hurdle rate, and execution timeline limits."
        ),
        required_parameters={
            "capex_required": "Total capital expenditure required for capacity expansion (USD)",
            "expected_roi": "Projected return on investment (decimal, e.g. 0.15 for 15%)",
            "timeline_months": "Project execution timeline in months (must be <= 18)",
            "additional_capacity_units": "Net incremental production capacity units added",
        },
        preconditions=[
            ActionPrecondition(
                metric_name="capex_budget",
                operator=">=",
                threshold_value="$capex_required",
                rationale="Entity must have sufficient CapEx budget allocated to fund the required capacity expansion.",
            ),
            ActionPrecondition(
                metric_name="expected_roi",
                operator=">=",
                threshold_value=0.15,
                rationale="Projected ROI must meet or exceed the corporate hurdle rate of 15% (0.15).",
            ),
            ActionPrecondition(
                metric_name="timeline_months",
                operator="<=",
                threshold_value=18,
                rationale="Project execution timeline must not exceed 18 months to capture market window and avoid obsolescence.",
            ),
        ],
        state_mutations=[
            StateMutation(
                target_property="capacity_units",
                mutation_type="add",
                value="$additional_capacity_units",
                description="Increase operational capacity units",
            ),
            StateMutation(
                target_property="capex_budget",
                mutation_type="subtract",
                value="$capex_required",
                description="Deduct allocated CapEx from available capital budget",
            ),
        ],
        second_order_risks=[
            SecondOrderRisk(
                risk_description="Long-lead equipment delivery delays lead to construction slippage and idle labor costs.",
                severity="medium",
                mitigation_lever="Pre-order critical path machinery and negotiate guaranteed delivery SLAs with supplier liquidated damages.",
            ),
            SecondOrderRisk(
                risk_description="Fixed overhead cost inflation increases break-even volume if market demand softens.",
                severity="high",
                mitigation_lever="Deploy modular staged capacity increments tied to pre-sold long-term customer volume contracts.",
            ),
        ],
        audit_event_type="EXPAND_CAPACITY_ACTION_COMMITTED",
        scope_envelope=ScopeEnvelope(
            timeline_months=18,
            payback_horizon_years=2.5,
            cost_drivers=CostDrivers(
                capex_outlay=15_000_000.0,
                annual_opex=1_200_000.0,
                headcount_fte=45,
                partner_commitments=2_500_000.0,
            ),
            implementation_phases=[
                PhaseDefinition(
                    phase_number=1,
                    phase_name="Facility Engineering & Equipment Procurement",
                    start_month=0,
                    end_month=4,
                    milestones=["Site engineering sign-off", "Long-lead equipment purchase orders placed"],
                    go_no_go_gate="Vendor delivery schedules contractually locked with liquidated damages",
                ),
                PhaseDefinition(
                    phase_number=2,
                    phase_name="Civil Installation & Utility Commissioning",
                    start_month=5,
                    end_month=12,
                    milestones=["Civil works completed", "Robotic line installation dry-run"],
                    go_no_go_gate="Pilot batch yield exceeds 95% threshold across 5 test runs",
                ),
                PhaseDefinition(
                    phase_number=3,
                    phase_name="Commercial Ramp-Up & Full Production",
                    start_month=13,
                    end_month=18,
                    milestones=["Shift staffing certified", "Full commercial production handover"],
                    go_no_go_gate="Demonstrated sustained nameplate throughput for 30 consecutive days",
                ),
            ],
        ),
        value_creation=ValueCreationEngine(
            volume_drivers=["Fulfill unserved Tier-1 enterprise customer demand backlog (+30% throughput)"],
            pricing_drivers=["Capture raw material bulk volume discounts (-4% procurement unit cost)"],
            projected_annual_revenue=25_000_000.0,
            projected_roi=0.18,
        ),
        primary_sponsor="Chief Operating Officer",
        internal_operator="Manufacturing & Engineering Operations",
        ecosystem_partners=["OEM Equipment Vendor", "Industrial Construction Contractor"],
        contract_mechanism="Turnkey EPC contract with guaranteed completion liquidated damages",
        mitigates_bottleneck="Manufacturing line throughput bottleneck",
        benchmark_success="Foxconn Zhengzhou modular line expansion 2020",
        benchmark_antipattern="Tesla Model 3 initial 'alien dreadnought' over-automation bottleneck 2017",
        evidence_tier="empirical_observed",
    )

    # 2. ProcureAutomatedDepot
    actions["ProcureAutomatedDepot"] = KineticActionType(
        action_name="ProcureAutomatedDepot",
        target_entity_type="LogisticsDepot",
        description=(
            "Procures automated material handling robotics and autonomous warehouse infrastructure "
            "for high-volume logistics depots."
        ),
        required_parameters={
            "depot_cost": "Total acquisition, installation, and commissioning cost (USD)",
            "logistics_throughput": "Forecasted daily logistics throughput volume (units or pallets/day)",
            "payback_period_years": "Estimated capital payback period in years (must be <= 3.5)",
            "throughput_capacity_added": "Incremental automated throughput capacity (units/day)",
        },
        preconditions=[
            ActionPrecondition(
                metric_name="unencumbered_cash_reserve",
                operator=">=",
                threshold_value=10_000_000,
                rationale="Entity must maintain at least $10M in unencumbered cash reserves to fund automation without liquidity strain.",
            ),
            ActionPrecondition(
                metric_name="logistics_throughput",
                operator=">=",
                threshold_value=5000,
                rationale="Logistics throughput demand must meet or exceed 5,000 units/day to justify depot automation fixed costs.",
            ),
            ActionPrecondition(
                metric_name="payback_period_years",
                operator="<=",
                threshold_value=3.5,
                rationale="Capital payback period must be 3.5 years or less to meet infrastructure investment hurdle criteria.",
            ),
        ],
        state_mutations=[
            StateMutation(
                target_property="unencumbered_cash_reserve",
                mutation_type="subtract",
                value="$depot_cost",
                description="Deduct depot capital procurement cost from unencumbered cash reserves",
            ),
            StateMutation(
                target_property="automated_depot_count",
                mutation_type="add",
                value=1,
                description="Increment active automated logistics depot count",
            ),
            StateMutation(
                target_property="throughput_capacity",
                mutation_type="add",
                value="$throughput_capacity_added",
                description="Add automated throughput capacity to total network capacity",
            ),
        ],
        second_order_risks=[
            SecondOrderRisk(
                risk_description="Warehouse Management System (WMS) robotics integration bugs cause initial fulfillment outages.",
                severity="high",
                mitigation_lever="Mandate 60-day dual-run shadow operations with manual failover protocols prior to cutover.",
            ),
            SecondOrderRisk(
                risk_description="Technician workforce skills gap for maintaining robotics hardware increases unplanned downtime.",
                severity="medium",
                mitigation_lever="Contract 3-year OEM comprehensive maintenance service agreement with structured technician training.",
            ),
        ],
        audit_event_type="PROCURE_AUTOMATED_DEPOT_ACTION_COMMITTED",
        scope_envelope=ScopeEnvelope(
            timeline_months=14,
            payback_horizon_years=3.0,
            cost_drivers=CostDrivers(
                capex_outlay=12_000_000.0,
                annual_opex=800_000.0,
                headcount_fte=12,
                partner_commitments=1_800_000.0,
            ),
            implementation_phases=[
                PhaseDefinition(
                    phase_number=1,
                    phase_name="Depot Retrofitting & WMS Integration",
                    start_month=0,
                    end_month=3,
                    milestones=["Depot floor laser leveling completed", "WMS software API test pass"],
                    go_no_go_gate="Core ERP and WMS message broker latency verified < 15ms",
                ),
                PhaseDefinition(
                    phase_number=2,
                    phase_name="Autonomous Mobile Robot Commissioning",
                    start_month=4,
                    end_month=10,
                    milestones=["Fleet of 40 AMR robotics delivered", "Dynamic slotting algorithms tuned"],
                    go_no_go_gate="Automated pick-and-pack dry run exceeds 5,000 pallets/day throughput",
                ),
                PhaseDefinition(
                    phase_number=3,
                    phase_name="Operational Cutover & Shadow Run",
                    start_month=11,
                    end_month=14,
                    milestones=["Dual-run shadow operations concluded", "Full automated dispatch live"],
                    go_no_go_gate="Zero order dispatch halts and 99.8% order accuracy across 30 days",
                ),
            ],
        ),
        value_creation=ValueCreationEngine(
            volume_drivers=["Logistics dispatch capability expanded from 3,000 to 8,000 pallets/day"],
            pricing_drivers=["Per-pallet warehouse handling cost reduction (-38%)"],
            projected_annual_revenue=18_000_000.0,
            projected_roi=0.22,
        ),
        primary_sponsor="VP of Global Supply Chain",
        internal_operator="Logistics Distribution & Warehousing",
        ecosystem_partners=["Dematic Robotics", "WMS Enterprise Integrator"],
        contract_mechanism="Fixed-price implementation with 5-year tier-1 maintenance SLA",
        mitigates_bottleneck="Cold chain distribution throughput constraint",
        benchmark_success="Amazon Kiva automated fulfillment center rollout",
        benchmark_antipattern="Lidl automated warehouse SAP rollout abandonment 2018",
        evidence_tier="empirical_observed",
    )

    # 3. AdjustPricingTier
    actions["AdjustPricingTier"] = KineticActionType(
        action_name="AdjustPricingTier",
        target_entity_type="ProductLine",
        description=(
            "Optimizes pricing tier structure subject to empirical price elasticity bounds, "
            "customer churn tolerances (<= 5%), and competitive parity corridor."
        ),
        required_parameters={
            "price_elasticity": "Empirical price elasticity coefficient (must be >= -1.5)",
            "churn_rate_projected": "Projected customer churn percentage resulting from price change (must be <= 0.05)",
            "competitive_parity_ratio": "Ratio of new tier price relative to direct competitor benchmark (must be <= 1.10)",
            "price_delta_amount": "Incremental price adjustment amount per unit/subscription",
        },
        preconditions=[
            ActionPrecondition(
                metric_name="price_elasticity",
                operator=">=",
                threshold_value=-1.5,
                rationale="Price elasticity must remain above -1.5 (inelastic to moderately elastic) to avoid revenue destruction.",
            ),
            ActionPrecondition(
                metric_name="churn_rate_projected",
                operator="<=",
                threshold_value=0.05,
                rationale="Projected customer churn must not exceed the maximum operational tolerance threshold of 5% (0.05).",
            ),
            ActionPrecondition(
                metric_name="competitive_parity_ratio",
                operator="<=",
                threshold_value=1.10,
                rationale="Post-adjustment pricing must preserve competitive parity within an acceptable corridor (<= 1.10x benchmark).",
            ),
        ],
        state_mutations=[
            StateMutation(
                target_property="unit_price",
                mutation_type="add",
                value="$price_delta_amount",
                description="Adjust product tier unit price by price delta amount",
            ),
            StateMutation(
                target_property="pricing_tier_adjusted",
                mutation_type="set",
                value=True,
                description="Flag pricing tier as actively adjusted",
            ),
        ],
        second_order_risks=[
            SecondOrderRisk(
                risk_description="Enterprise customer procurement pushback leading to elongated sales and renewal cycles.",
                severity="high",
                mitigation_lever="Offer grandfathered rate freeze for multi-year contract renewals signed prior to price effective date.",
            ),
            SecondOrderRisk(
                risk_description="Competitor predatory undercutting targeting newly repriced product line tier.",
                severity="medium",
                mitigation_lever="Bundle differentiated high-value analytics features to defend tier value proposition.",
            ),
        ],
        audit_event_type="ADJUST_PRICING_TIER_ACTION_COMMITTED",
        scope_envelope=ScopeEnvelope(
            timeline_months=6,
            payback_horizon_years=0.5,
            cost_drivers=CostDrivers(
                capex_outlay=150_000.0,
                annual_opex=200_000.0,
                headcount_fte=4,
                partner_commitments=50_000.0,
            ),
            implementation_phases=[
                PhaseDefinition(
                    phase_number=1,
                    phase_name="Pricing Sensitivity & Willingness-to-Pay Analysis",
                    start_month=0,
                    end_month=2,
                    milestones=["Van Westendorp price sensitivity analysis", "Customer cohort segmentation"],
                    go_no_go_gate="Empirical elasticity validated > -1.5 across key accounts",
                ),
                PhaseDefinition(
                    phase_number=2,
                    phase_name="Account Executive Enablement & Collateral Rollout",
                    start_month=3,
                    end_month=4,
                    milestones=["Sales enablement training completed", "Packaging calculators deployed"],
                    go_no_go_gate="100% sales team certification on revised value proposition",
                ),
                PhaseDefinition(
                    phase_number=3,
                    phase_name="Phased Customer Migration & Telemetry Tracking",
                    start_month=5,
                    end_month=6,
                    milestones=["Contract renewal cycle initiated", "Real-time churn tracking"],
                    go_no_go_gate="Account churn strictly below 5% at 60-day review checkpoint",
                ),
            ],
        ),
        value_creation=ValueCreationEngine(
            volume_drivers=["Preserve >= 95% renewal retention via multi-year price locks"],
            pricing_drivers=["Average Selling Price (ASP) uplift across premium tiers (+12%)"],
            projected_annual_revenue=8_500_000.0,
            projected_roi=1.45,
        ),
        primary_sponsor="Chief Commercial Officer",
        internal_operator="Pricing & Revenue Management",
        benchmark_success="Salesforce multi-tier packaging migration 2023",
        benchmark_antipattern="Netflix Qwikster pricing bifurcation backlash 2011",
        evidence_tier="empirical_observed",
    )

    # 4. ImplementVendorSLA
    actions["ImplementVendorSLA"] = KineticActionType(
        action_name="ImplementVendorSLA",
        target_entity_type="Company",
        description=(
            "Establishes enforceable Service Level Agreements with binding financial penalty clauses "
            "across external vendor supply contracts."
        ),
        required_parameters={
            "alternative_supplier_count": "Count of qualified, active alternative suppliers available (must be >= 2)",
            "penalty_clause_feasibility": "Boolean feasibility flag for penalty clause enforcement in jurisdiction",
            "sla_coverage_delta": "Incremental count of vendor contracts brought under SLA governance",
        },
        preconditions=[
            ActionPrecondition(
                metric_name="alternative_supplier_count",
                operator=">=",
                threshold_value=2,
                rationale="At least 2 qualified alternative suppliers must be active to ensure negotiating leverage and supply continuity.",
            ),
            ActionPrecondition(
                metric_name="penalty_clause_feasibility",
                operator="==",
                threshold_value=True,
                rationale="Penalty clauses must be legally enforceable and contractually feasible without triggering vendor abandonment.",
            ),
        ],
        state_mutations=[
            StateMutation(
                target_property="vendors_under_sla",
                mutation_type="add",
                value="$sla_coverage_delta",
                description="Increment total count of vendor contracts governed by enforceable SLAs",
            ),
            StateMutation(
                target_property="sla_governance_active",
                mutation_type="set",
                value=True,
                description="Activate enterprise-wide vendor SLA governance program",
            ),
        ],
        second_order_risks=[
            SecondOrderRisk(
                risk_description="Vendor retaliatory margin loading or refusal to bid on future RFP cycles.",
                severity="medium",
                mitigation_lever="Pair financial SLA penalties with reciprocal gain-sharing performance bonuses for exceeding delivery targets.",
            ),
            SecondOrderRisk(
                risk_description="Protracted contractual disputes over telemetry accuracy and delay fault attribution.",
                severity="low",
                mitigation_lever="Designate mutually auditable automated telemetry and IoT tracking as sole contractual source of truth.",
            ),
        ],
        audit_event_type="IMPLEMENT_VENDOR_SLA_ACTION_COMMITTED",
        scope_envelope=ScopeEnvelope(
            timeline_months=9,
            payback_horizon_years=1.0,
            cost_drivers=CostDrivers(
                capex_outlay=300_000.0,
                annual_opex=150_000.0,
                headcount_fte=6,
                partner_commitments=0.0,
            ),
            implementation_phases=[
                PhaseDefinition(
                    phase_number=1,
                    phase_name="Vendor Performance Audit & Master Agreement Benchmarking",
                    start_month=0,
                    end_month=3,
                    milestones=["Historical delivery variance audited", "Alternative supplier quotes received"],
                    go_no_go_gate="At least 2 alternative qualified suppliers verified per category",
                ),
                PhaseDefinition(
                    phase_number=2,
                    phase_name="SLA Master Contract Renegotiation",
                    start_month=4,
                    end_month=6,
                    milestones=["Liquidated damage schedules drafted", "Supplier executive roundtables conducted"],
                    go_no_go_gate="80% of top-tier vendor spend renegotiated under revised terms",
                ),
                PhaseDefinition(
                    phase_number=3,
                    phase_name="Automated Telemetry & Compliance Dashboard",
                    start_month=7,
                    end_month=9,
                    milestones=["Real-time supplier telemetry tracking live", "Clawback protocol activated"],
                    go_no_go_gate="System auto-generates auditable monthly performance reconciliation",
                ),
            ],
        ),
        value_creation=ValueCreationEngine(
            volume_drivers=["Supply disruption lead time reduced from 28 to 12 days"],
            pricing_drivers=["Quality defect rate reduction (-65%) and liquidated damage clawbacks"],
            projected_annual_revenue=4_200_000.0,
            projected_roi=0.85,
        ),
        primary_sponsor="Chief Procurement Officer",
        internal_operator="Strategic Sourcing & Vendor Management",
        ecosystem_partners=["Tier-1 Direct Suppliers", "Third-Party Quality Auditor"],
        contract_mechanism="Master Service Agreement with liquidated damages and reciprocal gain-sharing",
        mitigates_bottleneck="Vendor delivery volatility and SLA compliance",
        benchmark_success="Apple Supplier Responsibility Code of Conduct & SLA governance",
        benchmark_antipattern="Boeing 787 unmonitored Tier-2/Tier-3 supplier outsourcing delays 2007",
        evidence_tier="empirical_observed",
    )

    return actions
