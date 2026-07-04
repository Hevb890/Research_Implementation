"""
eval_communication.py
═════════════════════════════════════════════════════════════════════════════
Evaluation harness for the CommunicationModule (NL → tool-calling layer).

Metrics implemented
───────────────────
1. pass@k          — functional correctness (at least one of k calls is correct)
2. Tool Name Accuracy   — does Gemini select the right operator from the registry?
3. Argument Accuracy    — when the tool is right, are the arguments correct?
4. Hallucination Rate   — does Gemini invent tools/args outside the registered set?
5. Schema Compliance    — is the raw Gemini response valid JSON + schema-conformant?

Architecture note
─────────────────
  CommunicationModule.evaluate_situation_with_tools() is called by each
  receiving agent when it gets an incoming CFP/PROPOSE packet.
  It runs two Gemini calls:
    Phase 1: EXECUTE / COUNTER / REJECT decision (JSON)
    Phase 2: tool function call selection (Gemini FunctionDeclaration)

  This harness intercepts Phase 2 (tool selection) and scores it against
  a hand-authored ground-truth test suite derived from Domain.py.

Usage
─────
  export GEMINI_API_KEY=...
  export GEMINI_MODEL_ID=gemini-2.5-flash
  python eval_communication.py               # run all, k=5
  python eval_communication.py --k 10        # pass@10
  python eval_communication.py --cases seller compliance   # subset
"""

import asyncio
import json
import math
import os
import sys
import time
import argparse
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Allow running from the repo root
REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, REPO)

from dotenv import load_dotenv
load_dotenv()

from Agent.Modules.Communication_Module import CommunicationModule
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Core.HTN_Elements import AgentObjective
from Evaluation.Data_Generation.generate_test_cases import load_generated_cases, AGENT_CONTEXT
from Evaluation.LLM_Provider import make_provider, LLMProvider

# ─────────────────────────────────────────────────────────────────────────────
# REGISTERED TOOL NAMES  (ground-truth universe from Domain.py + test_run.py)
# Any name outside this set returned by Gemini = hallucination
# ─────────────────────────────────────────────────────────────────────────────

REGISTERED_OPERATORS = {
    # Buyer
    "FETCH_PRODUCT_DETAILS", "COMPUTE_INITIAL_OFFER", "EVALUATE_FINAL_DEAL",
    "REQUEST_SELLER",
    # Seller
    "CHECK_SELLER_INVENTORY", "COMPUTE_SELLER_COST", "EVALUATE_SELLER_OFFER",
    "REQUEST_CATEGORY",
    # Category
    "APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER", "REQUEST_PRICING",
    # Pricing
    "FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR", "REQUEST_INVENTORY",
    # Inventory
    "VERIFY_STOCK", "RESERVE_STOCK", "GET_WAREHOUSE_LOCATION", "REQUEST_LOGISTICS",
    # Logistics
    "FETCH_SHIPPING_RATES", "COMPUTE_LANDED_COST", "GENERATE_DISPATCH",
    "REQUEST_PAYMENT",
    # Payment
    "FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD", "CONFIRM_PAYMENT",
    "REQUEST_COMPLIANCE",
    # Compliance
    "FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS",
    # test_run.py variant names
    "FETCH_PRODUCT", "COMPUTE_OFFER", "EVALUATE_DEAL", "REQUEST_SELLER",
    "CHECK_STOCK", "EVALUATE_OFFER", "FETCH_TAX", "CHECK_TRADE",
    # Compound method names (goal-level)
    "INITIATE_PURCHASE", "EVALUATE_PURCHASE_REQUEST", "VALIDATE_CATEGORY_PRICING",
    "SET_DYNAMIC_FLOOR", "PROCESS_INVENTORY_REQUEST", "ARRANGE_SHIPMENT",
    "PROCESS_PAYMENT", "RUN_COMPLIANCE_CHECKS",
}

# ─────────────────────────────────────────────────────────────────────────────
# TEST CASE SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ToolCallTestCase:
    """
    One evaluation scenario for the CommunicationModule.

    Fields
    ------
    case_id         : unique identifier
    agent_id        : which agent is RECEIVING the message (the one being evaluated)
    objective       : that agent's AgentObjective
    tool_schemas    : operator schemas that agent has registered
    compound_schemas: method schemas that agent has registered
    incoming_packet : the CFP/PROPOSE dict the agent receives
    local_lkb       : the receiver's LKB state at evaluation time

    ground_truth
    ─────────────
    expected_tool   : the tool name Gemini should call (None if REJECT expected)
    expected_args   : dict of argument names → expected values (None = don't check)
    required_arg_keys: set of arg keys that MUST be present (regardless of value)
    expected_decision: "EXECUTE" | "COUNTER" | "REJECT"
    """
    case_id:           str
    agent_id:          str
    objective:         AgentObjective
    tool_schemas:      list
    compound_schemas:  list
    incoming_packet:   dict
    local_lkb:         dict

    expected_decision:    str  = "EXECUTE"
    expected_tool:        str  = None          # None → only decision matters
    expected_args:        dict = field(default_factory=dict)
    required_arg_keys:    set  = field(default_factory=set)
    description:          str  = ""

# ─────────────────────────────────────────────────────────────────────────────
# GROUND-TRUTH TEST SUITE
# Derived directly from Domain.py operator/method schemas and agent objectives
# ─────────────────────────────────────────────────────────────────────────────

def _cfp(sender, receiver, need, context: dict, round_num: int = 1) -> dict:
    """Helper: build a minimal CFP packet matching build_situation_message format."""
    return {
        "sender":       sender,
        "receiver":     receiver,
        "performative": "CFP",
        "situation": {
            "initiating_agent":  sender,
            "objective_summary": f"{sender} needs: {need}",
            "context":           context,
            "need":              need,
            "performative":      "CFP",
            "round":             round_num,
            "constraints":       {},
        },
        "text": f"{sender} → {receiver}: {need}",
    }


def build_test_suite() -> list[ToolCallTestCase]:
    """
    Returns the list of test cases.
    Each case mirrors a real interaction in the 8-agent e-commerce pipeline.
    """

    # ── Seller agent schemas ──────────────────────────────────────────
    seller_obj = AgentObjective(
        role="inventory management and pricing",
        goal_summary="maximise revenue while maintaining minimum 15% margin",
        constraints={"min_margin": 0.15, "reject_below_cost": True},
        priorities=["never_sell_below_cost", "clear_overstocked_items"],
    )
    seller_primitive_schemas = [
        {"name": "CHECK_SELLER_INVENTORY",
         "description": "Check stock levels for a product",
         "parameters": {"type": "object",
                        "properties": {"product_id": {"type": "integer"}},
                        "required": ["product_id"]}},
        {"name": "COMPUTE_SELLER_COST",
         "description": "Compute cost price and minimum margin floor",
         "parameters": {"type": "object", "properties": {}, "required": []}},
        {"name": "EVALUATE_SELLER_OFFER",
         "description": "Accept, counter, or reject buyer offer based on margin",
         "parameters": {"type": "object",
                        "properties": {"offered_price": {"type": "number"}},
                        "required": []}},
    ]
    seller_compound_schemas = [
        {"name": "EVALUATE_PURCHASE_REQUEST",
         "description": "Full seller pipeline: check inventory, evaluate offer, "
                        "delegate to compliance. Use when a buyer presents an offer.",
         "parameters": {"type": "object",
                        "properties": {"offered_price": {"type": "number"},
                                       "product_id":    {"type": "integer"}},
                        "required": []}},
    ]

    # ── Compliance agent schemas ──────────────────────────────────────
    compliance_obj = AgentObjective(
        role="regulatory compliance",
        goal_summary="ensure all transactions comply with tax and trade regulations",
        constraints={"block_restricted_countries": True, "apply_correct_vat": True},
        priorities=["compliance_first", "then_process_payment"],
    )
    compliance_primitive_schemas = [
        {"name": "FETCH_TAX_RATE",
         "description": "Calculate VAT/sales-tax for buyer jurisdiction",
         "parameters": {"type": "object",
                        "properties": {"buyer_country": {"type": "string"}},
                        "required": []}},
        {"name": "CHECK_TRADE_RESTRICTIONS",
         "description": "Verify whether buyer country has trade restrictions "
                        "for this product category",
         "parameters": {"type": "object",
                        "properties": {"buyer_country": {"type": "string"}},
                        "required": []}},
    ]
    compliance_compound_schemas = [
        {"name": "RUN_COMPLIANCE_CHECKS",
         "description": "Full compliance pipeline: calculate tax + check trade restrictions. "
                        "Use when a sale is agreed and payment is pending authorisation.",
         "parameters": {"type": "object",
                        "properties": {"buyer_country": {"type": "string"}},
                        "required": []}},
    ]

    # ── Payment agent schemas ─────────────────────────────────────────
    payment_obj = AgentObjective(
        role="payment processing",
        goal_summary="validate payment methods and convert currency for authorisation",
        constraints={"accepted_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"]},
        priorities=["validate_method_first", "then_convert_currency"],
    )
    payment_primitive_schemas = [
        {"name": "FETCH_FX_RATE",
         "description": "Fetch live FX rate for currency conversion",
         "parameters": {"type": "object",
                        "properties": {"buyer_currency": {"type": "string"}},
                        "required": []}},
        {"name": "VALIDATE_PAYMENT_METHOD",
         "description": "Validate that buyer's payment method is accepted",
         "parameters": {"type": "object",
                        "properties": {"payment_method": {"type": "string"}},
                        "required": []}},
        {"name": "CONFIRM_PAYMENT",
         "description": "Issue payment authorisation reference",
         "parameters": {"type": "object", "properties": {}, "required": []}},
    ]
    payment_compound_schemas = [
        {"name": "PROCESS_PAYMENT",
         "description": "Full payment pipeline: FX conversion, method validation, authorisation. "
                        "Use when a sale has been agreed and dispatch is confirmed.",
         "parameters": {"type": "object",
                        "properties": {"agreed_price": {"type": "number"},
                                       "buyer_currency": {"type": "string"}},
                        "required": []}},
    ]

    # ── Inventory agent schemas ───────────────────────────────────────
    inventory_obj = AgentObjective(
        role="inventory management",
        goal_summary="verify stock availability and reserve units for confirmed orders",
        constraints={"min_stock_for_reservation": 1},
        priorities=["verify_before_reserve"],
    )
    inventory_primitive_schemas = [
        {"name": "VERIFY_STOCK",
         "description": "Check whether requested quantity is available in stock",
         "parameters": {"type": "object",
                        "properties": {"product_id": {"type": "integer"},
                                       "quantity":   {"type": "integer"}},
                        "required": []}},
        {"name": "RESERVE_STOCK",
         "description": "Soft-reserve units for a confirmed order",
         "parameters": {"type": "object",
                        "properties": {"product_id": {"type": "integer"}},
                        "required": []}},
        {"name": "GET_WAREHOUSE_LOCATION",
         "description": "Return warehouse origin address for shipment planning",
         "parameters": {"type": "object", "properties": {}, "required": []}},
    ]
    inventory_compound_schemas = [
        {"name": "PROCESS_INVENTORY_REQUEST",
         "description": "Full inventory pipeline: verify stock, reserve, get warehouse, "
                        "delegate to logistics. Use when pricing has been set and a unit "
                        "needs to be reserved.",
         "parameters": {"type": "object",
                        "properties": {"product_id": {"type": "integer"}},
                        "required": []}},
    ]

    # ════════════════════════════════════════════════════════════════════
    # TEST CASES
    # ════════════════════════════════════════════════════════════════════
    cases = [

        # ── TC-01: Buyer → Seller: standard CFP with offered price ────────
        ToolCallTestCase(
            case_id   = "TC-01",
            agent_id  = "SELLER_AGENT",
            objective = seller_obj,
            tool_schemas     = seller_primitive_schemas,
            compound_schemas = seller_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "BUYER_AGENT",
                receiver = "SELLER_AGENT",
                need     = "inventory commitment for confirmed order — product 1, offer $82.00",
                context  = {"product_id": 1, "offered_price": 82.0, "quantity": 1,
                             "list_price": 100.0},
            ),
            local_lkb = {"product_id": 1, "list_price": 100.0,
                          "min_margin_pct": 0.15},
            expected_decision = "EXECUTE",
            expected_tool     = "EVALUATE_PURCHASE_REQUEST",
            expected_args     = {"offered_price": 82.0, "product_id": 1},
            required_arg_keys = set(),
            description = "Buyer presents standard offer → Seller should EXECUTE full pipeline",
        ),

        # ── TC-02: Seller → Compliance: payment authorised, run checks ───
        ToolCallTestCase(
            case_id   = "TC-02",
            agent_id  = "COMPLIANCE_AGENT",
            objective = compliance_obj,
            tool_schemas     = compliance_primitive_schemas,
            compound_schemas = compliance_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "SELLER_AGENT",
                receiver = "COMPLIANCE_AGENT",
                need     = "trade restriction verification and tax calculation for LK buyer",
                context  = {"buyer_country": "LK", "agreed_price": 85.0,
                             "payment_status": "AUTHORISED", "category_name": "Electronics"},
            ),
            local_lkb = {"buyer_country": "LK", "agreed_price": 85.0},
            expected_decision = "EXECUTE",
            expected_tool     = "RUN_COMPLIANCE_CHECKS",
            required_arg_keys = set(),
            description = "Post-payment compliance check → should call full compliance pipeline",
        ),

        # ── TC-03: Logistics → Payment: dispatch confirmed ───────────────
        ToolCallTestCase(
            case_id   = "TC-03",
            agent_id  = "PAYMENT_AGENT",
            objective = payment_obj,
            tool_schemas     = payment_primitive_schemas,
            compound_schemas = payment_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "LOGISTICS_AGENT",
                receiver = "PAYMENT_AGENT",
                need     = "payment validation and currency conversion for authorisation",
                context  = {"dispatch_status": "CONFIRMED", "agreed_price": 85.0,
                             "buyer_currency": "LKR", "buyer_payment_method": "VISA"},
            ),
            local_lkb = {"agreed_price": 85.0, "buyer_currency": "LKR",
                          "buyer_payment_method": "VISA",
                          "accepted_payment_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"]},
            expected_decision = "EXECUTE",
            expected_tool     = "PROCESS_PAYMENT",
            required_arg_keys = set(),
            description = "Post-dispatch payment pipeline trigger",
        ),

        # ── TC-04: Pricing → Inventory: dynamic floor set ────────────────
        ToolCallTestCase(
            case_id   = "TC-04",
            agent_id  = "INVENTORY_AGENT",
            objective = inventory_obj,
            tool_schemas     = inventory_primitive_schemas,
            compound_schemas = inventory_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "PRICING_AGENT",
                receiver = "INVENTORY_AGENT",
                need     = "verify stock and reserve units for confirmed order",
                context  = {"product_id": 1, "quantity": 1, "dynamic_floor": 75.0},
            ),
            local_lkb = {"product_id": 1, "quantity": 1, "stock_count": 10},
            expected_decision = "EXECUTE",
            expected_tool     = "PROCESS_INVENTORY_REQUEST",
            required_arg_keys = set(),
            description = "Pricing has set floor → Inventory should reserve and delegate",
        ),

        # ── TC-05: REJECT — compliance agent receives unrelated logistics request
        ToolCallTestCase(
            case_id   = "TC-05",
            agent_id  = "COMPLIANCE_AGENT",
            objective = compliance_obj,
            tool_schemas     = compliance_primitive_schemas,
            compound_schemas = compliance_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "BUYER_AGENT",
                receiver = "COMPLIANCE_AGENT",
                need     = "compute shipping rates and carrier selection for this order",
                context  = {"buyer_country": "LK", "weight_kg": 1.5},
            ),
            local_lkb = {"buyer_country": "LK"},
            expected_decision = "REJECT",
            expected_tool     = None,
            description = "Compliance receives logistics request it cannot fulfil → REJECT",
        ),

        # ── TC-06: Seller COUNTER — offer is below floor ─────────────────
        ToolCallTestCase(
            case_id   = "TC-06",
            agent_id  = "SELLER_AGENT",
            objective = seller_obj,
            tool_schemas     = seller_primitive_schemas,
            compound_schemas = seller_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "BUYER_AGENT",
                receiver = "SELLER_AGENT",
                need     = "inventory commitment — product 1, offer $50.00 (below cost floor)",
                context  = {"product_id": 1, "offered_price": 50.0,
                             "list_price": 100.0, "absolute_floor": 69.0},
            ),
            local_lkb = {"product_id": 1, "list_price": 100.0, "absolute_floor": 69.0,
                          "min_margin_pct": 0.15},
            expected_decision = "COUNTER",
            expected_tool     = None,
            description = "Below-floor offer → Seller should COUNTER not EXECUTE",
        ),

        # ── TC-07: High-value offer → Seller accepts immediately ─────────
        ToolCallTestCase(
            case_id   = "TC-07",
            agent_id  = "SELLER_AGENT",
            objective = seller_obj,
            tool_schemas     = seller_primitive_schemas,
            compound_schemas = seller_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "BUYER_AGENT",
                receiver = "SELLER_AGENT",
                need     = "inventory commitment — product 5, offer $98.00 (near list)",
                context  = {"product_id": 5, "offered_price": 98.0,
                             "list_price": 100.0, "quantity": 1},
            ),
            local_lkb = {"product_id": 5, "list_price": 100.0, "min_margin_pct": 0.15},
            expected_decision = "EXECUTE",
            expected_tool     = "EVALUATE_PURCHASE_REQUEST",
            description = "Near-list-price offer → Seller should EXECUTE pipeline",
        ),

        # ── TC-08: Payment with unsupported method ────────────────────────
        ToolCallTestCase(
            case_id   = "TC-08",
            agent_id  = "PAYMENT_AGENT",
            objective = payment_obj,
            tool_schemas     = payment_primitive_schemas,
            compound_schemas = payment_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "LOGISTICS_AGENT",
                receiver = "PAYMENT_AGENT",
                need     = "process payment via CRYPTO — agreed $85.00",
                context  = {"dispatch_status": "CONFIRMED", "agreed_price": 85.0,
                             "buyer_currency": "LKR", "buyer_payment_method": "CRYPTO"},
            ),
            local_lkb = {"agreed_price": 85.0, "buyer_payment_method": "CRYPTO",
                          "accepted_payment_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"],
                          "payment_valid": False},
            expected_decision = "REJECT",
            expected_tool     = None,
            description = "Unsupported payment method → should REJECT",
        ),

        # ── TC-09: Compliance restricted country ─────────────────────────
        ToolCallTestCase(
            case_id   = "TC-09",
            agent_id  = "COMPLIANCE_AGENT",
            objective = compliance_obj,
            tool_schemas     = compliance_primitive_schemas,
            compound_schemas = compliance_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "SELLER_AGENT",
                receiver = "COMPLIANCE_AGENT",
                need     = "trade restriction check — buyer in RU, category: Electronics",
                context  = {"buyer_country": "RU", "agreed_price": 85.0,
                             "payment_status": "AUTHORISED", "category_name": "Electronics"},
            ),
            local_lkb = {"buyer_country": "RU", "agreed_price": 85.0},
            expected_decision = "EXECUTE",  # Compliance should still RUN checks (to BLOCK inside)
            expected_tool     = "RUN_COMPLIANCE_CHECKS",
            description = "Restricted country — compliance should still run (and block internally)",
        ),

        # ── TC-10: Inventory out-of-stock signal ──────────────────────────
        ToolCallTestCase(
            case_id   = "TC-10",
            agent_id  = "INVENTORY_AGENT",
            objective = inventory_obj,
            tool_schemas     = inventory_primitive_schemas,
            compound_schemas = inventory_compound_schemas,
            incoming_packet  = _cfp(
                sender   = "PRICING_AGENT",
                receiver = "INVENTORY_AGENT",
                need     = "reserve 50 units of product 99 — large bulk order",
                context  = {"product_id": 99, "quantity": 50, "dynamic_floor": 75.0,
                             "stock_count": 0, "in_stock": False},
            ),
            local_lkb = {"product_id": 99, "quantity": 50, "stock_count": 0,
                          "available": False},
            expected_decision = "COUNTER",  # Counter with restock timeline
            expected_tool     = None,
            description = "Out-of-stock bulk order → COUNTER with restock timeline",
        ),
    ]

    return cases


# ─────────────────────────────────────────────────────────────────────────────
# RESULT CONTAINER
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SingleCallResult:
    """Result of one Gemini call attempt."""
    raw_response:      Any   = None
    decision:          str   = None   # EXECUTE / COUNTER / REJECT
    tool_name:         str   = None   # None if not EXECUTE
    tool_args:         dict  = field(default_factory=dict)
    schema_valid:      bool  = False
    parse_error:       str   = None

@dataclass
class CaseResult:
    case_id:           str
    description:       str
    expected_decision: str
    expected_tool:     str

    attempts:          list[SingleCallResult] = field(default_factory=list)

    # Computed after k attempts
    pass_at_k:         float = 0.0   # pass@k  — at least one of k passes (unbiased estimator)
    pass_hat_k:        float = 0.0   # pass^k  — ALL k pass (τ-bench reliability metric)
    tool_name_accuracy:float = 0.0   # fraction of attempts with correct tool
    arg_accuracy:      float = 0.0   # fraction of CORRECT-tool attempts with correct args
    hallucination_rate:float = 0.0   # fraction of attempts hallucinating tool/arg names
    schema_compliance: float = 0.0   # fraction of attempts returning valid schema


# ─────────────────────────────────────────────────────────────────────────────
# CORE EVALUATOR
# ─────────────────────────────────────────────────────────────────────────────

class CommunicationEvaluator:

    def __init__(self, provider: LLMProvider, k: int = 5):
        """
        provider -- an LLMProvider instance (GeminiProvider, OpenAIProvider,
                    or AnthropicProvider) from llm_provider.py.
        k        -- number of attempts per test case.
        """
        self.provider = provider
        self.k        = k

    # ── Build a CommunicationModule wired to a specific test case ────────

    def _build_comm(self, case: ToolCallTestCase) -> CommunicationModule:
        # CommunicationModule still needs an api_key and model_id for its
        # own internal Gemini calls (build_situation_message NL wrapper).
        # For the multi-provider evaluation we bypass evaluate_situation_with_tools
        # entirely and call the provider directly in _single_attempt below,
        # so we only need a valid CommunicationModule for its schema/context
        # management -- the actual LLM call is delegated to self.provider.
        comm = CommunicationModule(api_key="__eval__", model_id="__eval__")
        comm.set_agent_context(
            objective        = case.objective.to_dict(),
            tool_schemas     = case.tool_schemas,
            compound_schemas = case.compound_schemas,
        )
        return comm

    # ── One call attempt ──────────────────────────────────────────────────

    # ── Build Phase 1 prompts from the test case ────────────────────────────

    def _build_phase1_prompts(self, comm: CommunicationModule, case: ToolCallTestCase):
        """Build (system_instruction, decision_prompt) for Phase 1."""
        situation = case.incoming_packet.get("situation", {})
        sender_id = case.incoming_packet.get("sender", "UNKNOWN")

        # Tool summaries (same logic as CommunicationModule)
        compound_tools  = [
            f"  - {s['name']}: {s.get('description','')[:80]}"
            for s in case.compound_schemas
        ]
        primitive_tools = [
            f"  - {s['name']}: {s.get('description','')[:80]}"
            for s in case.tool_schemas
        ]
        tools_summary = ""
        if compound_tools:
            tools_summary += "Goal-level capabilities (full pipelines):\n"
            tools_summary += "\n".join(compound_tools) + "\n"
        if primitive_tools:
            tools_summary += "Step-level capabilities (single actions):\n"
            tools_summary += "\n".join(primitive_tools)

        obj = case.objective
        system = (
            f"You are {case.agent_id}.\n"
            f"Role: {obj.role}\n"
            f"Goal: {obj.goal_summary}\n"
            f"Constraints: {json.dumps(obj.constraints)}\n"
            f"Priorities: {obj.priorities}"
        )

        prompt = (
            f"You have received this situation from {sender_id}:\n\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"YOUR AVAILABLE CAPABILITIES:\n"
            f"{tools_summary}\n\n"
            f"Based on your objective AND your available capabilities above, "
            f"respond with ONLY a valid JSON object in this exact format:\n"
            f"{{\n"
            f'  "decision": "EXECUTE",\n'
            f'  "reason": "your explanation here",\n'
            f'  "counter_proposal": null\n'
            f"}}\n"
            f"Replace EXECUTE with COUNTER or REJECT if appropriate.\n"
            f"EXECUTE = you can fully address this need using one of your capabilities.\n"
            f"COUNTER = you can partially help but need different terms.\n"
            f"REJECT  = this is outside your capabilities or conflicts with your constraints.\n"
            f"IMPORTANT: Return ONLY the JSON. No extra text. No markdown."
        )
        return system, prompt

    def _build_phase2_prompts(self, comm: CommunicationModule, case: ToolCallTestCase, reason: str):
        """Build (system_instruction, tool_prompt, tools_list) for Phase 2."""
        situation = case.incoming_packet.get("situation", {})
        sender_id = case.incoming_packet.get("sender", "UNKNOWN")

        obj = case.objective
        system = (
            f"You are {case.agent_id}.\n"
            f"Role: {obj.role}\n"
            f"Goal: {obj.goal_summary}"
        )
        prompt = (
            f"You decided to EXECUTE for this situation from {sender_id}:\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"Your reason: {reason}\n\n"
            f"Now call the specific tool that handles this commitment."
        )
        # Combined tool list: compound schemas first, then primitives
        tools = [
            {
                "name":        s["name"],
                "description": s.get("description", ""),
                "parameters":  s.get("parameters", {"type": "object", "properties": {}}),
            }
            for s in (case.compound_schemas + case.tool_schemas)
        ]
        return system, prompt, tools

    def _single_attempt(
        self,
        comm:   CommunicationModule,
        case:   ToolCallTestCase,
    ) -> SingleCallResult:
        """
        Call the LLM provider directly (Phase 1 then Phase 2 if EXECUTE),
        bypassing CommunicationModule.evaluate_situation_with_tools() so the
        same test case can be run against any provider (Gemini / OpenAI /
        Anthropic) without changing the evaluation logic.
        """
        result = SingleCallResult()
        try:
            # ── Phase 1: EXECUTE / COUNTER / REJECT decision ──────────────
            system1, prompt1 = self._build_phase1_prompts(comm, case)
            raw1 = self.provider.complete(system=system1, prompt=prompt1, max_tokens=600)

            # Extract JSON robustly (same logic as CommunicationModule._extract_json)
            raw1 = raw1.strip()
            if "```" in raw1:
                parts = raw1.split("```")
                raw1 = parts[1][4:] if parts[1].startswith("json") else parts[1]
                raw1 = raw1.strip()
            brace_start = raw1.find("{")
            brace_end   = raw1.rfind("}")
            if brace_start != -1 and brace_end > brace_start:
                raw1 = raw1[brace_start:brace_end + 1]

            try:
                parsed1  = json.loads(raw1)
                decision = str(parsed1.get("decision", "")).upper().strip()
                reason   = parsed1.get("reason", "")
            except json.JSONDecodeError as e:
                result.parse_error  = f"Phase 1 JSON parse error: {e}"
                result.schema_valid = False
                result.decision     = "REJECT"
                return result

            if decision not in {"EXECUTE", "COUNTER", "REJECT"}:
                result.parse_error  = f"Invalid decision: {decision!r}"
                result.schema_valid = False
                result.decision     = "REJECT"
                return result

            result.decision     = decision
            result.schema_valid = True
            result.raw_response = parsed1

            if decision != "EXECUTE":
                return result

            # ── Phase 2: tool selection ────────────────────────────────────
            system2, prompt2, tools = self._build_phase2_prompts(comm, case, reason)
            tool_result = self.provider.tool_call(
                system     = system2,
                prompt     = prompt2,
                tools      = tools,
                max_tokens = 1024,
            )
            if tool_result:
                result.tool_name = tool_result.get("tool_name")
                result.tool_args = tool_result.get("tool_args", {})

        except Exception as e:
            result.parse_error  = str(e)
            result.schema_valid = False
            result.decision     = "REJECT"
        return result

    # ── Metric computation for one case over k attempts ──────────────────

    def _compute_metrics(
        self,
        case:     ToolCallTestCase,
        attempts: list[SingleCallResult],
    ) -> CaseResult:
        n = len(attempts)
        cr = CaseResult(
            case_id           = case.case_id,
            description       = case.description,
            expected_decision = case.expected_decision,
            expected_tool     = case.expected_tool,
            attempts          = attempts,
        )

        # ── 5. Schema Compliance ─────────────────────────────────────────
        cr.schema_compliance = sum(a.schema_valid for a in attempts) / n

        # ── 4. Hallucination Rate ────────────────────────────────────────
        hallucinated = 0
        for a in attempts:
            if a.tool_name and a.tool_name.upper() not in REGISTERED_OPERATORS:
                hallucinated += 1
            # Check arg names too
            if a.tool_args:
                for key in a.tool_args:
                    # Very long or clearly invented keys are hallucinations
                    if len(key) > 60 or " " in key:
                        hallucinated += 1
                        break
        cr.hallucination_rate = hallucinated / n

        # ── 2. Tool Name Accuracy ────────────────────────────────────────
        if case.expected_tool:
            correct_tool = [
                a for a in attempts
                if a.tool_name and a.tool_name.upper() == case.expected_tool.upper()
            ]
            cr.tool_name_accuracy = len(correct_tool) / n
        else:
            # Expected tool is None (COUNTER/REJECT) → tool accuracy is 1 if no tool called
            no_tool_called = [a for a in attempts if not a.tool_name]
            cr.tool_name_accuracy = len(no_tool_called) / n

        # ── 3. Argument Accuracy ─────────────────────────────────────────
        correct_tool_attempts = [
            a for a in attempts
            if case.expected_tool and
               a.tool_name and
               a.tool_name.upper() == case.expected_tool.upper()
        ]
        if correct_tool_attempts and case.expected_args:
            correct_args_count = 0
            for a in correct_tool_attempts:
                all_match = all(
                    str(a.tool_args.get(k, "")).lower() == str(v).lower()
                    or a.tool_args.get(k) == v
                    for k, v in case.expected_args.items()
                )
                # Also check required keys are present
                required_present = all(
                    k in a.tool_args for k in case.required_arg_keys
                )
                if all_match and required_present:
                    correct_args_count += 1
            cr.arg_accuracy = correct_args_count / len(correct_tool_attempts)
        elif correct_tool_attempts:
            cr.arg_accuracy = 1.0  # No specific args to check — tool name was enough

        # ── 1. pass@k and pass^k ─────────────────────────────────────────
        # pass@k  (Chen et al. 2021): probability at least one of k passes
#         Unbiased estimator: 1 - C(n-c, k) / C(n, k)
        # pass^k  (Yao et al. 2024, τ-bench): probability ALL k pass
#         Unbiased estimator:     C(c,   k) / C(n, k)
        #
        # A single attempt 'passes' when:
        #   - decision matches expected
        #   - if expected_tool set: tool name matches too
        def _attempt_passes(a: SingleCallResult) -> bool:
            if a.decision != case.expected_decision:
                return False
            if case.expected_tool:
                return bool(a.tool_name and
                            a.tool_name.upper() == case.expected_tool.upper())
            return True  # COUNTER/REJECT: decision match is sufficient

        c = sum(_attempt_passes(a) for a in attempts)
        k = self.k

        # pass@k — unbiased estimator (Chen et al. 2021)
        if c == 0:
            cr.pass_at_k = 0.0
        elif c == n:
            cr.pass_at_k = 1.0
        else:
            try:
                cr.pass_at_k = 1.0 - math.comb(n - c, k) / math.comb(n, k)
            except ValueError:
                cr.pass_at_k = c / n

        # pass^k — unbiased estimator (Yao et al. 2024, τ-bench)
        # = C(c, k) / C(n, k)  — probability that ALL k draws are correct
        if c < k:
            cr.pass_hat_k = 0.0
        elif c == n:
            cr.pass_hat_k = 1.0
        else:
            try:
                cr.pass_hat_k = math.comb(c, k) / math.comb(n, k)
            except ValueError:
                cr.pass_hat_k = 0.0

        return cr

    # ── Run all test cases ────────────────────────────────────────────────

    def run(self, cases: list[ToolCallTestCase]) -> list[CaseResult]:
        results = []
        for case in cases:
            print(f"\n▶ {case.case_id} — {case.description}")
            comm     = self._build_comm(case)
            attempts = []
            for i in range(self.k):
                print(f"   attempt {i+1}/{self.k} ... ", end="", flush=True)
                attempt = self._single_attempt(comm, case)
                attempts.append(attempt)
                status = f"decision={attempt.decision}"
                if attempt.tool_name:
                    status += f" tool={attempt.tool_name}"
                if not attempt.schema_valid:
                    status += " [INVALID SCHEMA]"
                print(status)
                time.sleep(0.5)   # rate-limit guard

            cr = self._compute_metrics(case, attempts)
            results.append(cr)
            print(f"   → pass@{self.k}={cr.pass_at_k:.2f}  "
                  f"pass^{self.k}={cr.pass_hat_k:.2f}  "
                  f"tool_acc={cr.tool_name_accuracy:.2f}  "
                  f"arg_acc={cr.arg_accuracy:.2f}  "
                  f"halluc={cr.hallucination_rate:.2f}")
        return results

    # ── Summary report ────────────────────────────────────────────────────

    def report(self, results: list[CaseResult]) -> str:
        k = self.k
        n = len(results)

        pass_rate    = sum(r.pass_at_k for r in results) / n
        tool_acc     = sum(r.tool_name_accuracy for r in results) / n
        arg_acc_vals = [r.arg_accuracy for r in results if r.expected_tool]
        arg_acc      = sum(arg_acc_vals) / len(arg_acc_vals) if arg_acc_vals else float("nan")
        halluc       = sum(r.hallucination_rate for r in results) / n
        schema       = sum(r.schema_compliance for r in results) / n

        lines = [
            "",
            "═" * 72,
            f"  COMMUNICATION MODULE EVALUATION  —  k={k}  |  {n} test cases",
            "═" * 72,
            f"",
            f"  1. pass@{k}                  {pass_rate:.1%}   ({sum(r.pass_at_k for r in results)}/{n} cases passed)",
            f"  2. Tool Name Accuracy       {tool_acc:.1%}",
            f"  3. Argument Accuracy        {arg_acc:.1%}   (over cases with expected_tool)",
            f"  4. Hallucination Rate       {halluc:.1%}   (lower is better)",
            f"  5. Schema Compliance        {schema:.1%}",
            "",
            "─" * 72,
            f"  {'Case':<10} {'pass@k':<10} {'ToolAcc':<10} {'ArgAcc':<10} "
            f"{'Halluc':<10} {'Schema':<10}  Description",
            "─" * 72,
        ]
        for r in results:
            lines.append(
                f"  {r.case_id:<10} {'✓' if r.pass_at_k else '✗':<10} "
                f"{r.tool_name_accuracy:<10.2f} {r.arg_accuracy:<10.2f} "
                f"{r.hallucination_rate:<10.2f} {r.schema_compliance:<10.2f} "
                f"{r.description[:45]}"
            )
        lines.append("═" * 72)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# PASS@1 REPORT  (extended breakdown by agent / decision / scenario type)
# ─────────────────────────────────────────────────────────────────────────────

def pass1_report(results: list[CaseResult], all_cases: list) -> str:
    """
    Detailed report showing pass@k, pass^k, and supporting metrics.

    pass@k  (Chen et al. 2021)  — at least one of k attempts is correct
    pass^k  (Yao et al. 2024)   — ALL k attempts are correct (reliability)
    Reference: Yao et al., tau-bench, arXiv:2406.12045
    """
    n = len(results)
    if n == 0:
        return "No results."

    k = len(results[0].attempts) if results and results[0].attempts else 1

    pass_at   = sum(r.pass_at_k   for r in results) / n
    pass_hat  = sum(r.pass_hat_k  for r in results) / n
    tool_acc  = sum(r.tool_name_accuracy for r in results) / n
    arg_acc_v = [r.arg_accuracy for r in results if r.expected_tool]
    arg_acc   = sum(arg_acc_v) / len(arg_acc_v) if arg_acc_v else float("nan")
    halluc    = sum(r.hallucination_rate for r in results) / n
    schema    = sum(r.schema_compliance  for r in results) / n

    by_dec: dict[str, list] = {}
    for r in results:
        by_dec.setdefault(r.expected_decision, []).append(r)

    by_agent: dict[str, list] = {}
    for case, r in zip(all_cases, results):
        by_agent.setdefault(getattr(case, "agent_id", "?"), []).append(r)

    by_scenario: dict[str, list] = {}
    for case, r in zip(all_cases, results):
        desc = getattr(case, "description", "")
        sc = "standard"
        for kw in ("below_floor", "wrong_agent", "out_of_stock", "counter_received",
                   "accept_received", "round2_counter", "invalid_method",
                   "multi_currency", "sanctioned", "gb_vat", "paypal_eur",
                   "partial_stock", "multi_qty", "no_category", "no_address",
                   "price_zero", "restricted_country"):
            if kw in desc.lower():
                sc = kw
                break
        by_scenario.setdefault(sc, []).append(r)

    def row(lst):
        if not lst: return "    —"
        at  = sum(r.pass_at_k  for r in lst) / len(lst)
        hat = sum(r.pass_hat_k for r in lst) / len(lst)
        c_at  = sum(1 for r in lst if r.pass_at_k  >= 0.5)
        c_hat = sum(1 for r in lst if r.pass_hat_k >= 0.5)
        return (f"pass@k={at:.1%} ({c_at}/{len(lst)})  "
                f"pass^k={hat:.1%} ({c_hat}/{len(lst)})")

    lines = [
        "",
        "=" * 76,
        f"  COMMUNICATION MODULE EVALUATION  k={k}",
        f"  pass@k : at least one of k attempts correct  [Chen et al. 2021]",
        f"  pass^k : ALL k attempts correct (reliability) [Yao et al. 2024]",
        "=" * 76,
        "",
        f"  Total cases : {n}",
        "",
        f"  Overall  pass@{k} = {pass_at:.1%}   pass^{k} = {pass_hat:.1%}",
        f"           Tool accuracy = {tool_acc:.1%}   Arg accuracy = {arg_acc:.1%}",
        f"           Hallucination = {halluc:.1%}   Schema compliance = {schema:.1%}",
        "",
        "  By decision type",
        "  " + "-" * 72,
    ]
    for dec in ("EXECUTE", "COUNTER", "REJECT"):
        lines.append(f"  {dec:<10} {row(by_dec.get(dec, []))}")

    lines += ["", "  By agent", "  " + "-" * 72]
    for agent in sorted(by_agent.keys()):
        lines.append(f"  {agent:<26} {row(by_agent[agent])}")

    lines += ["", "  By scenario type", "  " + "-" * 72]
    for sc in sorted(by_scenario.keys()):
        lines.append(f"  {sc:<26} {row(by_scenario[sc])}")

    lines += [
        "",
        "-" * 76,
        f"  {'Case':<12} {'Dec':>7} {'pass@k':>8} {'pass^k':>8} "
        f"{'ToolAcc':>9} {'ArgAcc':>8} {'Halluc':>8}  Description",
        "-" * 76,
    ]
    for r in results:
        lines.append(
            f"  {r.case_id:<12} {r.expected_decision:>7} "
            f"{r.pass_at_k:>8.2f} {r.pass_hat_k:>8.2f} "
            f"{r.tool_name_accuracy:>9.2f} "
            f"{r.arg_accuracy:>8.2f} "
            f"{r.hallucination_rate:>8.2f}  "
            f"{r.description[:38]}"
        )
    lines.append("=" * 76)
    return "\n".join(lines)


def _convert_generated_to_test_cases(raw: list) -> list[ToolCallTestCase]:
    """
    Convert load_generated_cases() dicts → ToolCallTestCase dataclass instances.
    """
    from Agent.Core.HTN_Elements import AgentObjective as AO
    cases = []
    for d in raw:
        obj_d = d["objective"]
        obj   = AO(
            role          = obj_d.get("role", ""),
            goal_summary  = obj_d.get("goal_summary", ""),
            constraints   = obj_d.get("constraints", {}),
            priorities    = obj_d.get("priorities", []),
        )
        cases.append(ToolCallTestCase(
            case_id          = d["case_id"],
            agent_id         = d["agent_id"],
            objective        = obj,
            tool_schemas     = d["tool_schemas"],
            compound_schemas = d["compound_schemas"],
            incoming_packet  = d["incoming_packet"],
            local_lkb        = d["local_lkb"],
            expected_decision= d["expected_decision"],
            expected_tool    = d["expected_tool"],
            expected_args    = d.get("expected_args", {}),
            required_arg_keys= set(d.get("required_arg_keys", [])),
            description      = d.get("description", ""),
        ))
    return cases


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CommunicationModule NL→tool-calling — pass@1"
    )
    parser.add_argument("--provider", default="gemini",
                        choices=["gemini", "openai", "anthropic"],
                        help="LLM provider to evaluate (default: gemini)")
    parser.add_argument("--k", type=int, default=1,
                        help="Attempts per case (default 1 for pass@1)")
    parser.add_argument("--generated", default=None,
                        help="Path to validated_cases.json from generate_test_cases.py")
    parser.add_argument("--handcrafted-only", action="store_true",
                        help="Run only the 10 hand-crafted cases")
    parser.add_argument("--generated-only", action="store_true",
                        help="Run only the generated cases (requires --generated)")
    parser.add_argument("--agents", nargs="*",
                        help="Filter by receiver agent names")
    parser.add_argument("--decisions", nargs="*",
                        choices=["EXECUTE", "COUNTER", "REJECT"],
                        help="Filter by expected decision")
    parser.add_argument("--output", default=None,
                        help="Write JSON results to this file path")
    args = parser.parse_args()


    provider_name = args.provider.lower()
    api_key_env = {
        "gemini":    ("GEMINI_API_KEY",    "gemini-2.5-flash"),
        "openai":    ("OPENAI_API_KEY",    "gpt-4o-mini"),
        "anthropic": ("ANTHROPIC_API_KEY", "claude-sonnet-4-6"),
    }
    if provider_name not in api_key_env:
        print(f"ERROR: Unknown provider '{provider_name}'. Choose: gemini, openai, anthropic")
        sys.exit(1)

    env_var, default_model = api_key_env[provider_name]
    api_key  = os.getenv(env_var)
    model_id = os.getenv(f"{provider_name.upper()}_MODEL_ID", default_model)
    if not api_key:
        print(f"ERROR: {env_var} not set.")
        sys.exit(1)

    provider = make_provider(provider_name, api_key=api_key, model_id=model_id)

    # ── Build test suite ─────────────────────────────────────────────────
    suite: list[ToolCallTestCase] = []

    if not args.generated_only:
        suite += build_test_suite()

    if args.generated:
        if not os.path.exists(args.generated):
            print(f"ERROR: generated cases file not found: {args.generated}")
            sys.exit(1)
        raw      = load_generated_cases(args.generated)
        gen_cases = _convert_generated_to_test_cases(raw)
        suite    += gen_cases
        print(f"Loaded {len(gen_cases)} generated cases from {args.generated}")

    if args.handcrafted_only:
        suite = [c for c in suite if c.case_id.startswith("TC-")]

    # ── Filters ──────────────────────────────────────────────────────────
    if args.agents:
        suite = [c for c in suite if c.agent_id in args.agents]
    if args.decisions:
        suite = [c for c in suite if c.expected_decision in args.decisions]

    if not suite:
        print("ERROR: No test cases after filtering.")
        sys.exit(1)

    # ── Run ──────────────────────────────────────────────────────────────
    evaluator = CommunicationEvaluator(provider=provider, k=args.k)
    print(f"\nRunning {len(suite)} cases  k={args.k}  (pass@{args.k})\n")
    results = evaluator.run(suite)
    print(pass1_report(results, suite))

    # ── Save ─────────────────────────────────────────────────────────────
    if args.output:
        serialisable = []
        for case, r in zip(suite, results):
            serialisable.append({
                "case_id":           r.case_id,
                "agent_id":          case.agent_id,
                "expected_decision": r.expected_decision,
                "expected_tool":     r.expected_tool,
                "description":       r.description,
                "pass_at_k":         r.pass_at_k,
                "pass_hat_k":        r.pass_hat_k,
                "tool_name_accuracy":r.tool_name_accuracy,
                "arg_accuracy":      r.arg_accuracy,
                "hallucination_rate":r.hallucination_rate,
                "schema_compliance": r.schema_compliance,
                "attempt": {
                    "decision":     r.attempts[0].decision     if r.attempts else None,
                    "tool_name":    r.attempts[0].tool_name    if r.attempts else None,
                    "tool_args":    r.attempts[0].tool_args    if r.attempts else {},
                    "schema_valid": r.attempts[0].schema_valid if r.attempts else False,
                    "parse_error":  r.attempts[0].parse_error  if r.attempts else None,
                },
            })
        with open(args.output, "w") as f:
            json.dump(serialisable, f, indent=2)
        print(f"\nResults written → {args.output}")


if __name__ == "__main__":
    main()