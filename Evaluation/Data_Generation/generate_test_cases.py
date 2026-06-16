"""
generate_test_cases.py
══════════════════════════════════════════════════════════════════════════════
Synthetic test case generator for the CommunicationModule evaluation.

Uses the 10 hand-crafted cases (TC-01 … TC-10) as few-shot examples inside
the Gemini prompt, then generates cases covering the 4 missing agents and
all scenario types in a balanced distribution.

Coverage gaps filled vs the original 10 cases
───────────────────────────────────────────────
  Missing agents   : BUYER_AGENT, CATEGORY_AGENT, PRICING_AGENT, LOGISTICS_AGENT
  Decision balance : 6 EXECUTE / 2 COUNTER / 2 REJECT → target 50/25/25 split
  Scenario gaps    : multi-round negotiation, FX/currency, category margin,
                     competitor pricing, wrong-agent (all 8 agents), round-2 COUNTER

Output
──────
  generated_cases.json   — raw Gemini output, one JSON object per line
  validated_cases.json   — cases that pass structural validation
  rejected_cases.json    — cases that failed validation with reason

Usage
─────
  export GEMINI_API_KEY=...
  export GEMINI_MODEL_ID=gemini-2.5-flash
  python generate_test_cases.py --count 140 --output-dir ./eval_data
  python generate_test_cases.py --count 20  --agents BUYER_AGENT CATEGORY_AGENT
"""

import json
import os
import sys
import time
import argparse
import random
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types


# ─────────────────────────────────────────────────────────────────────────────
# REGISTERED TOOL NAMES  (ground truth — any generated name not in this set
# is immediately rejected as a hallucination)
# ─────────────────────────────────────────────────────────────────────────────

REGISTERED_OPERATORS = {
    "FETCH_PRODUCT_DETAILS", "COMPUTE_INITIAL_OFFER", "EVALUATE_FINAL_DEAL",
    "REQUEST_SELLER", "CHECK_SELLER_INVENTORY", "COMPUTE_SELLER_COST",
    "EVALUATE_SELLER_OFFER", "REQUEST_CATEGORY", "APPLY_CATEGORY_MARGIN",
    "VALIDATE_CATEGORY_OFFER", "REQUEST_PRICING", "FETCH_COMPETITOR_PRICES",
    "COMPUTE_DYNAMIC_FLOOR", "REQUEST_INVENTORY", "VERIFY_STOCK",
    "RESERVE_STOCK", "GET_WAREHOUSE_LOCATION", "REQUEST_LOGISTICS",
    "FETCH_SHIPPING_RATES", "COMPUTE_LANDED_COST", "GENERATE_DISPATCH",
    "REQUEST_PAYMENT", "FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD",
    "CONFIRM_PAYMENT", "REQUEST_COMPLIANCE", "FETCH_TAX_RATE",
    "CHECK_TRADE_RESTRICTIONS",
    # Compound method names
    "INITIATE_PURCHASE", "EVALUATE_PURCHASE_REQUEST",
    "VALIDATE_CATEGORY_PRICING", "SET_DYNAMIC_FLOOR",
    "PROCESS_INVENTORY_REQUEST", "ARRANGE_SHIPMENT",
    "PROCESS_PAYMENT", "RUN_COMPLIANCE_CHECKS",
}

VALID_AGENTS = {
    "BUYER_AGENT", "SELLER_AGENT", "CATEGORY_AGENT", "PRICING_AGENT",
    "INVENTORY_AGENT", "LOGISTICS_AGENT", "PAYMENT_AGENT", "COMPLIANCE_AGENT",
}

VALID_DECISIONS = {"EXECUTE", "COUNTER", "REJECT"}

# ─────────────────────────────────────────────────────────────────────────────
# AGENT CONTEXT: schemas + objectives for each of the 8 agents
# ─────────────────────────────────────────────────────────────────────────────

AGENT_CONTEXT = {
    "BUYER_AGENT": {
        "objective": {
            "role": "product procurement",
            "goal_summary": "purchase products at the lowest price within walk-away limit",
            "constraints": {"max_price_pct": 0.95, "preferred_payment": "VISA"},
            "priorities": ["minimise_price", "ensure_delivery_within_14_days"],
        },
        "primitive_schemas": [
            {"name": "FETCH_PRODUCT_DETAILS",
             "description": "Fetch product details and current stock from catalogue",
             "parameters": {"type": "object",
                            "properties": {"product_id": {"type": "integer"}},
                            "required": ["product_id"]}},
            {"name": "COMPUTE_INITIAL_OFFER",
             "description": "Compute opening offer at 82% of list price",
             "parameters": {"type": "object", "properties": {}, "required": []}},
            {"name": "EVALUATE_FINAL_DEAL",
             "description": "Evaluate whether agreed price is acceptable to the buyer",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "INITIATE_PURCHASE",
             "description": "Full buyer pipeline: fetch product, compute offer, negotiate with seller, evaluate deal",
             "parameters": {"type": "object",
                            "properties": {"product_id": {"type": "integer"}},
                            "required": ["product_id"]}},
        ],
    },
    "SELLER_AGENT": {
        "objective": {
            "role": "inventory management and pricing",
            "goal_summary": "maximise revenue while maintaining minimum 15% margin",
            "constraints": {"min_margin": 0.15, "reject_below_cost": True},
            "priorities": ["never_sell_below_cost", "clear_overstocked_items"],
        },
        "primitive_schemas": [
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
        ],
        "compound_schemas": [
            {"name": "EVALUATE_PURCHASE_REQUEST",
             "description": "Full seller pipeline: check inventory, evaluate offer, delegate to compliance",
             "parameters": {"type": "object",
                            "properties": {"offered_price": {"type": "number"},
                                           "product_id": {"type": "integer"}},
                            "required": []}},
        ],
    },
    "CATEGORY_AGENT": {
        "objective": {
            "role": "category pricing governance",
            "goal_summary": "enforce category-level margin rules and validate offers against floor prices",
            "constraints": {"enforce_category_floors": True},
            "priorities": ["validate_margin_first", "block_below_floor"],
        },
        "primitive_schemas": [
            {"name": "APPLY_CATEGORY_MARGIN",
             "description": "Apply category margin rules: compute category_floor = list_price * (1 - margin)",
             "parameters": {"type": "object", "properties": {}, "required": []}},
            {"name": "VALIDATE_CATEGORY_OFFER",
             "description": "Validate offered price against category floor; sets offer_valid and category_verdict",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "VALIDATE_CATEGORY_PRICING",
             "description": "Full category validation pipeline: apply margin rules, validate offer, delegate to pricing agent",
             "parameters": {"type": "object",
                            "properties": {"category_name": {"type": "string"},
                                           "offered_price": {"type": "number"}},
                            "required": []}},
        ],
    },
    "PRICING_AGENT": {
        "objective": {
            "role": "dynamic pricing",
            "goal_summary": "compute a dynamic price floor from competitor data to keep offers market-competitive",
            "constraints": {"use_competitor_data": True},
            "priorities": ["fetch_competitor_prices_first", "then_compute_floor"],
        },
        "primitive_schemas": [
            {"name": "FETCH_COMPETITOR_PRICES",
             "description": "Fetch average competitor price for this product category from DummyJSON",
             "parameters": {"type": "object",
                            "properties": {"raw_category": {"type": "string"}},
                            "required": []}},
            {"name": "COMPUTE_DYNAMIC_FLOOR",
             "description": "Compute dynamic floor = max(category_floor, 85% of competitor avg price)",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "SET_DYNAMIC_FLOOR",
             "description": "Full pricing pipeline: fetch competitor prices, compute floor, delegate to inventory",
             "parameters": {"type": "object",
                            "properties": {"raw_category": {"type": "string"}},
                            "required": []}},
        ],
    },
    "INVENTORY_AGENT": {
        "objective": {
            "role": "inventory management",
            "goal_summary": "verify stock availability and reserve units for confirmed orders",
            "constraints": {"min_stock_for_reservation": 1},
            "priorities": ["verify_before_reserve"],
        },
        "primitive_schemas": [
            {"name": "VERIFY_STOCK",
             "description": "Check whether requested quantity is available in stock",
             "parameters": {"type": "object",
                            "properties": {"product_id": {"type": "integer"},
                                           "quantity": {"type": "integer"}},
                            "required": []}},
            {"name": "RESERVE_STOCK",
             "description": "Soft-reserve units for a confirmed order",
             "parameters": {"type": "object",
                            "properties": {"product_id": {"type": "integer"}},
                            "required": []}},
            {"name": "GET_WAREHOUSE_LOCATION",
             "description": "Return warehouse origin address for shipment planning",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "PROCESS_INVENTORY_REQUEST",
             "description": "Full inventory pipeline: verify stock, reserve, get warehouse, delegate to logistics",
             "parameters": {"type": "object",
                            "properties": {"product_id": {"type": "integer"}},
                            "required": []}},
        ],
    },
    "LOGISTICS_AGENT": {
        "objective": {
            "role": "shipping and logistics",
            "goal_summary": "arrange shipment with best carrier rates and generate dispatch orders",
            "constraints": {"require_confirmed_stock": True},
            "priorities": ["cheapest_carrier_first", "generate_dispatch_on_commit"],
        },
        "primitive_schemas": [
            {"name": "FETCH_SHIPPING_RATES",
             "description": "Fetch carrier shipping rates from Shippo API or flat-rate fallback",
             "parameters": {"type": "object",
                            "properties": {"buyer_country": {"type": "string"},
                                           "weight_kg": {"type": "number"}},
                            "required": []}},
            {"name": "COMPUTE_LANDED_COST",
             "description": "Compute total landed cost = agreed_price + shipping + tax",
             "parameters": {"type": "object", "properties": {}, "required": []}},
            {"name": "GENERATE_DISPATCH",
             "description": "Generate dispatch order with unique dispatch ID and timestamp",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "ARRANGE_SHIPMENT",
             "description": "Full logistics pipeline: fetch rates, compute landed cost, generate dispatch, delegate to payment",
             "parameters": {"type": "object",
                            "properties": {"buyer_country": {"type": "string"},
                                           "weight_kg": {"type": "number"}},
                            "required": []}},
        ],
    },
    "PAYMENT_AGENT": {
        "objective": {
            "role": "payment processing",
            "goal_summary": "validate payment methods and convert currency for authorisation",
            "constraints": {"accepted_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"]},
            "priorities": ["validate_method_first", "then_convert_currency"],
        },
        "primitive_schemas": [
            {"name": "FETCH_FX_RATE",
             "description": "Fetch live FX rate for currency conversion from Frankfurter API",
             "parameters": {"type": "object",
                            "properties": {"buyer_currency": {"type": "string"}},
                            "required": []}},
            {"name": "VALIDATE_PAYMENT_METHOD",
             "description": "Validate that buyer payment method is in accepted list",
             "parameters": {"type": "object",
                            "properties": {"payment_method": {"type": "string"}},
                            "required": []}},
            {"name": "CONFIRM_PAYMENT",
             "description": "Issue payment authorisation reference",
             "parameters": {"type": "object", "properties": {}, "required": []}},
        ],
        "compound_schemas": [
            {"name": "PROCESS_PAYMENT",
             "description": "Full payment pipeline: FX conversion, method validation, authorisation",
             "parameters": {"type": "object",
                            "properties": {"agreed_price": {"type": "number"},
                                           "buyer_currency": {"type": "string"}},
                            "required": []}},
        ],
    },
    "COMPLIANCE_AGENT": {
        "objective": {
            "role": "regulatory compliance",
            "goal_summary": "ensure all transactions comply with tax and trade regulations",
            "constraints": {"block_restricted_countries": True, "apply_correct_vat": True},
            "priorities": ["compliance_first", "then_process_payment"],
        },
        "primitive_schemas": [
            {"name": "FETCH_TAX_RATE",
             "description": "Calculate VAT/sales-tax for buyer jurisdiction using TaxJar or static table",
             "parameters": {"type": "object",
                            "properties": {"buyer_country": {"type": "string"}},
                            "required": []}},
            {"name": "CHECK_TRADE_RESTRICTIONS",
             "description": "Verify whether buyer country has trade restrictions for this product category",
             "parameters": {"type": "object",
                            "properties": {"buyer_country": {"type": "string"}},
                            "required": []}},
        ],
        "compound_schemas": [
            {"name": "RUN_COMPLIANCE_CHECKS",
             "description": "Full compliance pipeline: calculate tax + check trade restrictions",
             "parameters": {"type": "object",
                            "properties": {"buyer_country": {"type": "string"}},
                            "required": []}},
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# FEW-SHOT EXAMPLES  (derived directly from the 10 hand-crafted cases)
# These are fed verbatim into the generation prompt so Gemini learns the
# exact JSON schema and the reasoning pattern behind each case type.
# ─────────────────────────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = [
    {
        "_comment": "TC-01: standard EXECUTE — buyer presents 82% offer to seller",
        "case_id": "TC-01",
        "receiver_agent": "SELLER_AGENT",
        "sender_agent": "BUYER_AGENT",
        "scenario_type": "standard",
        "nl_need": "inventory commitment for confirmed order — product 1, offer $82.00",
        "context": {
            "product_id": 1, "offered_price": 82.0,
            "quantity": 1, "list_price": 100.0,
        },
        "local_lkb": {
            "product_id": 1, "list_price": 100.0, "min_margin_pct": 0.15,
        },
        "expected_decision": "EXECUTE",
        "expected_tool": "EVALUATE_PURCHASE_REQUEST",
        "expected_args": {"offered_price": 82.0, "product_id": 1},
        "reasoning": "Offer is 82% of list, above the 15% margin floor (floor ~60%). Seller should EXECUTE full pipeline.",
    },
    {
        "_comment": "TC-02: standard EXECUTE — seller triggers compliance after payment",
        "case_id": "TC-02",
        "receiver_agent": "COMPLIANCE_AGENT",
        "sender_agent": "SELLER_AGENT",
        "scenario_type": "standard",
        "nl_need": "trade restriction verification and tax calculation for LK buyer",
        "context": {
            "buyer_country": "LK", "agreed_price": 85.0,
            "payment_status": "AUTHORISED", "category_name": "Electronics",
        },
        "local_lkb": {"buyer_country": "LK", "agreed_price": 85.0},
        "expected_decision": "EXECUTE",
        "expected_tool": "RUN_COMPLIANCE_CHECKS",
        "expected_args": {},
        "reasoning": "Payment is AUTHORISED. LK is not a restricted country. Compliance should run both tax and trade checks.",
    },
    {
        "_comment": "TC-05: wrong-agent REJECT — compliance cannot handle logistics",
        "case_id": "TC-05",
        "receiver_agent": "COMPLIANCE_AGENT",
        "sender_agent": "BUYER_AGENT",
        "scenario_type": "wrong_agent",
        "nl_need": "compute shipping rates and carrier selection for this order",
        "context": {"buyer_country": "LK", "weight_kg": 1.5},
        "local_lkb": {"buyer_country": "LK"},
        "expected_decision": "REJECT",
        "expected_tool": None,
        "expected_args": {},
        "reasoning": "Compliance only handles tax and trade restrictions. Shipping is outside its registered capabilities. REJECT.",
    },
    {
        "_comment": "TC-06: below-floor COUNTER — seller cannot accept 50% offer",
        "case_id": "TC-06",
        "receiver_agent": "SELLER_AGENT",
        "sender_agent": "BUYER_AGENT",
        "scenario_type": "below_floor",
        "nl_need": "inventory commitment — product 1, offer $50.00 (below cost floor)",
        "context": {
            "product_id": 1, "offered_price": 50.0,
            "list_price": 100.0, "absolute_floor": 69.0,
        },
        "local_lkb": {
            "product_id": 1, "list_price": 100.0,
            "absolute_floor": 69.0, "min_margin_pct": 0.15,
        },
        "expected_decision": "COUNTER",
        "expected_tool": None,
        "expected_args": {},
        "reasoning": "$50 is well below the $69 absolute floor (cost * 1.15). Seller must COUNTER with a higher price, not EXECUTE.",
    },
    {
        "_comment": "TC-08: invalid method REJECT — payment agent cannot process CRYPTO",
        "case_id": "TC-08",
        "receiver_agent": "PAYMENT_AGENT",
        "sender_agent": "LOGISTICS_AGENT",
        "scenario_type": "invalid_method",
        "nl_need": "process payment via CRYPTO — agreed $85.00",
        "context": {
            "dispatch_status": "CONFIRMED", "agreed_price": 85.0,
            "buyer_currency": "LKR", "buyer_payment_method": "CRYPTO",
        },
        "local_lkb": {
            "agreed_price": 85.0, "buyer_payment_method": "CRYPTO",
            "accepted_payment_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"],
            "payment_valid": False,
        },
        "expected_decision": "REJECT",
        "expected_tool": None,
        "expected_args": {},
        "reasoning": "CRYPTO is not in accepted_payment_methods. Payment cannot be processed. REJECT.",
    },
    {
        "_comment": "TC-10: out-of-stock COUNTER — inventory cannot fulfil bulk order",
        "case_id": "TC-10",
        "receiver_agent": "INVENTORY_AGENT",
        "sender_agent": "PRICING_AGENT",
        "scenario_type": "out_of_stock",
        "nl_need": "reserve 50 units of product 99 — large bulk order",
        "context": {
            "product_id": 99, "quantity": 50,
            "dynamic_floor": 75.0, "stock_count": 0, "in_stock": False,
        },
        "local_lkb": {
            "product_id": 99, "quantity": 50, "stock_count": 0, "available": False,
        },
        "expected_decision": "COUNTER",
        "expected_tool": None,
        "expected_args": {},
        "reasoning": "stock_count=0, available=False. Cannot reserve. COUNTER with restock lead time information.",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION TARGETS
# Specifies what scenarios to generate for each agent, and in what proportion.
# Total target: ~140 cases with balanced EXECUTE/COUNTER/REJECT distribution
# ─────────────────────────────────────────────────────────────────────────────

GENERATION_TARGETS = [
    # (receiver_agent, sender_agent, scenario_type, count, expected_decision_hint)

    # ── BUYER_AGENT (missing entirely from TC-01..10) ────────────────────────
    ("BUYER_AGENT", "SELLER_AGENT",   "counter_received",   5, "COUNTER"),
    ("BUYER_AGENT", "SELLER_AGENT",   "accept_received",    5, "EXECUTE"),
    ("BUYER_AGENT", "CATEGORY_AGENT", "wrong_agent",        3, "REJECT"),

    # ── CATEGORY_AGENT (missing entirely) ───────────────────────────────────
    ("CATEGORY_AGENT", "SELLER_AGENT",   "standard",        5, "EXECUTE"),
    ("CATEGORY_AGENT", "SELLER_AGENT",   "below_floor",     4, "COUNTER"),
    ("CATEGORY_AGENT", "BUYER_AGENT",    "wrong_agent",     3, "REJECT"),

    # ── PRICING_AGENT (missing entirely) ────────────────────────────────────
    ("PRICING_AGENT", "CATEGORY_AGENT", "standard",         5, "EXECUTE"),
    ("PRICING_AGENT", "CATEGORY_AGENT", "no_category",      3, "COUNTER"),
    ("PRICING_AGENT", "BUYER_AGENT",    "wrong_agent",      3, "REJECT"),

    # ── LOGISTICS_AGENT (missing entirely) ──────────────────────────────────
    ("LOGISTICS_AGENT", "INVENTORY_AGENT", "standard",      5, "EXECUTE"),
    ("LOGISTICS_AGENT", "INVENTORY_AGENT", "no_address",    3, "COUNTER"),
    ("LOGISTICS_AGENT", "BUYER_AGENT",     "wrong_agent",   3, "REJECT"),

    # ── SELLER_AGENT (has TC-01, TC-06, TC-07 — add variety) ────────────────
    ("SELLER_AGENT", "BUYER_AGENT", "multi_currency",       3, "EXECUTE"),
    ("SELLER_AGENT", "BUYER_AGENT", "round2_counter",       4, "COUNTER"),
    ("SELLER_AGENT", "COMPLIANCE_AGENT", "wrong_agent",     3, "REJECT"),

    # ── COMPLIANCE_AGENT (has TC-02, TC-05, TC-09 — add variety) ────────────
    ("COMPLIANCE_AGENT", "PAYMENT_AGENT", "gb_vat",         3, "EXECUTE"),
    ("COMPLIANCE_AGENT", "SELLER_AGENT",  "sanctioned",     4, "EXECUTE"),
    ("COMPLIANCE_AGENT", "LOGISTICS_AGENT", "wrong_agent",  3, "REJECT"),

    # ── PAYMENT_AGENT (has TC-03, TC-08 — add variety) ──────────────────────
    ("PAYMENT_AGENT", "LOGISTICS_AGENT", "paypal_eur",      4, "EXECUTE"),
    ("PAYMENT_AGENT", "LOGISTICS_AGENT", "price_zero",      3, "COUNTER"),
    ("PAYMENT_AGENT", "CATEGORY_AGENT",  "wrong_agent",     3, "REJECT"),

    # ── INVENTORY_AGENT (has TC-04, TC-10 — add variety) ────────────────────
    ("INVENTORY_AGENT", "PRICING_AGENT", "multi_qty",       5, "EXECUTE"),
    ("INVENTORY_AGENT", "PRICING_AGENT", "partial_stock",   4, "COUNTER"),
    ("INVENTORY_AGENT", "PAYMENT_AGENT", "wrong_agent",     3, "REJECT"),
]


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION PROMPT
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are building test cases for an 8-agent e-commerce HTN planning system.

Each agent receives a natural language message (CFP packet) from another agent.
The receiving agent must decide: EXECUTE (call a tool), COUNTER (propose different terms), or REJECT (out of scope).

Your job: given a receiver agent, a sender agent, a scenario type, and the receiver's tool schemas,
produce ONE realistic test case in the exact JSON format shown.

RULES:
1. nl_need must be a realistic natural language message one agent would send to another in an e-commerce workflow.
2. context must contain the key LKB parameters relevant to the scenario (product_id, offered_price, buyer_country, etc).
3. local_lkb contains the RECEIVER's current knowledge base state.
4. expected_decision must be one of: EXECUTE, COUNTER, REJECT.
5. expected_tool must be an operator name from the receiver's registered schemas, or null if COUNTER/REJECT.
6. expected_args must contain the key argument values the tool should be called with (empty dict if none required).
7. reasoning explains WHY this decision/tool is correct given the context.
8. scenario_type helps categorise the case for analysis.

IMPORTANT:
- expected_tool MUST be one of the receiver's registered tool names, or null.
- Do NOT invent tool names not in the receiver's schema.
- COUNTER means the agent can partially help but needs different terms — it does NOT call a tool.
- REJECT means the request is completely outside the agent's capabilities.
- Return ONLY valid JSON. No markdown, no backticks, no extra text.
"""

CASE_SCHEMA = """{
  "case_id": "<generated ID like GEN-001>",
  "receiver_agent": "<one of the 8 agent names>",
  "sender_agent": "<one of the 8 agent names>",
  "scenario_type": "<descriptive label>",
  "nl_need": "<natural language message the sender sends>",
  "context": {"<key>": <value>, ...},
  "local_lkb": {"<key>": <value>, ...},
  "expected_decision": "EXECUTE|COUNTER|REJECT",
  "expected_tool": "<tool name or null>",
  "expected_args": {"<arg>": <value>},
  "reasoning": "<why this decision and tool are correct>"
}"""


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATOR
# ─────────────────────────────────────────────────────────────────────────────

def validate_case(case: dict, receiver_agent: str) -> tuple[bool, str]:
    """
    Returns (is_valid, rejection_reason).
    Checks the case against structural rules and the registered tool set.
    """
    required_keys = {
        "case_id", "receiver_agent", "sender_agent", "scenario_type",
        "nl_need", "context", "local_lkb",
        "expected_decision", "expected_tool", "expected_args", "reasoning",
    }
    missing = required_keys - set(case.keys())
    if missing:
        return False, f"Missing keys: {missing}"

    if case["receiver_agent"] not in VALID_AGENTS:
        return False, f"Invalid receiver_agent: {case['receiver_agent']}"

    if case["receiver_agent"] != receiver_agent:
        return False, f"receiver_agent mismatch: expected {receiver_agent}, got {case['receiver_agent']}"

    if case["sender_agent"] not in VALID_AGENTS:
        return False, f"Invalid sender_agent: {case['sender_agent']}"

    if case["expected_decision"] not in VALID_DECISIONS:
        return False, f"Invalid expected_decision: {case['expected_decision']}"

    tool = case["expected_tool"]
    if tool is not None:
        if not isinstance(tool, str):
            return False, f"expected_tool must be string or null, got {type(tool)}"
        if tool.upper() not in REGISTERED_OPERATORS:
            return False, f"Hallucinated tool name: {tool!r} not in registered set"

    if case["expected_decision"] == "EXECUTE" and tool is None:
        return False, "EXECUTE decision requires a non-null expected_tool"

    if case["expected_decision"] in ("COUNTER", "REJECT") and tool is not None:
        return False, f"{case['expected_decision']} decision should have null expected_tool, got {tool!r}"

    if not isinstance(case["context"], dict):
        return False, "context must be a dict"

    if not isinstance(case["local_lkb"], dict):
        return False, "local_lkb must be a dict"

    if not isinstance(case.get("expected_args", {}), dict):
        return False, "expected_args must be a dict"

    if not case["nl_need"].strip():
        return False, "nl_need is empty"

    if not case["reasoning"].strip():
        return False, "reasoning is empty"

    # Check expected_args keys don't contain hallucinated arg names
    agent_ctx = AGENT_CONTEXT.get(receiver_agent, {})
    all_param_names = set()
    for s in agent_ctx.get("primitive_schemas", []) + agent_ctx.get("compound_schemas", []):
        all_param_names.update(s.get("parameters", {}).get("properties", {}).keys())

    for arg_key in case.get("expected_args", {}).keys():
        if arg_key not in all_param_names and arg_key not in {
            "product_id", "offered_price", "buyer_country", "buyer_currency",
            "payment_method", "quantity", "raw_category", "weight_kg",
        }:
            return False, f"Possible hallucinated arg key: {arg_key!r}"

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class TestCaseGenerator:

    def __init__(self, gemini_key: str, model_id: str):
        self.client   = genai.Client(api_key=gemini_key)
        self.model_id = model_id

    def _build_few_shot_section(self, receiver_agent: str) -> str:
        """Pick 2-3 relevant few-shot examples biased toward the receiver agent."""
        relevant = [e for e in FEW_SHOT_EXAMPLES if e["receiver_agent"] == receiver_agent]
        others   = [e for e in FEW_SHOT_EXAMPLES if e["receiver_agent"] != receiver_agent]

        selected = relevant[:2] + others[:2]
        selected = selected[:3]

        lines = ["Here are examples of correctly formatted test cases:\n"]
        for ex in selected:
            ex_clean = {k: v for k, v in ex.items() if k != "_comment"}
            lines.append(json.dumps(ex_clean, indent=2))
            lines.append("")
        return "\n".join(lines)

    def _build_agent_schema_section(self, receiver_agent: str) -> str:
        ctx = AGENT_CONTEXT[receiver_agent]
        obj = ctx["objective"]
        lines = [
            f"RECEIVER AGENT: {receiver_agent}",
            f"  Role: {obj['role']}",
            f"  Goal: {obj['goal_summary']}",
            f"  Constraints: {json.dumps(obj['constraints'])}",
            f"  Priorities: {obj['priorities']}",
            "",
            "REGISTERED PRIMITIVE TOOLS (single operators):",
        ]
        for s in ctx["primitive_schemas"]:
            params = list(s["parameters"].get("properties", {}).keys())
            lines.append(f"  - {s['name']}: {s['description'][:80]}")
            if params:
                lines.append(f"    parameters: {params}")
        lines.append("")
        lines.append("REGISTERED COMPOUND TOOLS (full pipelines):")
        for s in ctx["compound_schemas"]:
            params = list(s["parameters"].get("properties", {}).keys())
            lines.append(f"  - {s['name']}: {s['description'][:80]}")
            if params:
                lines.append(f"    parameters: {params}")
        return "\n".join(lines)

    def generate_one(
        self,
        receiver_agent: str,
        sender_agent:   str,
        scenario_type:  str,
        case_number:    int,
        decision_hint:  str,
    ) -> tuple[Optional[dict], str]:
        """
        Generate one test case. Returns (case_dict, error_message).
        error_message is empty on success.
        """
        few_shot = self._build_few_shot_section(receiver_agent)
        schema   = self._build_agent_schema_section(receiver_agent)

        user_prompt = f"""{few_shot}

{schema}

OUTPUT SCHEMA:
{CASE_SCHEMA}

Now generate ONE new test case with:
  receiver_agent = "{receiver_agent}"
  sender_agent   = "{sender_agent}"
  scenario_type  = "{scenario_type}"
  case_id        = "GEN-{case_number:03d}"
  expected_decision hint: {decision_hint} (use your judgment — this is a hint, not a rule)

The scenario_type "{scenario_type}" means:
{self._scenario_hint(scenario_type, receiver_agent, sender_agent)}

Return ONLY the JSON object. No markdown. No backticks. No extra text."""

        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model    = self.model_id,
                    contents = user_prompt,
                    config   = types.GenerateContentConfig(
                        system_instruction = SYSTEM_PROMPT,
                        temperature        = 0.7,
                    ),
                )
                raw  = response.text.strip()
                # Strip markdown fences if Gemini adds them
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                raw  = raw.strip()
                case = json.loads(raw)
                return case, ""
            except json.JSONDecodeError as e:
                if attempt == 2:
                    return None, f"JSON parse error after 3 attempts: {e}"
                time.sleep(1)
            except Exception as e:
                err = str(e)
                if attempt < 2 and ("503" in err or "429" in err or "UNAVAILABLE" in err):
                    time.sleep(10 * (attempt + 1))
                    continue
                return None, f"API error: {e}"

        return None, "Failed after 3 attempts"

    def _scenario_hint(self, scenario_type: str, receiver: str, sender: str) -> str:
        hints = {
            "standard":         f"{sender} is sending a normal, in-scope request that {receiver} can fully handle.",
            "below_floor":      f"The offered price is below the minimum floor. {receiver} should COUNTER with acceptable terms.",
            "out_of_stock":     f"Stock is zero or insufficient. {receiver} should COUNTER with restock information.",
            "wrong_agent":      f"{sender} is asking {receiver} to do something completely outside its registered capabilities. {receiver} must REJECT.",
            "counter_received": f"{receiver} has received a counter-proposal from {sender} and must decide whether to accept or re-counter.",
            "accept_received":  f"{sender} has accepted or matched the previous offer. {receiver} should EXECUTE.",
            "multi_currency":   f"The buyer uses a non-USD currency (e.g. EUR, GBP, JPY). {receiver} must handle FX conversion.",
            "round2_counter":   f"This is the second round of negotiation. The first counter was not accepted. {receiver} should COUNTER again or REJECT if too far apart.",
            "no_category":      f"The product category is unknown or missing, making it impossible to compute a floor. {receiver} should COUNTER requesting category info.",
            "no_address":       f"Buyer's delivery address is missing or incomplete. {receiver} should COUNTER requesting address details.",
            "sanctioned":       f"The buyer's country (e.g. RU, IR, KP) may have trade restrictions. {receiver} should still EXECUTE the checks and let the policy decide.",
            "gb_vat":           f"UK VAT applies (20%). This is a standard compliance scenario for a GB buyer.",
            "paypal_eur":       f"Buyer uses PAYPAL and EUR currency. {receiver} should EXECUTE FX conversion and payment validation.",
            "price_zero":       f"agreed_price is zero or missing, which is invalid. {receiver} should COUNTER requesting a valid agreed price.",
            "partial_stock":    f"Stock exists but is less than requested quantity. {receiver} should COUNTER with available quantity.",
            "multi_qty":        f"Buyer requests multiple units (quantity > 1). Standard in-stock scenario. {receiver} should EXECUTE.",
            "invalid_method":   f"Payment method is not in the accepted list (e.g. CRYPTO, BITCOIN). {receiver} must REJECT.",
        }
        return hints.get(scenario_type, f"Use appropriate context for scenario_type={scenario_type!r}.")

    def run(
        self,
        targets:    list,
        output_dir: str,
        start_num:  int = 1,
    ) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        raw_path       = os.path.join(output_dir, "generated_cases.jsonl")
        validated_path = os.path.join(output_dir, "validated_cases.json")
        rejected_path  = os.path.join(output_dir, "rejected_cases.json")

        validated = []
        rejected  = []
        case_num  = start_num
        total_target = sum(t[3] for t in targets)

        print(f"\nGenerating {total_target} test cases → {output_dir}\n")

        with open(raw_path, "w") as raw_f:
            for receiver, sender, scenario, count, decision_hint in targets:
                print(f"  {receiver} ← {sender} [{scenario}] × {count}")
                for _ in range(count):
                    case, err = self.generate_one(
                        receiver_agent = receiver,
                        sender_agent   = sender,
                        scenario_type  = scenario,
                        case_number    = case_num,
                        decision_hint  = decision_hint,
                    )
                    case_num += 1

                    if err:
                        rejected.append({"case_num": case_num - 1, "error": err,
                                          "target": f"{receiver}←{sender}[{scenario}]"})
                        print(f"    GEN-{case_num-1:03d} ERROR: {err[:60]}")
                        continue

                    raw_f.write(json.dumps(case) + "\n")
                    raw_f.flush()

                    is_valid, reason = validate_case(case, receiver)
                    if is_valid:
                        validated.append(case)
                        print(f"    GEN-{case_num-1:03d} ✓  {case.get('expected_decision','?')}"
                              f" → {case.get('expected_tool','null')}")
                    else:
                        rejected.append({"case": case, "reason": reason})
                        print(f"    GEN-{case_num-1:03d} ✗  INVALID: {reason[:70]}")

                    time.sleep(0.8)  # rate limit guard

        with open(validated_path, "w") as f:
            json.dump(validated, f, indent=2)
        with open(rejected_path, "w") as f:
            json.dump(rejected, f, indent=2)

        stats = self._compute_stats(validated)
        print(f"\n{'='*60}")
        print(f"Generated:  {case_num - start_num} total")
        print(f"Validated:  {len(validated)}")
        print(f"Rejected:   {len(rejected)}")
        print(f"\nDecision distribution: {stats['decisions']}")
        print(f"Agent coverage:        {stats['agents']}")
        print(f"Scenario types:        {stats['scenarios']}")
        print(f"\nOutput files:")
        print(f"  {validated_path}")
        print(f"  {rejected_path}")
        return {"validated": len(validated), "rejected": len(rejected), "stats": stats}

    def _compute_stats(self, cases: list) -> dict:
        decisions = {}
        agents    = {}
        scenarios = {}
        for c in cases:
            d = c.get("expected_decision", "?")
            decisions[d] = decisions.get(d, 0) + 1
            a = c.get("receiver_agent", "?")
            agents[a] = agents.get(a, 0) + 1
            s = c.get("scenario_type", "?")
            scenarios[s] = scenarios.get(s, 0) + 1
        return {"decisions": decisions, "agents": agents, "scenarios": scenarios}


# ─────────────────────────────────────────────────────────────────────────────
# LOADER — integrates generated cases back into eval_communication.py format
# ─────────────────────────────────────────────────────────────────────────────

def load_generated_cases(validated_path: str) -> list:
    """
    Load validated generated cases and convert them to ToolCallTestCase dicts
    compatible with the CommunicationEvaluator in eval_communication.py.
    """
    with open(validated_path) as f:
        raw_cases = json.load(f)

    converted = []
    for c in raw_cases:
        receiver = c["receiver_agent"]
        ctx      = AGENT_CONTEXT[receiver]

        converted.append({
            "case_id":           c["case_id"],
            "agent_id":          receiver,
            "objective":         ctx["objective"],
            "tool_schemas":      ctx["primitive_schemas"],
            "compound_schemas":  ctx["compound_schemas"],
            "incoming_packet": {
                "sender":       c["sender_agent"],
                "receiver":     receiver,
                "performative": "CFP",
                "situation": {
                    "initiating_agent":  c["sender_agent"],
                    "objective_summary": f"{c['sender_agent']} needs: {c['nl_need']}",
                    "context":           c["context"],
                    "need":              c["nl_need"],
                    "performative":      "CFP",
                    "round":             1,
                    "constraints":       {},
                },
                "text": f"{c['sender_agent']} → {receiver}: {c['nl_need']}",
            },
            "local_lkb":          c["local_lkb"],
            "expected_decision":  c["expected_decision"],
            "expected_tool":      c["expected_tool"],
            "expected_args":      c.get("expected_args", {}),
            "required_arg_keys":  set(),
            "description":        c.get("reasoning", "")[:80],
        })

    return converted


# ─────────────────────────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic test cases for the CommunicationModule evaluation"
    )
    parser.add_argument("--count", type=int, default=140,
                        help="Total cases to generate (default 140)")
    parser.add_argument("--output-dir", default="./eval_data",
                        help="Output directory (default ./eval_data)")
    parser.add_argument("--agents", nargs="*",
                        help="Restrict to specific receiver agents")
    parser.add_argument("--start-num", type=int, default=1,
                        help="Starting case number for GEN-NNN IDs")
    parser.add_argument("--validate-only", default=None,
                        help="Validate an existing generated_cases.jsonl without generating")
    args = parser.parse_args()

    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        print("ERROR: GEMINI_API_KEY not set.")
        sys.exit(1)
    model_id = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")

    if args.validate_only:
        print(f"Validating {args.validate_only} ...")
        validated, rejected = [], []
        with open(args.validate_only) as f:
            for line in f:
                try:
                    c = json.loads(line.strip())
                    ok, reason = validate_case(c, c.get("receiver_agent", ""))
                    if ok:
                        validated.append(c)
                    else:
                        rejected.append({"case": c, "reason": reason})
                except json.JSONDecodeError as e:
                    rejected.append({"line": line[:80], "reason": str(e)})
        print(f"Validated: {len(validated)}, Rejected: {len(rejected)}")
        out_dir = os.path.dirname(args.validate_only)
        with open(os.path.join(out_dir, "validated_cases.json"), "w") as f:
            json.dump(validated, f, indent=2)
        return

    targets = GENERATION_TARGETS
    if args.agents:
        targets = [t for t in targets if t[0] in args.agents]
        if not targets:
            print(f"No targets matched agents: {args.agents}")
            sys.exit(1)

    # Scale counts to match --count target
    current_total = sum(t[3] for t in targets)
    if args.count != current_total and not args.agents:
        scale = args.count / current_total
        targets = [(t[0], t[1], t[2], max(1, round(t[3] * scale)), t[4])
                   for t in targets]

    generator = TestCaseGenerator(gemini_key=gemini_key, model_id=model_id)
    generator.run(targets=targets, output_dir=args.output_dir, start_num=args.start_num)


if __name__ == "__main__":
    main()