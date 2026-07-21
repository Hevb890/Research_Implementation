import os
import sys
import json
import time
import asyncio
import argparse
import traceback as tb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import networkx as nx
from dotenv import load_dotenv
load_dotenv()

from Agent.Core.HTN_Elements import AgentObjective, Capability, Operator, Method, PreCondition, Effect
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Modules.Communication_Module import CommunicationModule
from Agent.Agent_Entity import Agent
from Agent.Agent_Crew import AgentCrew
from Agent.Core.Trace_Logger import global_trace

from workflow_capabilities import (
    compute_initial_offer, evaluate_seller_offer,
    apply_category_margin_rules, validate_offer_against_category,
    fetch_competitor_prices, compute_dynamic_floor,
    verify_stock_availability, reserve_stock, get_warehouse_location,
    fetch_shipping_rates,
    fetch_fx_rate, validate_payment_method, issue_payment_confirmation,
    fetch_tax_rate, check_trade_restrictions,
)


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTER
# ─────────────────────────────────────────────────────────────────────────────

def _wrap(fn):
    def _cap(agent, context, **kwargs):
        state = agent.lkb.get_all()
        result = fn(state)
        for k, v in state.items():
            agent.lkb.update_param(k, v)
        return result
    return _cap


def _op(task_id, fn, params=None, tool_schema=None):
    cap = Capability(task_id, _wrap(fn), target_module="workflow_capabilities")
    return Operator(task_id, cap, params=params or {},
                    tool_schema=tool_schema or {})


def _request_op(task_id, target_agent, intent):
    """REQUEST_* operator — solver detects 'REQUEST' in task_id and calls speak()."""
    cap = Capability(task_id, _wrap(lambda s: {"status": "ok"}),
                     target_module="comms")
    return Operator(task_id, cap,
                    params={"target_agent": target_agent, "intent": intent})


def _method(name, target_task, subtasks, sop, constraint_fn=None):
    return Method(
        name=name, target_task=target_task, subtasks=subtasks,
        constraint_fn=constraint_fn if constraint_fn is not None else (lambda lkb: True), sop=sop,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PRIMITIVE OPERATORS
# ─────────────────────────────────────────────────────────────────────────────

OP_COMPUTE_OFFER     = _op("COMPUTE_INITIAL_OFFER",   compute_initial_offer)
OP_EVALUATE_OFFER    = _op("EVALUATE_SELLER_OFFER",   evaluate_seller_offer,
    tool_schema={"name": "EVALUATE_SELLER_OFFER",
                 "description": "Accept, counter or reject buyer offer",
                 "parameters": {"type": "object",
                                "properties": {"offered_price": {"type": "number"}}}})

OP_APPLY_CATEGORY    = _op("APPLY_CATEGORY_MARGIN",   apply_category_margin_rules)
OP_VALIDATE_CATEGORY = _op("VALIDATE_CATEGORY_OFFER", validate_offer_against_category,
    tool_schema={"name": "VALIDATE_CATEGORY_OFFER",
                 "description": "Validate offer against category floor"})
OP_VALIDATE_CATEGORY.effects = [
    Effect("write_category_verdict",
           lambda lkb, result: lkb.update_param(
               "category_verdict",
               "BLOCK_BELOW_FLOOR"
               if (lkb.get_param("offered_price", 999) < lkb.get_param("category_floor", 0)
                   or lkb.get_param("agreed_price", 999) < lkb.get_param("category_floor", 0))
               else "CONTINUE"
           ))
]

OP_FETCH_COMPETITOR  = _op("FETCH_COMPETITOR_PRICES", fetch_competitor_prices)
OP_COMPUTE_FLOOR     = _op("COMPUTE_DYNAMIC_FLOOR",   compute_dynamic_floor)
OP_VERIFY_STOCK      = _op("VERIFY_STOCK",            verify_stock_availability,
    tool_schema={"name": "VERIFY_STOCK",
                 "description": "Check stock availability",
                 "parameters": {"type": "object",
                                "properties": {"quantity": {"type": "integer"}}}})
OP_VERIFY_STOCK.effects = [
    Effect("write_inventory_verdict",
           lambda lkb, result: lkb.update_param(
               "inventory_verdict",
               result.get("inventory_verdict", lkb.get_param("inventory_verdict", "CONTINUE"))
               if isinstance(result, dict) else lkb.get_param("inventory_verdict", "CONTINUE")
           ))
]

OP_RESERVE_STOCK     = _op("RESERVE_STOCK",           reserve_stock)
OP_GET_WAREHOUSE     = _op("GET_WAREHOUSE_LOCATION",  get_warehouse_location)
OP_FETCH_SHIPPING    = _op("FETCH_SHIPPING_RATES",    fetch_shipping_rates,
    tool_schema={"name": "FETCH_SHIPPING_RATES",
                 "description": "Fetch carrier shipping rates",
                 "parameters": {"type": "object",
                                "properties": {"buyer_country": {"type": "string"}}}})
OP_FETCH_FX          = _op("FETCH_FX_RATE",           fetch_fx_rate)
OP_VALIDATE_PAYMENT  = _op("VALIDATE_PAYMENT_METHOD", validate_payment_method,
    tool_schema={"name": "VALIDATE_PAYMENT_METHOD",
                 "description": "Validate buyer payment method",
                 "parameters": {"type": "object",
                                "properties": {"payment_method": {"type": "string"}}}})
OP_VALIDATE_PAYMENT.effects = [
    Effect("write_payment_valid",
           lambda lkb, result: lkb.update_param(
               "payment_valid",
               result.get("payment_valid", lkb.get_param("payment_valid", True))
               if isinstance(result, dict) else lkb.get_param("payment_valid", True)
           ))
]
OP_CONFIRM_PAYMENT   = _op("CONFIRM_PAYMENT",         issue_payment_confirmation)
OP_FETCH_TAX         = _op("FETCH_TAX_RATE",          fetch_tax_rate)
OP_CHECK_TRADE       = _op("CHECK_TRADE_RESTRICTIONS", check_trade_restrictions,
    tool_schema={"name": "CHECK_TRADE_RESTRICTIONS",
                 "description": "Check trade restrictions for buyer country",
                 "parameters": {"type": "object",
                                "properties": {"buyer_country": {"type": "string"}}}})


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST OPERATORS (inter-agent communication)
# ─────────────────────────────────────────────────────────────────────────────

OP_REQ_SELLER     = _request_op("REQUEST_SELLER",     "SELLER_AGENT",
                                 "evaluate buyer offer and check inventory")
OP_REQ_CATEGORY   = _request_op("REQUEST_CATEGORY",   "CATEGORY_AGENT",
                                 "validate offer against category pricing rules")
OP_REQ_PRICING    = _request_op("REQUEST_PRICING",    "PRICING_AGENT",
                                 "compute dynamic price floor from competitor data")
OP_REQ_PRICING.preconditions = [
    PreCondition(
        "category_not_blocked",
        lambda lkb: (
            lkb.get_param("category_verdict", "CONTINUE") != "BLOCK_BELOW_FLOOR"
        )
    )
]
OP_REQ_INVENTORY  = _request_op("REQUEST_INVENTORY",  "INVENTORY_AGENT",
                                 "verify stock and reserve units for confirmed order")
OP_REQ_LOGISTICS  = _request_op("REQUEST_LOGISTICS",  "LOGISTICS_AGENT",
                                 "get shipping rates and arrange dispatch")
OP_REQ_LOGISTICS.preconditions = [
    PreCondition(
        "stock_available",
        lambda lkb: lkb.get_param("inventory_verdict", "CONTINUE") == "CONTINUE"
    )
]
OP_REQ_PAYMENT    = _request_op("REQUEST_PAYMENT",    "PAYMENT_AGENT",
                                 "validate payment method and authorise transaction")
OP_REQ_COMPLIANCE = _request_op("REQUEST_COMPLIANCE", "COMPLIANCE_AGENT",
                                 "calculate tax and check trade restrictions")
OP_REQ_COMPLIANCE.preconditions = [
    PreCondition(
        "payment_valid",
        lambda lkb: lkb.get_param("payment_valid", True) is not False
    )
]


# ─────────────────────────────────────────────────────────────────────────────
# METHODS
# ─────────────────────────────────────────────────────────────────────────────

BUYER_METHODS = {"INITIATE_PURCHASE": [
    _method("initiate_purchase", "INITIATE_PURCHASE", ["REQUEST_SELLER"],
            sop="When product_id is observed, delegate immediately to SELLER_AGENT.")
]}
BUYER_OPS = {"REQUEST_SELLER": OP_REQ_SELLER}
 

SELLER_METHODS = {"EVALUATE_PURCHASE_REQUEST": [

    # Method 1: sanctioned country — skip negotiation, go direct to COMPLIANCE
    _method("compliance_precheck", "EVALUATE_PURCHASE_REQUEST",
            ["COMPUTE_INITIAL_OFFER", "REQUEST_COMPLIANCE"],
            sop="Buyer from restricted country — direct compliance check.",
            constraint_fn=lambda lkb: lkb.get_param("compliance_direct", False) is True),

    # Method 2: no downstream agents available — SELLER is terminal
    _method("seller_terminal", "EVALUATE_PURCHASE_REQUEST",
            ["COMPUTE_INITIAL_OFFER", "EVALUATE_SELLER_OFFER"],
            sop="Evaluate offer and make final decision.",
            constraint_fn=lambda lkb: lkb.get_param("category_available", True) is False),

    # Method 3: standard — delegate to CATEGORY
    _method("seller_delegate", "EVALUATE_PURCHASE_REQUEST",
            ["COMPUTE_INITIAL_OFFER", "REQUEST_CATEGORY"],
            sop="Compute offer and delegate to CATEGORY_AGENT for margin validation.",
            constraint_fn=lambda lkb: True),
]}
SELLER_OPS = {
    "COMPUTE_INITIAL_OFFER": OP_COMPUTE_OFFER,
    "EVALUATE_SELLER_OFFER": OP_EVALUATE_OFFER,
    "REQUEST_CATEGORY":      OP_REQ_CATEGORY,
    "REQUEST_COMPLIANCE":    OP_REQ_COMPLIANCE
}

 
CATEGORY_METHODS = {"VALIDATE_CATEGORY_PRICING": [
    _method("apply_and_validate", "VALIDATE_CATEGORY_PRICING",
            ["APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER", "REQUEST_PRICING"],
            sop="Apply category margin rules and validate the offer against the category floor. If the offer is below the category floor, halt and report BLOCK_BELOW_FLOOR. If the offer passes, delegate to PRICING_AGENT. "
                "Ignore stock or payment context.")
]}
CATEGORY_OPS = {
    "APPLY_CATEGORY_MARGIN":   OP_APPLY_CATEGORY,
    "VALIDATE_CATEGORY_OFFER": OP_VALIDATE_CATEGORY,
    "REQUEST_PRICING":         OP_REQ_PRICING,
}
 

PRICING_METHODS = {"SET_DYNAMIC_FLOOR": [
    _method("competitor_based", "SET_DYNAMIC_FLOOR",
            ["FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR", "REQUEST_INVENTORY"],
            sop="Fetch competitor prices, compute dynamic floor, delegate to INVENTORY_AGENT.")
]}
PRICING_OPS = {
    "FETCH_COMPETITOR_PRICES": OP_FETCH_COMPETITOR,
    "COMPUTE_DYNAMIC_FLOOR":   OP_COMPUTE_FLOOR,
    "REQUEST_INVENTORY":       OP_REQ_INVENTORY,
}
 
 
INVENTORY_METHODS = {"PROCESS_INVENTORY_REQUEST": [
    _method("verify_and_reserve", "PROCESS_INVENTORY_REQUEST",
            ["VERIFY_STOCK", "RESERVE_STOCK", "GET_WAREHOUSE_LOCATION", "REQUEST_LOGISTICS"],
            sop="Execute the inventory pipeline: verify stock, reserve units, get warehouse location, "
                "then delegate to LOGISTICS_AGENT. Always run VERIFY_STOCK first before making "
                "any stock availability judgement.")
]}
INVENTORY_OPS = {
    "VERIFY_STOCK":           OP_VERIFY_STOCK,
    "RESERVE_STOCK":          OP_RESERVE_STOCK,
    "GET_WAREHOUSE_LOCATION": OP_GET_WAREHOUSE,
    "REQUEST_LOGISTICS":      OP_REQ_LOGISTICS,
}
 
 
# LOGISTICS — cascades to PAYMENT
LOGISTICS_METHODS = {"ARRANGE_SHIPMENT": [
    _method("full_shipment", "ARRANGE_SHIPMENT",
            ["FETCH_SHIPPING_RATES", "REQUEST_PAYMENT"],
            sop="Fetch shipping rates for the confirmed order and delegate to PAYMENT_AGENT. "
                "Do not evaluate payment methods.")
]}
LOGISTICS_OPS = {
    "FETCH_SHIPPING_RATES": OP_FETCH_SHIPPING,
    "REQUEST_PAYMENT":      OP_REQ_PAYMENT,
}
 
 
# PAYMENT — cascades to COMPLIANCE
PAYMENT_METHODS = {"PROCESS_PAYMENT": [
    _method("fx_and_authorise", "PROCESS_PAYMENT",
            ["FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD",
             "CONFIRM_PAYMENT", "REQUEST_COMPLIANCE"],
            sop="Convert currency via FX rate, validate the buyer payment method. If the payment method is invalid, report REJECTED and halt. If valid, confirm payment and delegate to COMPLIANCE_AGENT. "
                "Do not pre-reject based on payment context.")
]}
PAYMENT_OPS = {
    "FETCH_FX_RATE":           OP_FETCH_FX,
    "VALIDATE_PAYMENT_METHOD": OP_VALIDATE_PAYMENT,
    "CONFIRM_PAYMENT":         OP_CONFIRM_PAYMENT,
    "REQUEST_COMPLIANCE":      OP_REQ_COMPLIANCE,
}
 
# COMPLIANCE — always terminal
COMPLIANCE_METHODS = {"RUN_COMPLIANCE_CHECKS": [
    _method("full_compliance", "RUN_COMPLIANCE_CHECKS",
            ["FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS"],
            sop="Calculate applicable tax and check trade restrictions for the buyer country. Report TRADE_RESTRICTED if the country is sanctioned. "
                "trade_cleared=False is a flag, not a halt condition.")
]}
COMPLIANCE_OPS = {
    "FETCH_TAX_RATE":           OP_FETCH_TAX,
    "CHECK_TRADE_RESTRICTIONS": OP_CHECK_TRADE,
}


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVES
# ─────────────────────────────────────────────────────────────────────────────

OBJECTIVES = {
    "BUYER_AGENT": AgentObjective(
        role="product procurement",
        goal_summary="purchase products at the lowest acceptable price",
        constraints={"max_price_pct": 0.99},
        priorities=["minimise_price"],
    ),
    "SELLER_AGENT": AgentObjective(
        role="inventory management and pricing",
        goal_summary="maximise revenue while maintaining minimum 15% margin",
        constraints={"min_margin": 0.15},
        priorities=["never_sell_below_cost"],
    ),
    "CATEGORY_AGENT": AgentObjective(
        role="category pricing governance",
        goal_summary="enforce category-level margin rules above all",
        constraints={"enforce_category_floors": True},
        priorities=["validate_margin_first"],
    ),
    "PRICING_AGENT": AgentObjective(
        role="dynamic pricing",
        goal_summary="compute a market-competitive dynamic price floor",
        constraints={"use_competitor_data": True},
        priorities=["fetch_competitor_prices_first"],
    ),
    "INVENTORY_AGENT": AgentObjective(
        role="inventory management",
        goal_summary="verify stock availability and reserve units",
        constraints={"min_stock_for_reservation": 1},
        priorities=["verify_before_reserve"],
    ),
    "LOGISTICS_AGENT": AgentObjective(
        role="shipping and logistics",
        goal_summary="arrange shipment with best carrier rates",
        constraints={"require_confirmed_stock": True},
        priorities=["cheapest_carrier_first"],
    ),
    "PAYMENT_AGENT": AgentObjective(
        role="payment processing",
        goal_summary="validate payment methods and convert currency for authorisation",
        constraints={"accepted_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"]},
        priorities=["validate_method_first"],
    ),
    "COMPLIANCE_AGENT": AgentObjective(
        role="regulatory compliance",
        goal_summary="ensure transactions comply with tax and trade regulations",
        constraints={"block_restricted_countries": True},
        priorities=["compliance_first"],
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def buyer_trigger(var, val):      return var == "product_id"      and val is not None
def seller_trigger(var, val):     return var == "offered_price"   and val is not None
def pricing_trigger(var, val):    return var == "category_floor"  and val is not None
def logistics_trigger(var, val):  return var == "stock_reserved"  and val is True
def noop_trigger(var, val):       return False


# ─────────────────────────────────────────────────────────────────────────────
# AGENT / CREW BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _build_agent(agent_id, methods, operators, trigger_fn,
                 gemini_key, model_id, initial_lkb=None):
    lkb  = LocalKnowledgeBase(agent_id, initial_lkb or {})
    comm = CommunicationModule(api_key=gemini_key, model_id=model_id)
    return Agent(
        ID=agent_id, lkb=lkb, methods=methods, operators=operators,
        trigger_func=trigger_fn, comm_module=comm,
        objective=OBJECTIVES[agent_id],
    )


def _wire(crew, subscriptions):
    for agent_id, watch_var in subscriptions:
        crew.agents[agent_id].observer.subscribe(watch_var)
    for agent in crew.agents.values():
        agent.crew = crew
    return crew


# ─────────────────────────────────────────────────────────────────────────────
# CREW BUILDERS — one per workflow
# ─────────────────────────────────────────────────────────────────────────────

def build_crew_wf1(gk, mid, state):
    crew = AgentCrew()
    wf1_seller_state = {**state, "category_available": False}
    crew.add_agent(_build_agent("BUYER_AGENT",  BUYER_METHODS,      BUYER_OPS,       buyer_trigger,  gk, mid, state))
    crew.add_agent(_build_agent("SELLER_AGENT", SELLER_METHODS,     SELLER_OPS,      noop_trigger,   gk, mid, wf1_seller_state))
    return _wire(crew, [("BUYER_AGENT", "product_id")])
 
 
def build_crew_wf2(gk, mid, state):
    crew = AgentCrew()
    wf2_seller_state = {**state, "category_available": True}
    crew.add_agent(_build_agent("SELLER_AGENT",   SELLER_METHODS,      SELLER_OPS,      seller_trigger, gk, mid, wf2_seller_state))
    crew.add_agent(_build_agent("CATEGORY_AGENT", CATEGORY_METHODS,    CATEGORY_OPS,    noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("PRICING_AGENT",  PRICING_METHODS,     PRICING_OPS,     noop_trigger,   gk, mid, state))
    return _wire(crew, [("SELLER_AGENT", "offered_price")])
 
 
def build_crew_wf3(gk, mid, state):
    crew = AgentCrew()
    agent_state = {k: v for k, v in state.items() if k != "stock_count_override"}
    crew.add_agent(_build_agent("PRICING_AGENT",   PRICING_METHODS,       PRICING_OPS,       pricing_trigger,  gk, mid, state))
    crew.add_agent(_build_agent("INVENTORY_AGENT", INVENTORY_METHODS,     INVENTORY_OPS,     noop_trigger,     gk, mid, state))
    crew.add_agent(_build_agent("LOGISTICS_AGENT", LOGISTICS_METHODS,     LOGISTICS_OPS,     noop_trigger,     gk, mid, state))
    return _wire(crew, [("PRICING_AGENT", "category_floor")])
 
 
def build_crew_wf4(gk, mid, state):
    crew = AgentCrew()
    crew.add_agent(_build_agent("LOGISTICS_AGENT",  LOGISTICS_METHODS,  LOGISTICS_OPS,  logistics_trigger, gk, mid, state))
    crew.add_agent(_build_agent("PAYMENT_AGENT",    PAYMENT_METHODS,    PAYMENT_OPS,    noop_trigger,      gk, mid, state))
    crew.add_agent(_build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, COMPLIANCE_OPS, noop_trigger,      gk, mid, state))
    return _wire(crew, [("LOGISTICS_AGENT", "stock_reserved")])
 
 
def build_crew_wf5(gk, mid, state):
    crew = AgentCrew()
    crew.add_agent(_build_agent("SELLER_AGENT",     SELLER_METHODS,     SELLER_OPS,     seller_trigger, gk, mid, state))
    crew.add_agent(_build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, COMPLIANCE_OPS, noop_trigger,   gk, mid, state))
    return _wire(crew, [("SELLER_AGENT", "offered_price")])
 
 
def build_crew_wf6(gk, mid, state):
    crew = AgentCrew()
    crew.add_agent(_build_agent("BUYER_AGENT",      BUYER_METHODS,      BUYER_OPS,      buyer_trigger,  gk, mid, state))
    crew.add_agent(_build_agent("SELLER_AGENT",     SELLER_METHODS,     SELLER_OPS,     noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("CATEGORY_AGENT",   CATEGORY_METHODS,   CATEGORY_OPS,   noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("PRICING_AGENT",    PRICING_METHODS,    PRICING_OPS,    noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("INVENTORY_AGENT",  INVENTORY_METHODS,  INVENTORY_OPS,  noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("LOGISTICS_AGENT",  LOGISTICS_METHODS,  LOGISTICS_OPS,  noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("PAYMENT_AGENT",    PAYMENT_METHODS,    PAYMENT_OPS,    noop_trigger,   gk, mid, state))
    crew.add_agent(_build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, COMPLIANCE_OPS, noop_trigger,   gk, mid, state))
    return _wire(crew, [("BUYER_AGENT", "product_id")])
 
 
CREW_BUILDERS = {
    "WF-1": build_crew_wf1, "WF-2": build_crew_wf2,
    "WF-3": build_crew_wf3, "WF-4": build_crew_wf4,
    "WF-5": build_crew_wf5, "WF-6a": build_crew_wf6, "WF-6b": build_crew_wf6,
}



def _get_trigger(workflow_id, state):
    if workflow_id == "WF-1":
        return "BUYER_AGENT",    "product_id",    state.get("product_id", 1)
    if workflow_id == "WF-2":
        return "SELLER_AGENT",   "offered_price", state.get("offered_price",
                    round(100.0 * state.get("offer_pct", 0.82), 2))
    if workflow_id == "WF-3":
        return "PRICING_AGENT",  "category_floor", state.get("category_floor", 90.0)
    if workflow_id == "WF-4":
        return "LOGISTICS_AGENT","stock_reserved",  True
    if workflow_id == "WF-5":
        return "SELLER_AGENT",   "offered_price",   state.get("offered_price",
                    round(100.0 * state.get("offer_pct", 0.97), 2))
    return "BUYER_AGENT", "product_id", state.get("product_id", 1)


# ─────────────────────────────────────────────────────────────────────────────
# VARIANT DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def _wf1_variants():
    return {f"V{i+1}": {"offer_pct": p, "product_id": 1}
            for i, p in enumerate([0.40,0.55,0.69,0.75,0.82,0.88,0.95,0.97])}

def _wf2_variants():
    pressures = [-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30, 0.50]
    out = {}
    for i, p in enumerate(pressures):
        floor   = 90.0
        offered = round(floor * (1 + p), 2)
        out[f"V{i+1}"] = {
            "product_id":    1,
            "list_price":    100.0,    
            "offer_pct": round(offered/ 100.0, 4),
            "offered_price": offered,   
            "agreed_price":  offered,   
            "category_floor": floor,
        }
    return out

def _wf3_variants():
    return {f"V{i+1}": {"product_id": 1, "stock_count_override": s, "quantity": q,
                         "buyer_country": "LK", "weight_kg": 1.0, "category_floor": 90.0}
            for i,(s,q) in enumerate([(0,1),(1,5),(3,5),(5,5),(10,1),(50,10),(99,1),(99,50)])}

def _wf4_variants():
    methods = ["VISA","MASTERCARD","PAYPAL","AMEX","CRYPTO","BITCOIN","BARTER",None]
    return {f"V{i+1}": {"buyer_payment_method": m, "buyer_currency": "USD",
                         "buyer_country": "LK", "agreed_price": 95.0,
                         "product_id": 1, "stock_reserved": True,
                         "dispatch_status": "CONFIRMED"}
            for i,m in enumerate(methods)}

def _wf5_variants():
    countries = ["LK","US","GB","DE","SG","RU","IR","KP"]
    return {f"V{i+1}": {"buyer_country": c, "offer_pct": 0.97,
                         "product_id": 1, "offered_price": 97.0, "compliance_direct": True}
            for i,c in enumerate(countries)}

def _wf6a_variants():
    return {f"V{i+1}": {"offer_pct": p, "product_id": 1, "quantity": 1,
                         "buyer_country": "LK", "buyer_currency": "USD",
                         "buyer_payment_method": "VISA", "weight_kg": 1.0}
            for i,p in enumerate([0.40,0.55,0.69,0.82,0.88,0.95,0.97,0.99])}

def _wf6b_variants():
    base = {"offer_pct": 0.97, "product_id": 1, "quantity": 1,
            "buyer_country": "LK", "buyer_currency": "USD",
            "buyer_payment_method": "VISA", "weight_kg": 1.0}
    return {
        "V1": dict(base),
        "V2": {**base, "category_floor_pct": 1.50},
        "V3": {**base, "stock_count_override": 0},
        "V4": {**base, "stock_count_override": 1, "quantity": 5},
        "V5": {**base, "buyer_payment_method": "CRYPTO"},
        "V6": {**base, "buyer_country": "RU"},
        "V7": {**base, "buyer_address": None},
        "V8": {**base, "stock_count_override": 1, "quantity": 5,
               "buyer_payment_method": "VISA"},
    }

VARIANT_BUILDERS = {
    "WF-1": _wf1_variants, "WF-2": _wf2_variants,
    "WF-3": _wf3_variants, "WF-4": _wf4_variants,
    "WF-5": _wf5_variants, "WF-6a": _wf6a_variants, "WF-6b": _wf6b_variants,
}


# ─────────────────────────────────────────────────────────────────────────────
# METRICS EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_graph_metrics():
    graph_json = global_trace.get_graph_json()
    nodes = graph_json.get("nodes", [])
    edges = graph_json.get("edges", [])
    G = nx.DiGraph()
    for n in nodes: G.add_node(n["data"]["id"])
    for e in edges: G.add_edge(e["data"]["source"], e["data"]["target"])
    return {
        "graph_nodes": len(nodes),
        "graph_edges": len(edges),
        "is_acyclic":  nx.is_directed_acyclic_graph(G),
        "node_labels": [n["data"]["label"] for n in nodes],
    }


def extract_comm_rounds(crew):
    return sum(c for a in crew.agents.values()
               for c in a.comm_module.negotation_count.values())


async def infer_stop_reason_with_llm(logs, graph_json, workflow_id, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    # Format logs into readable text
    log_text = "\n".join(
        f"[{l.get('agent','?')}] {l.get('text','')}"
        for l in logs
    ) if logs and isinstance(logs[0], dict) else "\n".join(str(l) for l in logs)

    node_labels = [n["data"]["label"] for n in graph_json.get("nodes", [])]

    prompt = f"""You are analyzing the execution trace of an HTN multi-agent e-commerce workflow.

Workflow: {workflow_id}
Execution nodes (in order): {node_labels}

Execution logs:
{log_text[:6000]}

Based on the above, identify the terminal business condition that ended this workflow.
Respond with ONLY one of these exact strings — nothing else:
- COMPLETED (if the workflow ran to full completion with no business halt, but check the logs for any REJECTION happens.)
- If any rejection happen included in the logs (State that rejection and why its happened)
- REJECT at SELLER (offer below absolute floor)
- COUNTER_NOT_RESOLVED at SELLER (offer in counter range, no resolution)
- Only return BLOCK_BELOW_FLOOR at CATEGORY if logs show CATEGORY_AGENT explicitly blocked
- Only return OUT_OF_STOCK at INVENTORY if logs show inventory_verdict=OUT_OF_STOCK
- Only return PARTIAL_STOCK at INVENTORY if logs show inventory_verdict=PARTIAL_STOCK  
- If INVENTORY_AGENT decided COUNTER or REJECT, return the most specific matching option
- If you detect REJECTED due to invalid payment give the output as 'REJECTED due to Invalid Payment' (invalid payment method)
- TRADE_RESTRICTED at COMPLIANCE (sanctioned country)
- ERROR (if an unexpected error occurred. This should include about the error in 2 lines)

Return ONLY the matching string."""

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.messages.create(
                model      = "claude-sonnet-4-6",
                max_tokens = 50,
                messages   = [{"role": "user", "content": prompt}]
            )
        )
        result = response.content[0].text.strip()
        return result
    except Exception as e:
        return f"LLM_INFERENCE_ERROR: {e}"


def infer_stop_reason_from_lkb(crew, workflow_id):

    logs = global_trace.get_all_logs()
    for log in reversed(logs):
        msg = log.get("text", "") if isinstance(log, dict) else str(log)
        if "OUT_OF_STOCK" in msg:           return "OUT_OF_STOCK at INVENTORY"
        if "PARTIAL_STOCK" in msg:          return "PARTIAL_STOCK at INVENTORY"
        if "BLOCK_BELOW_FLOOR" in msg:      return "BLOCK_BELOW_FLOOR at CATEGORY"
        if "payment_valid.*False" in msg or "invalid payment" in msg.lower():
            return "REJECTED at PAYMENT: invalid payment method"
        if "trade_cleared.*False" in msg or "sanctioned" in msg.lower():
            return "TRADE_RESTRICTED at COMPLIANCE"
        if "seller_decision.*REJECT" in msg: return "REJECT at SELLER"
        if "seller_decision.*COUNTER" in msg and workflow_id in ("WF-1","WF-6a","WF-6b"):
            return "COUNTER_NOT_RESOLVED at SELLER"
    for agent_id, agent in crew.agents.items():
        lkb = agent.lkb.get_all()
        
        if agent_id == "INVENTORY_AGENT":
            v = lkb.get("inventory_verdict")
            print(f"[DEBUG] {v}")
            if v == "OUT_OF_STOCK":   return "OUT_OF_STOCK at INVENTORY"
            if v == "PARTIAL_STOCK":  return "PARTIAL_STOCK at INVENTORY"
        if agent_id == "CATEGORY_AGENT":
            if lkb.get("category_verdict") == "BLOCK_BELOW_FLOOR":
                return "BLOCK_BELOW_FLOOR at CATEGORY"
        if agent_id == "PAYMENT_AGENT":
            if lkb.get("payment_valid") is False:
                return "REJECTED at PAYMENT: invalid payment method"
            # Phase 1 pre-rejection fallback — check payment method directly
            method = lkb.get("buyer_payment_method")
            if method in ("CRYPTO", "BITCOIN", "BARTER", None):
                return "REJECTED at PAYMENT: invalid payment method"
        if agent_id == "SELLER_AGENT":
            if lkb.get("seller_decision") == "REJECT":
                return "REJECT at SELLER: offer below absolute floor"
            if lkb.get("seller_decision") == "COUNTER":
                return "COUNTER_NOT_RESOLVED at SELLER"
        if agent_id == "COMPLIANCE_AGENT":
            if lkb.get("trade_cleared") is False:
                return "TRADE_RESTRICTED at COMPLIANCE"
    return None

# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

async def run_variant_async(workflow_id, variant_id, gemini_key, model_id, anthropic_key):
    
    variants = VARIANT_BUILDERS[workflow_id]()
    if variant_id not in variants:
        raise ValueError(f"Unknown variant {variant_id} for {workflow_id}")
    import copy
    state = copy.deepcopy(variants[variant_id])
    global_trace.clear_all()
    crew  = CREW_BUILDERS[workflow_id](gemini_key, model_id, state)

    agent_id, var_name, trigger_val = _get_trigger(workflow_id, state)
    agent = crew.agents[agent_id]

    # Pre-seat all state values into triggering agent's LKB
    for k, v in state.items():
        agent.lkb.update_param(k, v)

    t0 = time.time()
    print(f"[DEBUG] Crew agents: {list(crew.agents.keys())}")
    print(f"[DEBUG] Triggering {agent_id} with {var_name}={trigger_val}")
    try:
        await agent.observer.on_update_received(var_name, trigger_val)
    except Exception as e:
        import traceback
        traceback.print_exc()  # force full traceback
        print(f"[DEBUG] Exception type: {type(e).__name__}")
        print(f"[DEBUG] Exception: {e}")
        tb.print_exc()
        return {"workflow_id": workflow_id, "variant_id": variant_id,
                "error": str(e), "stop_reason": f"EXCEPTION: {e}",
                "graph_nodes": 0, "graph_edges": 0, "is_acyclic": False,
                "comm_total_messages": 0, "elapsed_sec": time.time()-t0}
    elapsed = time.time() - t0

    graph_stats = extract_graph_metrics()
    comm        = extract_comm_rounds(crew)
    logs = global_trace.get_all_logs()
    graph = global_trace.get_graph_json()
    stop_reason = infer_stop_reason_from_lkb(crew, workflow_id)
    if stop_reason is None:
        stop_reason = await infer_stop_reason_with_llm(logs, graph, workflow_id, anthropic_key)

    return {
        "workflow_id":         workflow_id,
        "variant_id":          variant_id,
        "input":               state,
        "stop_reason":         stop_reason,
        "completed":           stop_reason is None,
        "graph_nodes":         graph_stats["graph_nodes"],
        "graph_edges":         graph_stats["graph_edges"],
        "is_acyclic":          graph_stats["is_acyclic"],
        "node_labels":         graph_stats["node_labels"],
        "comm_total_messages": comm,
        "elapsed_sec":         elapsed,
        "lkb_states": {
            aid: {k: v for k, v in a.lkb.get_all().items() if not k.startswith("_")}
            for aid, a in crew.agents.items()
        },
    }


def run_variant(workflow_id, variant_id, gemini_key, model_id, anthropic_key):
    return asyncio.run(run_variant_async(workflow_id, variant_id, gemini_key, model_id, anthropic_key))


async def run_all_async(gemini_key, model_id):
    results = []
    for wf_id, vb in VARIANT_BUILDERS.items():
        for vid in vb().keys():
            print(f"  {wf_id} {vid} ...", flush=True)
            try:
                r = await run_variant_async(wf_id, vid, gemini_key, model_id)
            except Exception as e:
                r = {"workflow_id": wf_id, "variant_id": vid, "error": str(e)}
            results.append(r)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HTN workflow evaluation (real framework)")
    parser.add_argument("--workflow", choices=list(CREW_BUILDERS.keys()),
                        default=None, help="Run one workflow only")
    parser.add_argument("--variant", default=None,
                        help="Run one specific variant (e.g. V5). Omit to run all 8.")
    parser.add_argument("--all",    action="store_true",
                        help="Run all 7 workflows x 8 variants = 56 cases")
    parser.add_argument("--htn-runs", type=int, default=1,
                        help="Repetitions per variant for reliability (default 1)")
    parser.add_argument("--output", default=None,
                        help="Save results to this JSON file")
    args = parser.parse_args()

    gemini_key = os.getenv("GEMINI_API_KEY")
    model_id   = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not gemini_key:
        print("ERROR: GEMINI_API_KEY not set"); return

    # ── Run all 56 variants ───────────────────────────────────────────────────
    if args.all:
        results = asyncio.run(run_all_async(gemini_key, model_id))
        for r in results:
            status = r.get("stop_reason") or r.get("error") or "COMPLETED"
            print(f"{r['workflow_id']:<6} {r['variant_id']:<4} "
                  f"nodes={r.get('graph_nodes','?'):<4} "
                  f"comm={r.get('comm_total_messages','?'):<4} "
                  f"acyclic={str(r.get('is_acyclic','?')):<6} -> {status}")
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nWritten -> {args.output}")
        return

    # ── Run one workflow ──────────────────────────────────────────────────────
    if not args.workflow:
        parser.error("Specify --workflow WF-X, or use --all")

    variants = VARIANT_BUILDERS[args.workflow]()
    vids     = [args.variant] if args.variant else list(variants.keys())

    results = []
    for vid in vids:
        # Run htn_runs repetitions per variant
        for rep in range(args.htn_runs):
            rep_label = f" (rep {rep+1}/{args.htn_runs})" if args.htn_runs > 1 else ""
            print(f"▶ {args.workflow} {vid}{rep_label} ...", flush=True)
            r = run_variant(args.workflow, vid, gemini_key, model_id, anthropic_key)
            results.append(r)
            print(f"   stop   : {r.get('stop_reason') or 'COMPLETED'}")
            print(f"   graph  : {r.get('graph_nodes')} nodes / "
                  f"{r.get('graph_edges')} edges  acyclic={r.get('is_acyclic')}")
            print(f"   comm   : {r.get('comm_total_messages')}")
            print(f"   elapsed: {r.get('elapsed_sec', 0):.3f}s")
            if r.get("error"):
                print(f"   ERROR  : {r['error']}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nWritten -> {args.output}")

if __name__ == "__main__":
    main()