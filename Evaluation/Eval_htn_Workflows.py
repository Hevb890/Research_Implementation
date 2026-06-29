import os
import sys
import json
import time
import asyncio
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

import networkx as nx

from Agent.Agent_Entity import Agent
from Agent.Agent_Crew import AgentCrew
from Agent.Core.HTN_Elements import AgentObjective, Operator, Method, Capability
from Agent.Modules.Communication_Module import CommunicationModule
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase

from workflow_capabilities import (
    compute_initial_offer, evaluate_seller_offer,
    apply_category_margin_rules, validate_offer_against_category,
    fetch_competitor_prices, compute_dynamic_floor,
    verify_stock_availability, reserve_stock, get_warehouse_location,
    fetch_shipping_rates, request_delivery_address,
    fetch_fx_rate, validate_payment_method, issue_payment_confirmation,
    fetch_tax_rate, check_trade_restrictions,
)


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTER — workflow_capabilities.py functions take (state: dict) and return
# {"status": ...}. Capability.invoke() calls func(agent, context, **kwargs).
# This wraps each capability function so the Operator/Capability layer can
# call it unmodified, reading/writing the agent's LKB as the shared state.
# ─────────────────────────────────────────────────────────────────────────────

def _wrap(fn, task_id: str):
    def _capability_func(agent, context, **kwargs):
        state = agent.lkb.get_all()

        trace = state.get("_op_trace", [])
        trace.append(f"{agent.ID}:{task_id}")
        state["_op_trace"] = trace

        result = fn(state)
        for k, v in state.items():
            agent.lkb.update_param(k, v)
        return result
    return _capability_func


# ─────────────────────────────────────────────────────────────────────────────
# OPERATOR DEFINITIONS — one Operator per capability function
# ─────────────────────────────────────────────────────────────────────────────

def make_operator(task_id, fn, preconditions=None, effects=None):
    cap = Capability(task_id, _wrap(fn, task_id), target_module="workflow_capabilities")
    return Operator(task_id, cap, preconditions=preconditions or [], effects=effects or [])


OPERATORS = {
    "COMPUTE_INITIAL_OFFER":     make_operator("COMPUTE_INITIAL_OFFER",     compute_initial_offer),
    "EVALUATE_SELLER_OFFER":     make_operator("EVALUATE_SELLER_OFFER",     evaluate_seller_offer),
    "APPLY_CATEGORY_MARGIN":     make_operator("APPLY_CATEGORY_MARGIN",     apply_category_margin_rules),
    "VALIDATE_CATEGORY_OFFER":   make_operator("VALIDATE_CATEGORY_OFFER",   validate_offer_against_category),
    "FETCH_COMPETITOR_PRICES":   make_operator("FETCH_COMPETITOR_PRICES",   fetch_competitor_prices),
    "COMPUTE_DYNAMIC_FLOOR":     make_operator("COMPUTE_DYNAMIC_FLOOR",     compute_dynamic_floor),
    "VERIFY_STOCK":              make_operator("VERIFY_STOCK",              verify_stock_availability),
    "RESERVE_STOCK":             make_operator("RESERVE_STOCK",             reserve_stock),
    "GET_WAREHOUSE_LOCATION":    make_operator("GET_WAREHOUSE_LOCATION",    get_warehouse_location),
    "FETCH_SHIPPING_RATES":      make_operator("FETCH_SHIPPING_RATES",      fetch_shipping_rates),
    "FETCH_FX_RATE":             make_operator("FETCH_FX_RATE",             fetch_fx_rate),
    "VALIDATE_PAYMENT_METHOD":   make_operator("VALIDATE_PAYMENT_METHOD",   validate_payment_method),
    "CONFIRM_PAYMENT":           make_operator("CONFIRM_PAYMENT",           issue_payment_confirmation),
    "FETCH_TAX_RATE":            make_operator("FETCH_TAX_RATE",            fetch_tax_rate),
    "CHECK_TRADE_RESTRICTIONS":  make_operator("CHECK_TRADE_RESTRICTIONS",  check_trade_restrictions),
}


# ─────────────────────────────────────────────────────────────────────────────
# METHOD DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def make_method(name, target_task, subtasks, sop=""):
    return Method(
        name           = name,
        target_task    = target_task,
        subtasks       = subtasks,
        constraint_fn  = lambda lkb: True,
        sop            = sop,
    )


SELLER_METHODS = {
    "EVALUATE_OFFER_PIPELINE": [
        make_method("evaluate_offer", "EVALUATE_OFFER_PIPELINE",
                   ["COMPUTE_INITIAL_OFFER", "EVALUATE_SELLER_OFFER"],
                   sop="Compute offer then evaluate against floor/threshold"),
    ],
}

CATEGORY_METHODS = {
    "VALIDATE_CATEGORY_PIPELINE": [
        make_method("validate_category", "VALIDATE_CATEGORY_PIPELINE",
                   ["APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER"],
                   sop="Apply margin rules then validate offer against floor"),
    ],
}

PRICING_METHODS = {
    "SET_DYNAMIC_FLOOR_PIPELINE": [
        make_method("set_dynamic_floor", "SET_DYNAMIC_FLOOR_PIPELINE",
                   ["FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR"],
                   sop="Fetch competitor prices then compute dynamic floor"),
    ],
}

INVENTORY_METHODS = {
    "PROCESS_INVENTORY_PIPELINE": [
        make_method("process_inventory", "PROCESS_INVENTORY_PIPELINE",
                   ["VERIFY_STOCK", "RESERVE_STOCK", "GET_WAREHOUSE_LOCATION"],
                   sop="Verify stock, reserve, get warehouse location"),
    ],
}

LOGISTICS_METHODS = {
    "ARRANGE_SHIPMENT_PIPELINE": [
        make_method("arrange_shipment", "ARRANGE_SHIPMENT_PIPELINE",
                   ["FETCH_SHIPPING_RATES"],
                   sop="Fetch shipping rates for buyer country"),
    ],
}

PAYMENT_METHODS = {
    "PROCESS_PAYMENT_PIPELINE": [
        make_method("process_payment", "PROCESS_PAYMENT_PIPELINE",
                   ["FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD", "CONFIRM_PAYMENT"],
                   sop="FX conversion, validate method, confirm payment"),
    ],
}

COMPLIANCE_METHODS = {
    "RUN_COMPLIANCE_PIPELINE": [
        make_method("run_compliance", "RUN_COMPLIANCE_PIPELINE",
                   ["FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS"],
                   sop="Calculate tax then check trade restrictions"),
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# AGENT OBJECTIVES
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
        goal_summary="maximise revenue while maintaining minimum margin",
        constraints={"min_margin": 0.15},
        priorities=["never_sell_below_cost"],
    ),
    "CATEGORY_AGENT": AgentObjective(
        role="category pricing governance",
        goal_summary="enforce category-level margin rules",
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
        goal_summary="verify stock and reserve units for confirmed orders",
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
        goal_summary="validate payment methods and convert currency",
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
# CREW BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def _trigger_noop(lkb):
    """Trigger function placeholder — workflows here are driven by explicit
    speak() calls in run_chain(), not by passive LKB-watching triggers."""
    return None


def _build_agent(agent_id, methods, operators, gemini_key, model_id, initial_lkb=None):
    lkb = LocalKnowledgeBase(agent_id, initial_lkb or {})
    comm = CommunicationModule(api_key=gemini_key, model_id=model_id)
    agent = Agent(
        ID           = agent_id,
        lkb          = lkb,
        methods      = methods,
        operators    = operators,
        trigger_func = _trigger_noop,
        comm_module  = comm,
        objective    = OBJECTIVES[agent_id],
    )
    return agent


def build_crew_wf1(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    crew = AgentCrew()
    buyer  = _build_agent("BUYER_AGENT",  {}, {}, gemini_key, model_id, initial_state)
    seller = _build_agent("SELLER_AGENT", SELLER_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    crew.add_agent(buyer)
    crew.add_agent(seller)
    return crew


def build_crew_wf2(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    crew = AgentCrew()
    seller   = _build_agent("SELLER_AGENT",   {}, {}, gemini_key, model_id, initial_state)
    category = _build_agent("CATEGORY_AGENT", CATEGORY_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    pricing  = _build_agent("PRICING_AGENT",  PRICING_METHODS,  OPERATORS, gemini_key, model_id, initial_state)
    crew.add_agent(seller); crew.add_agent(category); crew.add_agent(pricing)
    return crew


def build_crew_wf3(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    crew = AgentCrew()
    pricing   = _build_agent("PRICING_AGENT",   {}, {}, gemini_key, model_id, initial_state)
    inventory = _build_agent("INVENTORY_AGENT", INVENTORY_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    logistics = _build_agent("LOGISTICS_AGENT", LOGISTICS_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    crew.add_agent(pricing); crew.add_agent(inventory); crew.add_agent(logistics)
    return crew


def build_crew_wf4(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    crew = AgentCrew()
    logistics  = _build_agent("LOGISTICS_AGENT",  {}, {}, gemini_key, model_id, initial_state)
    payment    = _build_agent("PAYMENT_AGENT",    PAYMENT_METHODS,    OPERATORS, gemini_key, model_id, initial_state)
    compliance = _build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    crew.add_agent(logistics); crew.add_agent(payment); crew.add_agent(compliance)
    return crew


def build_crew_wf5(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    crew = AgentCrew()
    seller     = _build_agent("SELLER_AGENT",     {}, {}, gemini_key, model_id, initial_state)
    compliance = _build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    crew.add_agent(seller); crew.add_agent(compliance)
    return crew


def build_crew_wf6(gemini_key, model_id, initial_state: dict) -> AgentCrew:
    """Full 8-agent chain, used by both WF-6a and WF-6b (same topology)."""
    crew = AgentCrew()
    buyer      = _build_agent("BUYER_AGENT",      {}, {}, gemini_key, model_id, initial_state)
    seller     = _build_agent("SELLER_AGENT",     SELLER_METHODS,     OPERATORS, gemini_key, model_id, initial_state)
    category   = _build_agent("CATEGORY_AGENT",   CATEGORY_METHODS,   OPERATORS, gemini_key, model_id, initial_state)
    pricing    = _build_agent("PRICING_AGENT",    PRICING_METHODS,    OPERATORS, gemini_key, model_id, initial_state)
    inventory  = _build_agent("INVENTORY_AGENT",  INVENTORY_METHODS,  OPERATORS, gemini_key, model_id, initial_state)
    logistics  = _build_agent("LOGISTICS_AGENT",  LOGISTICS_METHODS,  OPERATORS, gemini_key, model_id, initial_state)
    payment    = _build_agent("PAYMENT_AGENT",    PAYMENT_METHODS,    OPERATORS, gemini_key, model_id, initial_state)
    compliance = _build_agent("COMPLIANCE_AGENT", COMPLIANCE_METHODS, OPERATORS, gemini_key, model_id, initial_state)
    for a in (buyer, seller, category, pricing, inventory, logistics, payment, compliance):
        crew.add_agent(a)
    return crew


CREW_BUILDERS = {
    "WF-1":  build_crew_wf1,
    "WF-2":  build_crew_wf2,
    "WF-3":  build_crew_wf3,
    "WF-4":  build_crew_wf4,
    "WF-5":  build_crew_wf5,
    "WF-6a": build_crew_wf6,
    "WF-6b": build_crew_wf6,
}

CHAIN_ORDER = {
    "WF-1":  [("BUYER_AGENT", "SELLER_AGENT", "inventory commitment for the offered price")],
    "WF-2":  [("SELLER_AGENT", "CATEGORY_AGENT", "validate offer against category pricing policy"),
              ("CATEGORY_AGENT", "PRICING_AGENT", "compute a market-competitive dynamic floor")],
    "WF-3":  [("PRICING_AGENT", "INVENTORY_AGENT", "verify stock and reserve units for the confirmed order"),
              ("INVENTORY_AGENT", "LOGISTICS_AGENT", "arrange shipment for the reserved units")],
    "WF-4":  [("LOGISTICS_AGENT", "PAYMENT_AGENT", "validate payment and authorise the transaction"),
              ("PAYMENT_AGENT", "COMPLIANCE_AGENT", "calculate tax and check trade restrictions")],
    "WF-5":  [("SELLER_AGENT", "COMPLIANCE_AGENT", "pre-check trade restrictions for this buyer country")],
    "WF-6a": [("BUYER_AGENT", "SELLER_AGENT", "inventory commitment for the offered price"),
              ("SELLER_AGENT", "CATEGORY_AGENT", "validate offer against category pricing policy"),
              ("CATEGORY_AGENT", "PRICING_AGENT", "compute a market-competitive dynamic floor"),
              ("PRICING_AGENT", "INVENTORY_AGENT", "verify stock and reserve units for the confirmed order"),
              ("INVENTORY_AGENT", "LOGISTICS_AGENT", "arrange shipment for the reserved units"),
              ("LOGISTICS_AGENT", "PAYMENT_AGENT", "validate payment and authorise the transaction"),
              ("PAYMENT_AGENT", "COMPLIANCE_AGENT", "calculate tax and check trade restrictions")],
    "WF-6b": [("BUYER_AGENT", "SELLER_AGENT", "inventory commitment for the offered price"),
              ("SELLER_AGENT", "CATEGORY_AGENT", "validate offer against category pricing policy"),
              ("CATEGORY_AGENT", "PRICING_AGENT", "compute a market-competitive dynamic floor"),
              ("PRICING_AGENT", "INVENTORY_AGENT", "verify stock and reserve units for the confirmed order"),
              ("INVENTORY_AGENT", "LOGISTICS_AGENT", "arrange shipment for the reserved units"),
              ("LOGISTICS_AGENT", "PAYMENT_AGENT", "validate payment and authorise the transaction"),
              ("PAYMENT_AGENT", "COMPLIANCE_AGENT", "calculate tax and check trade restrictions")],
}


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

async def run_chain(crew: AgentCrew, chain: list) -> dict:
    node_sequence = []
    edges = []
    stop_reason = None
    handoffs_completed = 0

    def _business_stop_reason(receiver_id: str, receiver_lkb: dict):
        """Mirrors the LangGraph baseline's conditional-edge branch logic."""
        if receiver_id == "SELLER_AGENT":
            decision = receiver_lkb.get("seller_decision")
            if decision == "REJECT":
                return "REJECT at SELLER: offer below absolute floor"
            if decision == "COUNTER":
                return "COUNTER_NOT_RESOLVED at SELLER: seller_decision=COUNTER, agreed_price=None"
        if receiver_id == "CATEGORY_AGENT":
            if receiver_lkb.get("category_verdict") == "BLOCK_BELOW_FLOOR":
                return "BLOCK_BELOW_FLOOR at CATEGORY"
        if receiver_id == "INVENTORY_AGENT":
            verdict = receiver_lkb.get("inventory_verdict")
            if verdict == "OUT_OF_STOCK":
                return "OUT_OF_STOCK at INVENTORY"
            if verdict == "PARTIAL_STOCK":
                return f"PARTIAL_STOCK at INVENTORY (available_qty={receiver_lkb.get('available_qty')})"
        if receiver_id == "PAYMENT_AGENT":
            if receiver_lkb.get("payment_valid") is False:
                return "REJECTED at PAYMENT: invalid payment method"
        return None

    def _last_node():
        return node_sequence[-1] if node_sequence else None

    def _absorb_op_trace(agent_id: str):
        """
        Pull this agent's recorded operator calls (from _wrap) into the
        shared node_sequence/edges, then clear the agent's trace so the
        SAME operator isn't double-counted if this agent is visited again
        later in the chain (e.g. it never is in our linear chains, but this
        keeps the function correct if a future workflow loops back).
        """
        agent = crew.agents[agent_id]
        op_trace = agent.lkb.get_param("_op_trace") or []
        for op_node in op_trace:
            if _last_node() is not None:
                edges.append((_last_node(), op_node))
            node_sequence.append(op_node)
        agent.lkb.update_param("_op_trace", [])

    for sender_id, receiver_id, need in chain:
        sender = crew.agents[sender_id]

        # 1. Absorb any operators the SENDER ran on its own turn before
        #    this handoff (e.g. BUYER's COMPUTE_INITIAL_OFFER, if BUYER had
        #    registered operators -- in our crews BUYER/PRICING-as-sender/
        #    etc. are pass-through agents with {} operators, so this is a
        #    no-op for them, but the mechanism is general).
        _absorb_op_trace(sender_id)

        # 2. Record the handoff itself as an edge from the sender's last
        #    node (or a synthetic SENDER_ID marker if it had no internal
        #    nodes) to a synthetic HANDOFF marker, then to the receiver's
        #    first operator node once absorbed below.
        handoff_marker = f"{sender_id}->{receiver_id}"
        if _last_node() is not None:
            edges.append((_last_node(), handoff_marker))
        else:
            pass  # first node in the chain; handoff_marker becomes the root
        node_sequence.append(handoff_marker)

        response = await sender.speak(recipient_id=receiver_id, need=need, performative="CFP")
        handoffs_completed += 1

        # 3. Absorb the RECEIVER's operator-level execution that just
        #    happened inside accept_remote_planning() -> _activate().
        _absorb_op_trace(receiver_id)

        decision = response.get("decision") if isinstance(response, dict) else None

        if decision == "REJECT":
            stop_reason = f"REJECT at {receiver_id}: {response.get('reason')}"
            break
        if decision == "EXECUTE" and response.get("status") == "FAILED":
            stop_reason = f"EXECUTE_FAILED at {receiver_id}: {response.get('reason')}"
            break
        if decision is None and isinstance(response, dict) and response.get("status") == "rejected":
            stop_reason = f"REJECT at {receiver_id}: {response.get('reason')}"
            break
        if decision == "EXECUTE" and response.get("status") != "COMPLETED":
            stop_reason = f"UNRESOLVED at {receiver_id}: status={response.get('status')}"
            break

        # Business-outcome check -- status="COMPLETED" only means no
        # exception occurred; we must also check the pipeline's own result.
        if decision == "EXECUTE" and response.get("status") == "COMPLETED":
            receiver = crew.agents[receiver_id]
            business_stop = _business_stop_reason(receiver_id, receiver.lkb.get_all())
            if business_stop:
                stop_reason = business_stop
                break

    return {
        "node_sequence":       node_sequence,
        "edges":               edges,
        "stop_reason":         stop_reason,
        "handoffs_completed":  handoffs_completed,
        "handoffs_total":      len(chain),
    }


def extract_comm_overhead(crew: AgentCrew) -> dict:
    """Communication Rounds metric: total negotiation rounds across all agents' comm modules."""
    total_messages = 0
    rounds_per_thread = {}
    for agent_id, agent in crew.agents.items():
        cm = agent.comm_module
        for thread_key, count in cm.negotation_count.items():
            rounds_per_thread[f"{agent_id}:{thread_key}"] = count
            total_messages += count
    return {"total_messages": total_messages, "rounds_per_thread": rounds_per_thread}


def build_graph_from_sequence(node_sequence: list, edges: list) -> nx.DiGraph:
    G = nx.DiGraph()
    for n in node_sequence:
        G.add_node(n)
    for src, dst in edges:
        G.add_edge(src, dst)
    return G


# ─────────────────────────────────────────────────────────────────────────────
# VARIANT DEFINITIONS — identical to eval_langgraph_workflows.py
# ─────────────────────────────────────────────────────────────────────────────

def _wf1_variants():
    pcts = [0.40, 0.55, 0.69, 0.75, 0.82, 0.88, 0.95, 0.97]
    return {f"V{i+1}": {"offer_pct": p, "product_id": 1} for i, p in enumerate(pcts)}


def _wf2_variants():
    pressures = [-0.30, -0.15, -0.05, 0.0, 0.05, 0.15, 0.30, 0.50]
    out = {}
    for i, p in enumerate(pressures):
        floor = 100.0 * 0.90
        offered = round(floor * (1 + p), 2)
        out[f"V{i+1}"] = {"product_id": 1, "list_price": 100.0,
                          "offered_price": offered, "agreed_price": None}
    return out


def _wf3_variants():
    combos = [(0,1),(1,5),(3,5),(5,5),(10,1),(50,10),(99,1),(99,50)]
    return {f"V{i+1}": {"product_id": 1, "stock_count_override": s, "quantity": q,
                        "buyer_country": "LK", "weight_kg": 1.0}
            for i, (s, q) in enumerate(combos)}


def _wf4_variants():
    methods = ["VISA", "MASTERCARD", "PAYPAL", "AMEX", "CRYPTO", "BITCOIN", "BARTER", None]
    return {f"V{i+1}": {"buyer_payment_method": m, "buyer_currency": "USD",
                        "buyer_country": "LK", "agreed_price": 95.0}
            for i, m in enumerate(methods)}


def _wf5_variants():
    countries = ["LK", "US", "GB", "DE", "SG", "RU", "IR", "KP"]
    return {f"V{i+1}": {"buyer_country": c} for i, c in enumerate(countries)}


def _wf6a_variants():
    pcts = [0.40, 0.55, 0.69, 0.82, 0.88, 0.95, 0.97, 0.99]
    return {f"V{i+1}": {"offer_pct": p, "product_id": 1, "quantity": 1,
                        "buyer_country": "LK", "buyer_currency": "USD",
                        "buyer_payment_method": "VISA", "weight_kg": 1.0}
            for i, p in enumerate(pcts)}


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
               "buyer_payment_method": "CRYPTO"},
    }


VARIANT_BUILDERS = {
    "WF-1":  _wf1_variants,
    "WF-2":  _wf2_variants,
    "WF-3":  _wf3_variants,
    "WF-4":  _wf4_variants,
    "WF-5":  _wf5_variants,
    "WF-6a": _wf6a_variants,
    "WF-6b": _wf6b_variants,
}


# ─────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL RUNNER
# ─────────────────────────────────────────────────────────────────────────────

async def run_variant_async(workflow_id: str, variant_id: str, gemini_key: str, model_id: str) -> dict:
    variants = VARIANT_BUILDERS[workflow_id]()
    if variant_id not in variants:
        raise ValueError(f"Unknown variant {variant_id} for {workflow_id}")

    initial_state = dict(variants[variant_id])
    crew_builder = CREW_BUILDERS[workflow_id]
    crew = crew_builder(gemini_key, model_id, initial_state)
    chain = CHAIN_ORDER[workflow_id]

    t0 = time.time()
    chain_result = await run_chain(crew, chain)
    elapsed = time.time() - t0

    comm = extract_comm_overhead(crew)
    G = build_graph_from_sequence(chain_result["node_sequence"], chain_result["edges"])

    return {
        "workflow_id":         workflow_id,
        "variant_id":          variant_id,
        "input":               variants[variant_id],
        "node_sequence":       chain_result["node_sequence"],
        "stop_reason":         chain_result["stop_reason"],
        "handoffs_completed":  chain_result["handoffs_completed"],
        "handoffs_total":      chain_result["handoffs_total"],
        "completed":           chain_result["stop_reason"] is None,
        "comm_total_messages": comm["total_messages"],
        "comm_rounds_detail":  comm["rounds_per_thread"],
        "elapsed_sec":         elapsed,
        "graph_nodes":         G.number_of_nodes(),
        "graph_edges":         G.number_of_edges(),
        "is_acyclic":          nx.is_directed_acyclic_graph(G),
    }


def run_variant(workflow_id: str, variant_id: str, gemini_key: str, model_id: str) -> dict:
    return asyncio.run(run_variant_async(workflow_id, variant_id, gemini_key, model_id))


async def run_all_async(gemini_key: str, model_id: str) -> list:
    results = []
    for wf_id, variant_builder in VARIANT_BUILDERS.items():
        for variant_id in variant_builder().keys():
            try:
                r = await run_variant_async(wf_id, variant_id, gemini_key, model_id)
            except Exception as e:
                r = {"workflow_id": wf_id, "variant_id": variant_id, "error": str(e)}
            results.append(r)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run HTN multi-agent workflow evaluation")
    parser.add_argument("--workflow", choices=list(CREW_BUILDERS.keys()))
    parser.add_argument("--variant", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    gemini_key = os.getenv("GEMINI_API_KEY")
    model_id   = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
    if not gemini_key:
        print("ERROR: GEMINI_API_KEY not set.")
        sys.exit(1)

    if args.all:
        results = asyncio.run(run_all_async(gemini_key, model_id))
        for r in results:
            status = r.get("stop_reason") or r.get("error") or "COMPLETED"
            print(f"{r['workflow_id']:<6} {r['variant_id']:<4} "
                  f"handoffs={r.get('handoffs_completed','?')}/{r.get('handoffs_total','?'):<3} "
                  f"messages={r.get('comm_total_messages','?'):<4} "
                  f"acyclic={str(r.get('is_acyclic', '?')):<6} -> {status}")
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nResults written -> {args.output}")
        return

    if not args.workflow:
        parser.error("Specify --workflow WF-X or --all")

    variants = VARIANT_BUILDERS[args.workflow]()
    variant_ids = [args.variant] if args.variant else list(variants.keys())

    all_results = []
    for vid in variant_ids:
        r = run_variant(args.workflow, vid, gemini_key, model_id)
        all_results.append(r)
        print(f"\n▶ {args.workflow} {vid}")
        print(f"   input               : {r['input']}")
        print(f"   node sequence       : {' -> '.join(r['node_sequence'])}")
        print(f"   stop_reason         : {r['stop_reason'] or 'COMPLETED (full chain)'}")
        print(f"   handoffs            : {r['handoffs_completed']}/{r['handoffs_total']}")
        print(f"   comm_total_messages : {r['comm_total_messages']}")
        print(f"   graph               : {r['graph_nodes']} nodes / {r['graph_edges']} edges, acyclic={r['is_acyclic']}")
        print(f"   elapsed             : {r['elapsed_sec']:.3f}s")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults written -> {args.output}")


if __name__ == "__main__":
    main()