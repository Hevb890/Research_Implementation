import json
import os 
import sys
import time
import argparse
from dataclasses import dataclass, field
from typing import TypedDict, Optional, AnyStr

import networkx as nx
from langgraph.graph import StateGraph, END

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from workflow_capabilities import (
    compute_initial_offer, evaluate_seller_offer,
    apply_category_margin_rules, validate_offer_against_category,
    fetch_competitor_prices, compute_dynamic_floor,
    verify_stock_availability, reserve_stock, get_warehouse_location,
    fetch_shipping_rates, request_delivery_address,
    fetch_fx_rate, validate_payment_method, issue_payment_confirmation,
    fetch_tax_rate, check_trade_restrictions,
)


class WorkflowState(TypedDict, total=False):
    # Inputs
    product_id: int
    quantity: int
    offer_pct: float
    buyer_country: str
    buyer_currency: str
    buyer_payment_method: Optional[str]
    buyer_address: Optional[dict]
    weight_kg: float
    stock_count_override: Optional[int]
    category_floor_pct: float
 
    # Derived during execution
    list_price: float
    offered_price: float
    absolute_floor: float
    seller_decision: str
    agreed_price: Optional[float]
    category_floor: float
    category_verdict: str
    competitor_price: float
    dynamic_floor: float
    stock_count: int
    inventory_verdict: str
    available_qty: int
    reserved_qty: int
    stock_reserved: bool
    reservation_id: str
    warehouse_id: str
    origin_address: dict
    shipping_cost: float
    carrier: str
    logistics_verdict: str
    fx_rate: float
    payment_valid: bool
    payment_ref: str
    payment_status: str
    tax_rate: float
    tax_amount: float
    trade_cleared: bool
    restriction_reason: Optional[str]
 
    # Bookkeeping for evaluation metrics
    _node_sequence: list
    _stop_reason: Optional[str]
    _api_error: Optional[str]
    _trace_nodes: list  
    _trace_edges: list  

def _traced(node_name: str, fn):
    def _node(state: WorkflowState) -> WorkflowState:
        nodes = state.get("_trace_nodes", [])
        edges = state.get("_trace_edges", [])
        seq   = state.get("_node_sequence", [])
 
        nodes.append((node_name, "step"))
        if seq:
            edges.append((seq[-1], node_name))
        seq.append(node_name)
 
        state["_trace_nodes"]    = nodes
        state["_trace_edges"]    = edges
        state["_node_sequence"]  = seq
 
        result = fn(state)
        if result.get("status") == "error" and not state.get("_stop_reason"):
            state["_stop_reason"] = f"API_ERROR at {node_name}: {result.get('error')}"
 
        return state
    return _node

def _stop_node(reason_template: str):
    """Dedicated terminal node — the ONLY place _stop_reason may be safely
    written, since conditional-edge functions cannot mutate state."""
    def _node(state: WorkflowState) -> WorkflowState:
        if not state.get("_stop_reason"):  
            try:
                state["_stop_reason"] = reason_template.format(**state)
            except (KeyError, IndexError):
                state["_stop_reason"] = reason_template
        return state
    return _node

def build_trace_graph(final_state: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    for name, ntype in final_state.get("_trace_nodes", []):
        G.add_node(name, type=ntype)
    for src, dst in final_state.get("_trace_edges", []):
        G.add_edge(src, dst)
    return G

def build_wf1_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node("COMPUTE_INITIAL_OFFER", _traced("COMPUTE_INITIAL_OFFER", compute_initial_offer))
    g.add_node("EVALUATE_SELLER_OFFER", _traced("EVALUATE_SELLER_OFFER", evaluate_seller_offer))
    g.add_node("_STOP_REJECT",  _stop_node("REJECT (offer below absolute floor)"))
    g.add_node("_STOP_COUNTER", _stop_node("COUNTER (offer between floor and accept threshold)"))
 
    def decision_branch(state: WorkflowState) -> str:
        d = state.get("seller_decision")
        if d == "ACCEPT":
            return "ACCEPT"
        if d == "REJECT":
            return "REJECT"
        return "COUNTER"
 
    g.set_entry_point("COMPUTE_INITIAL_OFFER")
    g.add_edge("COMPUTE_INITIAL_OFFER", "EVALUATE_SELLER_OFFER")
    g.add_conditional_edges(
        "EVALUATE_SELLER_OFFER", decision_branch,
        {"ACCEPT": END, "REJECT": "_STOP_REJECT", "COUNTER": "_STOP_COUNTER"},
    )
    g.add_edge("_STOP_REJECT", END)
    g.add_edge("_STOP_COUNTER", END)
    return g


def build_wf2_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node("APPLY_CATEGORY_MARGIN",   _traced("APPLY_CATEGORY_MARGIN",   apply_category_margin_rules))
    g.add_node("VALIDATE_CATEGORY_OFFER", _traced("VALIDATE_CATEGORY_OFFER", validate_offer_against_category))
    g.add_node("FETCH_COMPETITOR_PRICES", _traced("FETCH_COMPETITOR_PRICES", fetch_competitor_prices))
    g.add_node("COMPUTE_DYNAMIC_FLOOR",   _traced("COMPUTE_DYNAMIC_FLOOR",   compute_dynamic_floor))
    g.add_node("_STOP_BLOCKED", _stop_node("BLOCK_BELOW_FLOOR"))
 
    def category_branch(state: WorkflowState) -> str:
        return "BLOCK" if state.get("category_verdict") == "BLOCK_BELOW_FLOOR" else "CONTINUE"
 
    g.set_entry_point("APPLY_CATEGORY_MARGIN")
    g.add_edge("APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER")
    g.add_conditional_edges(
        "VALIDATE_CATEGORY_OFFER", category_branch,
        {"CONTINUE": "FETCH_COMPETITOR_PRICES", "BLOCK": "_STOP_BLOCKED"},
    )
    g.add_edge("FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR")
    g.add_edge("COMPUTE_DYNAMIC_FLOOR", END)
    g.add_edge("_STOP_BLOCKED", END)
    return g

def build_wf3_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node("VERIFY_STOCK",           _traced("VERIFY_STOCK",           verify_stock_availability))
    g.add_node("RESERVE_STOCK",          _traced("RESERVE_STOCK",          reserve_stock))
    g.add_node("GET_WAREHOUSE_LOCATION", _traced("GET_WAREHOUSE_LOCATION", get_warehouse_location))
    g.add_node("FETCH_SHIPPING_RATES",   _traced("FETCH_SHIPPING_RATES",   fetch_shipping_rates))
    g.add_node("_STOP_OUT_OF_STOCK", _stop_node("OUT_OF_STOCK"))
    g.add_node("_STOP_PARTIAL",      _stop_node("PARTIAL_STOCK (available_qty={available_qty})"))
 
    def stock_branch(state: WorkflowState) -> str:
        v = state.get("inventory_verdict")
        if v == "OUT_OF_STOCK":
            return "OUT_OF_STOCK"
        if v == "PARTIAL_STOCK":
            return "PARTIAL"
        return "CONTINUE"
 
    g.set_entry_point("VERIFY_STOCK")
    g.add_conditional_edges(
        "VERIFY_STOCK", stock_branch,
        {"CONTINUE": "RESERVE_STOCK", "OUT_OF_STOCK": "_STOP_OUT_OF_STOCK", "PARTIAL": "_STOP_PARTIAL"},
    )
    g.add_edge("RESERVE_STOCK", "GET_WAREHOUSE_LOCATION")
    g.add_edge("GET_WAREHOUSE_LOCATION", "FETCH_SHIPPING_RATES")
    g.add_edge("FETCH_SHIPPING_RATES", END)
    g.add_edge("_STOP_OUT_OF_STOCK", END)
    g.add_edge("_STOP_PARTIAL", END)
    return g

 
def build_wf4_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node("FETCH_FX_RATE",           _traced("FETCH_FX_RATE",           fetch_fx_rate))
    g.add_node("VALIDATE_PAYMENT_METHOD",  _traced("VALIDATE_PAYMENT_METHOD",  validate_payment_method))
    g.add_node("CONFIRM_PAYMENT",          _traced("CONFIRM_PAYMENT",          issue_payment_confirmation))
    g.add_node("FETCH_TAX_RATE",           _traced("FETCH_TAX_RATE",           fetch_tax_rate))
    g.add_node("CHECK_TRADE_RESTRICTIONS", _traced("CHECK_TRADE_RESTRICTIONS", check_trade_restrictions))
    g.add_node("_STOP_PAYMENT_REJECTED", _stop_node("REJECTED (invalid payment method)"))
 
    def payment_branch(state: WorkflowState) -> str:
        return "CONTINUE" if state.get("payment_valid") else "REJECTED"
 
    g.set_entry_point("FETCH_FX_RATE")
    g.add_edge("FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD")
    g.add_conditional_edges(
        "VALIDATE_PAYMENT_METHOD", payment_branch,
        {"CONTINUE": "CONFIRM_PAYMENT", "REJECTED": "_STOP_PAYMENT_REJECTED"},
    )
    g.add_edge("CONFIRM_PAYMENT", "FETCH_TAX_RATE")
    g.add_edge("FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS")
    g.add_edge("CHECK_TRADE_RESTRICTIONS", END)   
    g.add_edge("_STOP_PAYMENT_REJECTED", END)
    return g

def build_wf5_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node("CHECK_TRADE_RESTRICTIONS", _traced("CHECK_TRADE_RESTRICTIONS", check_trade_restrictions))
    g.set_entry_point("CHECK_TRADE_RESTRICTIONS")
    g.add_edge("CHECK_TRADE_RESTRICTIONS", END)
    return g

def build_wf6a_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
 
    # WF-1 segment
    g.add_node("COMPUTE_INITIAL_OFFER", _traced("COMPUTE_INITIAL_OFFER", compute_initial_offer))
    g.add_node("EVALUATE_SELLER_OFFER", _traced("EVALUATE_SELLER_OFFER", evaluate_seller_offer))
    g.add_node("_STOP_REJECT_AT_SELLER",  _stop_node("REJECT at SELLER -- chain halted before CATEGORY"))
    g.add_node("_STOP_COUNTER_UNRESOLVED", _stop_node("COUNTER_NOT_RESOLVED at SELLER -- chain halted before CATEGORY"))
 
    # WF-2 segment
    g.add_node("APPLY_CATEGORY_MARGIN",   _traced("APPLY_CATEGORY_MARGIN",   apply_category_margin_rules))
    g.add_node("VALIDATE_CATEGORY_OFFER", _traced("VALIDATE_CATEGORY_OFFER", validate_offer_against_category))
    g.add_node("FETCH_COMPETITOR_PRICES", _traced("FETCH_COMPETITOR_PRICES", fetch_competitor_prices))
    g.add_node("COMPUTE_DYNAMIC_FLOOR",   _traced("COMPUTE_DYNAMIC_FLOOR",   compute_dynamic_floor))
    g.add_node("_STOP_BLOCKED_CATEGORY",  _stop_node("BLOCK_BELOW_FLOOR at CATEGORY"))
 
    # WF-3 segment
    g.add_node("VERIFY_STOCK",           _traced("VERIFY_STOCK",           verify_stock_availability))
    g.add_node("RESERVE_STOCK",          _traced("RESERVE_STOCK",          reserve_stock))
    g.add_node("GET_WAREHOUSE_LOCATION", _traced("GET_WAREHOUSE_LOCATION", get_warehouse_location))
    g.add_node("FETCH_SHIPPING_RATES",   _traced("FETCH_SHIPPING_RATES",   fetch_shipping_rates))
    g.add_node("_STOP_OUT_OF_STOCK_INV", _stop_node("OUT_OF_STOCK at INVENTORY"))
    g.add_node("_STOP_PARTIAL_INV",      _stop_node("PARTIAL_STOCK at INVENTORY"))
 
    # WF-4 segment
    g.add_node("FETCH_FX_RATE",            _traced("FETCH_FX_RATE",            fetch_fx_rate))
    g.add_node("VALIDATE_PAYMENT_METHOD",  _traced("VALIDATE_PAYMENT_METHOD",  validate_payment_method))
    g.add_node("CONFIRM_PAYMENT",          _traced("CONFIRM_PAYMENT",          issue_payment_confirmation))
    g.add_node("FETCH_TAX_RATE",           _traced("FETCH_TAX_RATE",           fetch_tax_rate))
    g.add_node("CHECK_TRADE_RESTRICTIONS", _traced("CHECK_TRADE_RESTRICTIONS", check_trade_restrictions))
    g.add_node("_STOP_PAYMENT_REJECTED",   _stop_node("REJECTED at PAYMENT"))
 
    def negotiation_branch(state: WorkflowState) -> str:
        d = state.get("seller_decision")
        if d == "ACCEPT":
            return "CONTINUE"
        return "REJECT" if d == "REJECT" else "COUNTER"
 
    def category_branch(state: WorkflowState) -> str:
        return "BLOCK" if state.get("category_verdict") == "BLOCK_BELOW_FLOOR" else "CONTINUE"
 
    def stock_branch(state: WorkflowState) -> str:
        v = state.get("inventory_verdict")
        if v == "OUT_OF_STOCK":
            return "OUT_OF_STOCK"
        if v == "PARTIAL_STOCK":
            return "PARTIAL"
        return "CONTINUE"
 
    def payment_branch(state: WorkflowState) -> str:
        return "CONTINUE" if state.get("payment_valid") else "REJECTED"
 
    g.set_entry_point("COMPUTE_INITIAL_OFFER")
    g.add_edge("COMPUTE_INITIAL_OFFER", "EVALUATE_SELLER_OFFER")
    g.add_conditional_edges(
        "EVALUATE_SELLER_OFFER", negotiation_branch,
        {"CONTINUE": "APPLY_CATEGORY_MARGIN",
         "REJECT": "_STOP_REJECT_AT_SELLER",
         "COUNTER": "_STOP_COUNTER_UNRESOLVED"},
    )
    g.add_edge("APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER")
    g.add_conditional_edges(
        "VALIDATE_CATEGORY_OFFER", category_branch,
        {"CONTINUE": "FETCH_COMPETITOR_PRICES", "BLOCK": "_STOP_BLOCKED_CATEGORY"},
    )
    g.add_edge("FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR")
    g.add_edge("COMPUTE_DYNAMIC_FLOOR", "VERIFY_STOCK")
    g.add_conditional_edges(
        "VERIFY_STOCK", stock_branch,
        {"CONTINUE": "RESERVE_STOCK", "OUT_OF_STOCK": "_STOP_OUT_OF_STOCK_INV", "PARTIAL": "_STOP_PARTIAL_INV"},
    )
    g.add_edge("RESERVE_STOCK", "GET_WAREHOUSE_LOCATION")
    g.add_edge("GET_WAREHOUSE_LOCATION", "FETCH_SHIPPING_RATES")
    g.add_edge("FETCH_SHIPPING_RATES", "FETCH_FX_RATE")
    g.add_conditional_edges(
        "VALIDATE_PAYMENT_METHOD", payment_branch,
        {"CONTINUE": "CONFIRM_PAYMENT", "REJECTED": "_STOP_PAYMENT_REJECTED"},
    )
    g.add_edge("FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD")
    g.add_edge("CONFIRM_PAYMENT", "FETCH_TAX_RATE")
    g.add_edge("FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS")
    g.add_edge("CHECK_TRADE_RESTRICTIONS", END)
 
    for stop_node in ("_STOP_REJECT_AT_SELLER", "_STOP_COUNTER_UNRESOLVED",
                      "_STOP_BLOCKED_CATEGORY", "_STOP_OUT_OF_STOCK_INV",
                      "_STOP_PARTIAL_INV", "_STOP_PAYMENT_REJECTED"):
        g.add_edge(stop_node, END)
 
    return g

build_wf6b_graph = build_wf6a_graph

WORKFLOW_BUILDERS = {
    "WF-1":  build_wf1_graph,
    "WF-2":  build_wf2_graph,
    "WF-3":  build_wf3_graph,
    "WF-4":  build_wf4_graph,
    "WF-5":  build_wf5_graph,
    "WF-6a": build_wf6a_graph,
    "WF-6b": build_wf6b_graph,
}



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
        "V1": dict(base),  # clean run
        "V2": {**base, "category_floor_pct": 1.50},  # force category block (floor > list price)
        "V3": {**base, "stock_count_override": 0},     # zero stock
        "V4": {**base, "stock_count_override": 1, "quantity": 5},  # partial stock
        "V5": {**base, "buyer_payment_method": "CRYPTO"},          # invalid payment
        "V6": {**base, "buyer_country": "RU"},                      # sanctioned, doesn't halt
        "V7": {**base, "buyer_address": None},                      # missing address (logistics_verdict only, informational)
        "V8": {**base, "stock_count_override": 1, "quantity": 5,
               "buyer_payment_method": "CRYPTO"},                    # combined faults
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
 
 

 
def run_variant(workflow_id: str, variant_id: str) -> dict:
    builder  = WORKFLOW_BUILDERS[workflow_id]
    variants = VARIANT_BUILDERS[workflow_id]()
    if variant_id not in variants:
        raise ValueError(f"Unknown variant {variant_id} for {workflow_id}. "
                         f"Available: {list(variants.keys())}")
 
    initial_state = dict(variants[variant_id])
    initial_state.setdefault("_node_sequence", [])
    initial_state.setdefault("_trace_nodes", [])
    initial_state.setdefault("_trace_edges", [])
    initial_state.setdefault("_stop_reason", None)
 
    graph    = builder()
    compiled = graph.compile()
 
    t0 = time.time()
    final_state = compiled.invoke(initial_state)
    elapsed = time.time() - t0
 
    G = build_trace_graph(final_state)
 
    return {
        "workflow_id":   workflow_id,
        "variant_id":    variant_id,
        "input":         variants[variant_id],
        "final_state":   {k: v for k, v in final_state.items() if not k.startswith("_")},
        "node_sequence": final_state.get("_node_sequence", []),
        "stop_reason":   final_state.get("_stop_reason"),
        "elapsed_sec":   elapsed,
        "graph_nodes":   G.number_of_nodes(),
        "graph_edges":   G.number_of_edges(),
        "is_acyclic":    nx.is_directed_acyclic_graph(G),
    }
 
 
def run_all() -> list:
    results = []
    for wf_id, variant_builder in VARIANT_BUILDERS.items():
        for variant_id in variant_builder().keys():
            try:
                r = run_variant(wf_id, variant_id)
            except Exception as e:
                r = {"workflow_id": wf_id, "variant_id": variant_id, "error": str(e)}
            results.append(r)
    return results
 
 
# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
 
def main():
    parser = argparse.ArgumentParser(description="Run LangGraph workflow baseline")
    parser.add_argument("--workflow", choices=list(WORKFLOW_BUILDERS.keys()))
    parser.add_argument("--variant", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
 
    if args.all:
        results = run_all()
        for r in results:
            status = r.get("stop_reason") or r.get("error") or "COMPLETED"
            print(f"{r['workflow_id']:<6} {r['variant_id']:<4} "
                  f"nodes={len(r.get('node_sequence', [])):<3} "
                  f"acyclic={r.get('is_acyclic', '?'):<6} -> {status}")
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nResults written -> {args.output}")
        return
 
    if not args.workflow:
        parser.error("Specify --workflow WF-X or --all")
 
    variants = VARIANT_BUILDERS[args.workflow]()
    variant_ids = [args.variant] if args.variant else list(variants.keys())
 
    for vid in variant_ids:
        r = run_variant(args.workflow, vid)
        print(f"\n▶ {args.workflow} {vid}")
        print(f"   input          : {r['input']}")
        print(f"   nodes executed : {len(r['node_sequence'])}  ({' -> '.join(r['node_sequence'])})")
        print(f"   stop_reason    : {r['stop_reason'] or 'COMPLETED (ran to END)'}")
        print(f"   graph          : {r['graph_nodes']} nodes / {r['graph_edges']} edges, acyclic={r['is_acyclic']}")
        print(f"   elapsed        : {r['elapsed_sec']:.3f}s")
 
    if args.output:
        all_results = [run_variant(args.workflow, vid) for vid in variant_ids]
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults written -> {args.output}")
 
 
if __name__ == "__main__":
    main()
 




