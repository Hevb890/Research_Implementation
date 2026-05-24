import asyncio, sys, os, math, requests, argparse, random
from dataclasses import dataclass, field
from typing import Optional, List
from collections import Counter


sys.path.insert(0, "/tmp/Agent_new")
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))


from Agent.Core.HTN_Elements import (Operator, Capability, Method, PreCondition as Precondition, Effect, TaskConstraint, ConstraintPropagator)
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase


@dataclass
class ContribResult:
    """Structured result for one contribution evaluation"""
    contribution: str
    claim: str
    real_world_ref: str
    metrics: str = field(default_factory=dict)
    baseline_table: str = field(default_factory=list)
    observations: str = field(default_factory=list)
    passed: bool = False


def fetch_products(limit=20) -> list:
    """DummyJSON - real product catalogue, no API Key"""
    try:
        r = requests.get(
            f"https://dummyjson.com/products?limit={limit}", timeout=60
        )
        if r.ok:
            return r.json().get("products",[])
    except Exception:
        pass



def fetch_country(code: str) -> dict:
    """RestCountries - real country / region data"""
    SANCTIONED = {"KP", "IR", "SY", "CU", "RU"}

    try:
        r = requests.get(
            f"https://restcountries.com/v3.1/alpha/{code}", timeout=6
        )

        if r.ok:
            d = r.json()[0]
            return {
                "name": d.get("name", []).get("common", code),
                "region": d.get("region", "Unknown"),
                "restricted": code.upper() in SANCTIONED
            }
    except Exception:
        pass


# SEP  = "=" * 70 ?
# SEP2 = "-" * 70 ?

# ══════════════════════════════════════════════════════════════════════════
# BASELINE SYSTEMS
# ══════════════════════════════════════════════════════════════════════════

class BL1_NaiveSequential:
    """
    Hardcoded pipeline. No planning, No negotiation, No recovery
    First Failure = Total Failure
    Represents: basic scripted automation
    """

    name = "BL1 - Naive Sequential"

    def select_method(self, task_id, methods, lkb) -> tuple:
        """Try methods in registration order (No Scoring)"""
        for i, method in enumerate(methods):
            if method["constraint"](lkb): ## Check this
                return method["name"], i + 1
        return None, len(methods)
    

    def run_pipeline(self, lkb, inject_at = None) -> dict:
        """Fixed pipeline, No propagation, No recovery"""
        steps = [
            ("FETCH_PRODUCT", lambda: lkb.get_param("product_id") is not None),
            ("RESERVE_STOCK", lambda: (lkb.get_param("stock_level") or 0) > 0),
            ("CHARGE_BUYER", lambda: lkb.get_param("gateway_status") == "UP"),
            ("CHECK_COMPLIANCE", lambda: not lkb.get_param("trade_restricted", False)),
            ("ARRANGE_SHIPPING", lambda: True)
        ]

        for i, (name, pre) in enumerate(steps):
            if name == inject_at:
                lkb.update_param("gateway_status", "DOWN")
            if not pre():
                return {"ops_before_failure": i, "failed_at": name,
                        "recovered": False, "detection": "execution_time"}
        return {"ops_before_failure": len(steps), "failed_at": None,
                "recovered": False, "detection": "execution_time"}
    
    def negotiate(self, list_price, buyer_offer, seller_floor,
                  buyer_ceiling) -> dict:
        """Take-it-or-leave-it. No negotiation loop."""
        if buyer_offer >= seller_floor:
            return {"agreed": True, "rounds": 1, "final": buyer_offer,
                    "individually_rational": buyer_offer <= buyer_ceiling}
        return {"agreed": False, "rounds": 1, "final": None,
                "individually_rational": False}
    


class BL2_ClassicHTN:
    """
        SHOP2-style single-agent HTN.
        Static method ordering. No scoring. No propagation. No replanning.
        Reference: Nau et al. (2003) JAIR 20:379-404.
        """
   
    def select_method(self, task_id, methods, lkb) -> tuple:
        """First-applicable wins. Registered order, no score."""
        for i, method in enumerate(methods):
            if method["constraint"](lkb):
                return method["name"], i + 1
        return None, len(methods)
   
    def run_pipeline(self, lkb, inject_at=None) -> dict:
        """
            Executes the first applicable method's subtasks.
            No constraint propagation — feasibility checked only at
            method level, not subtask level (SHOP2 behaviour).
            """
       
        steps = [
            ("FETCH_PRODUCT",   lambda: lkb.get_param("product_id") is not None),
            ("RESERVE_STOCK",   lambda: (lkb.get_param("stock_level") or 0) > 0),
            ("CHARGE_BUYER",    lambda: lkb.get_param("gateway_status") == "UP"),
            ("CHECK_COMPLIANCE",lambda: not lkb.get_param("trade_restricted", False)),
            ("ARRANGE_SHIPPING",lambda: True),
        ]
        for i, (name, pre) in enumerate(steps):
            if name == inject_at:
                lkb.update_param("gateway_status", "DOWN")
            if not pre():
                return {"ops_before_failure": i, "failed_at": name,
                        "recovered": False, "detection": "execution_time"}
        return {"ops_before_failure": len(steps), "failed_at": None,
                "recovered": False, "detection": "execution_time"}
 
    def negotiate(self, list_price, buyer_offer, seller_floor,
                  buyer_ceiling) -> dict:
        """
        Classical HTN assumes task is externally assigned —
        no negotiation loop. Static accept/reject at seller_floor.
        """
        if buyer_offer >= seller_floor:
            return {"agreed": True, "rounds": 1, "final": seller_floor,
                    "individually_rational": seller_floor <= buyer_ceiling}
        return {"agreed": False, "rounds": 1, "final": None,
                "individually_rational": False}


