"""
test_domain.py  —  Minimal smoke-test for the full framework

ONE scenario variable: product_id
Three agents: BUYER → SELLER → COMPLIANCE
Two inter-agent communications embedded as REQUEST operators
One negotiation loop (BUYER ↔ SELLER)

Covers:
  ✓ AgentObjective declared per agent
  ✓ tool_schema on Operator and Method
  ✓ observer.subscribe(var_name, task_id)  ← correct two-arg signature
  ✓ speak(need=...) via REQUEST operator   ← solver passes intent as need
  ✓ accept_remote_planning → Gemini function calling → autonomous task selection
  ✓ LKB cascade: product_id → offered_price → payment_status
  ✓ ConstraintPropagator registered for stock check
  ✓ ConstraintLearner attached to buyer
  ✓ AgentCrew message bus
"""

import asyncio, os, sys, requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from Agent.Core.HTN_Elements import (
    AgentObjective, Capability, Method, Operator,
    PreCondition, Effect, TaskConstraint,
    ConstraintPropagator, ConstraintLearner,
)
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Modules.Communication_Module import CommunicationModule
from Agent.Agent_Entity import Agent
from Agent.Agent_Crew import AgentCrew
from Agent.Core.Trace_Logger import global_trace

GEMINI_KEY   = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
DUMMYJSON    = os.getenv("DUMMYJSON_BASE", "https://dummyjson.com")


# ══════════════════════════════════════════════════════════════════════
# CAPABILITY FUNCTIONS  (minimal — write directly to LKB)
# ══════════════════════════════════════════════════════════════════════

def cap_fetch(agent, context, **kw):
    pid = agent.lkb.get_param("product_id")
    try:
        r    = requests.get(f"{DUMMYJSON}/products/{pid}", timeout=6)
        data = r.json()
        agent.lkb.update_param("list_price",   data.get("price", 100))
        agent.lkb.update_param("stock",        data.get("stock", 10))
        agent.lkb.update_param("product_name", data.get("title", "Unknown"))
        return {"status": "ok", "price": data.get("price")}
    except Exception as e:
        agent.lkb.update_param("list_price", 100)
        agent.lkb.update_param("stock",      10)
        return {"status": "fallback", "reason": str(e)}

def cap_offer(agent, context, **kw):
    price   = agent.lkb.get_param("list_price", 100)
    offered = round(price * 0.82, 2)
    agent.lkb.update_param("offered_price", offered)
    return {"status": "ok", "offered_price": offered}

def cap_eval_deal(agent, context, **kw):
    agreed    = agent.lkb.get_param("agreed_price",  agent.lkb.get_param("offered_price", 0))
    list_p    = agent.lkb.get_param("list_price",    100)
    accepted  = agreed <= list_p * 0.95
    agent.lkb.update_param("deal_accepted", accepted)
    return {"status": "ok", "deal_accepted": accepted}

def cap_check_stock(agent, context, **kw):
    stock = agent.lkb.get_param("stock", 10)
    agent.lkb.update_param("in_stock", stock > 0)
    return {"status": "ok", "in_stock": stock > 0}

def cap_eval_offer(agent, context, **kw):
    offered    = agent.lkb.get_param("offered_price", 0)
    list_p     = agent.lkb.get_param("list_price",    100)
    floor      = round(list_p * 0.75, 2)
    if offered >= list_p * 0.95:
        decision, agreed = "ACCEPT", offered
    elif offered >= floor:
        decision, agreed = "COUNTER", round((offered + list_p) / 2, 2)
    else:
        decision, agreed = "REJECT", None

    agent.lkb.update_param("seller_decision", decision)
    agent.lkb.update_param("agreed_price",    agreed)
    return {"status": "ok", "decision": decision, "agreed": agreed}

def cap_tax(agent, context, **kw):
    country   = agent.lkb.get_param("buyer_country", "LK")
    agreed    = agent.lkb.get_param("agreed_price",  0)
    rates     = {"LK": 0.18, "US": 0.08, "GB": 0.20}
    rate      = rates.get(country, 0.15)
    tax       = round(agreed * rate, 2)
    agent.lkb.update_param("tax_rate",    rate)
    agent.lkb.update_param("tax_amount",  tax)
    agent.lkb.update_param("payment_status", "AUTHORISED")
    return {"status": "ok", "tax_amount": tax}

def cap_trade_check(agent, context, **kw):
    country  = agent.lkb.get_param("buyer_country", "LK")
    blocked  = {"RU", "KP", "IR"}
    cleared  = country.upper() not in blocked
    agent.lkb.update_param("trade_cleared", cleared)
    return {"status": "ok", "cleared": cleared}


# ══════════════════════════════════════════════════════════════════════
# CAPABILITIES
# ══════════════════════════════════════════════════════════════════════

c_fetch      = Capability("fetch_product",   cap_fetch,       "dummyjson")
c_offer      = Capability("compute_offer",   cap_offer,       "internal")
c_eval_deal  = Capability("evaluate_deal",   cap_eval_deal,   "internal")
c_stock      = Capability("check_stock",     cap_check_stock, "internal")
c_eval_offer = Capability("evaluate_offer",  cap_eval_offer,  "internal")
c_tax        = Capability("fetch_tax",       cap_tax,         "internal")
c_trade      = Capability("trade_check",     cap_trade_check, "internal")


# ══════════════════════════════════════════════════════════════════════
# OPERATORS  (with tool_schema for Gemini function calling)
# ══════════════════════════════════════════════════════════════════════

op_fetch = Operator(
    "FETCH_PRODUCT", c_fetch,
    preconditions = [PreCondition("product_id_known",
        lambda lkb: lkb.get_param("product_id") is not None)],
    effects       = [
        Effect("store_price", lambda lkb, r: lkb.update_param("list_price",  r.get("price", 100)) if r else None),
    ],
    tool_schema = {
        "name":        "FETCH_PRODUCT",
        "description": "Fetch product details and current stock from catalogue. "
                       "Use when a buyer needs to retrieve product information before making an offer.",
        "parameters":  {"type": "object",
                        "properties": {"product_id": {"type": "integer", "description": "Product ID"}},
                        "required":   ["product_id"]},
    }
)

op_offer = Operator(
    "COMPUTE_OFFER", c_offer,
    preconditions = [PreCondition("price_known",
        lambda lkb: lkb.get_param("list_price") is not None)],
    effects = [Effect("store_offer",
        lambda lkb, r: lkb.update_param("offered_price", r.get("offered_price")) if r else None)],
    tool_schema = {
        "name":        "COMPUTE_OFFER",
        "description": "Compute an opening offer price at 82% of list price.",
        "parameters":  {"type": "object", "properties": {}, "required": []},
    }
)

op_eval_deal = Operator(
    "EVALUATE_DEAL", c_eval_deal,
    tool_schema = {
        "name":        "EVALUATE_DEAL",
        "description": "Evaluate whether the agreed price is acceptable to the buyer.",
        "parameters":  {"type": "object", "properties": {}, "required": []},
    }
)

# REQUEST operator — triggers cross-agent communication via speak()
# solver detects "REQUEST" in task_id and calls agent.speak(need=intent)
op_request_seller = Operator(
    "REQUEST_SELLER", c_offer,
    params = {
        "target_agent": "SELLER_AGENT",
        "intent":       "A buyer has a confirmed product and opening offer. "
                        "I need inventory verification and offer evaluation.",
    },
    tool_schema = {
        "name":        "REQUEST_SELLER",
        "description": "Initiate negotiation with the seller agent to evaluate "
                       "the buyer's offer and check inventory availability.",
        "parameters":  {"type": "object",
                        "properties": {
                            "offered_price": {"type": "number"},
                            "product_id":    {"type": "integer"},
                        },
                        "required": []},
    }
)

op_check_stock = Operator(
    "CHECK_STOCK", c_stock,
    preconditions = [PreCondition("product_id_known",
        lambda lkb: lkb.get_param("product_id") is not None)],
    effects = [Effect("store_stock",
        lambda lkb, r: lkb.update_param("in_stock", r.get("in_stock", True)) if r else None)],
    tool_schema = {
        "name":        "CHECK_STOCK",
        "description": "Check whether the requested product is in stock. "
                       "Use when inventory availability must be verified before accepting an offer.",
        "parameters":  {"type": "object", "properties": {}, "required": []},
    }
)

op_eval_offer = Operator(
    "EVALUATE_OFFER", c_eval_offer,
    preconditions = [
        PreCondition("offer_present",   lambda lkb: lkb.get_param("offered_price") is not None),
        PreCondition("stock_available", lambda lkb: lkb.get_param("in_stock", True) is True),
    ],
    effects = [Effect("store_agreed",
        lambda lkb, r: lkb.update_param("agreed_price", r.get("agreed")) if r else None)],
    tool_schema = {
        "name":        "EVALUATE_OFFER",
        "description": "Evaluate the buyer's offered price against cost floor and list price. "
                       "Accept, counter, or reject based on margin constraints.",
        "parameters":  {"type": "object",
                        "properties": {"offered_price": {"type": "number"}},
                        "required":   []},
    }
)

# REQUEST operator for compliance delegation
op_request_compliance = Operator(
    "REQUEST_COMPLIANCE", c_eval_offer,
    params = {
        "target_agent": "COMPLIANCE_AGENT",
        "intent":       "A sale has been agreed and payment authorised. "
                        "I need trade restriction verification and tax calculation.",
    },
    tool_schema = {
        "name":        "REQUEST_COMPLIANCE",
        "description": "Delegate to compliance agent for trade restriction check and tax calculation.",
        "parameters":  {"type": "object", "properties": {}, "required": []},
    }
)

op_tax = Operator(
    "FETCH_TAX", c_tax,
    preconditions = [PreCondition("agreed_price_set",
        lambda lkb: (lkb.get_param("agreed_price") or 0) > 0)],
    effects = [Effect("store_tax",
        lambda lkb, r: lkb.update_param("tax_amount", r.get("tax_amount")) if r else None)],
    tool_schema = {
        "name":        "FETCH_TAX",
        "description": "Calculate applicable tax for the buyer's jurisdiction.",
        "parameters":  {"type": "object",
                        "properties": {"buyer_country": {"type": "string"}},
                        "required":   []},
    }
)

op_trade = Operator(
    "CHECK_TRADE", c_trade,
    effects = [Effect("store_cleared",
        lambda lkb, r: lkb.update_param("trade_cleared", r.get("cleared")) if r else None)],
    tool_schema = {
        "name":        "CHECK_TRADE",
        "description": "Verify whether the buyer's country has trade restrictions for this product category.",
        "parameters":  {"type": "object",
                        "properties": {"buyer_country": {"type": "string"}},
                        "required":   []},
    }
)


# ══════════════════════════════════════════════════════════════════════
# METHODS  (with tool_schema for compound goal-level Gemini selection)
# ══════════════════════════════════════════════════════════════════════

buyer_methods = {
    "INITIATE_PURCHASE": [
        Method(
            name          = "negotiate_and_buy",
            target_task   = "INITIATE_PURCHASE",
            subtasks      = ["FETCH_PRODUCT", "COMPUTE_OFFER",
                             "REQUEST_SELLER", "EVALUATE_DEAL"],
            constraint_fn = lambda lkb: lkb.get_param("product_id") is not None,
            sop           = "Fetch product, compute 82% offer, negotiate with seller, evaluate deal",
            score_fn      = lambda lkb: 2.0,
            tool_schema   = {
                "name":        "INITIATE_PURCHASE",
                "description": "Handle a complete purchase negotiation end-to-end: "
                               "fetch product details, compute opening offer, negotiate "
                               "with seller, and evaluate the final deal. Use when a "
                               "buyer wants to purchase a product at the best price.",
                "parameters":  {"type": "object",
                                "properties": {"product_id": {"type": "integer"}},
                                "required":   ["product_id"]},
            }
        ),
    ]
}

buyer_operators = {
    "FETCH_PRODUCT":   op_fetch,
    "COMPUTE_OFFER":   op_offer,
    "REQUEST_SELLER":  op_request_seller,
    "EVALUATE_DEAL":   op_eval_deal,
}

seller_methods = {
    "EVALUATE_PURCHASE_REQUEST": [
        Method(
            name          = "check_and_respond",
            target_task   = "EVALUATE_PURCHASE_REQUEST",
            subtasks      = ["CHECK_STOCK", "EVALUATE_OFFER",
                             "REQUEST_COMPLIANCE"],
            constraint_fn = lambda lkb: lkb.get_param("product_id") is not None,
            sop           = "Verify stock, evaluate offer against margin, delegate to compliance",
            score_fn      = lambda lkb: (
                2.0 if lkb.get_param("in_stock", True) else 0.5
            ),
            tool_schema   = {
                "name":        "EVALUATE_PURCHASE_REQUEST",
                "description": "Evaluate a buyer's purchase request: verify stock availability, "
                               "assess the offered price against cost floor and margin constraints, "
                               "then delegate to compliance for trade and tax checks. Use when "
                               "a trading partner needs inventory commitment and price evaluation.",
                "parameters":  {"type": "object",
                                "properties": {
                                    "offered_price": {"type": "number"},
                                    "product_id":    {"type": "integer"},
                                },
                                "required":   []},
            }
        ),
        Method(
            name          = "reject_no_stock",
            target_task   = "EVALUATE_PURCHASE_REQUEST",
            subtasks      = ["CHECK_STOCK"],
            constraint_fn = lambda lkb: lkb.get_param("in_stock", True) is False,
            sop           = "Reject immediately — out of stock",
            score_fn      = lambda lkb: 3.0 if not lkb.get_param("in_stock", True) else 0.0,
        ),
    ]
}

seller_operators = {
    "CHECK_STOCK":         op_check_stock,
    "EVALUATE_OFFER":      op_eval_offer,
    "REQUEST_COMPLIANCE":  op_request_compliance,
}

compliance_methods = {
    "RUN_COMPLIANCE_CHECKS": [
        Method(
            name          = "full_compliance",
            target_task   = "RUN_COMPLIANCE_CHECKS",
            subtasks      = ["FETCH_TAX", "CHECK_TRADE"],
            constraint_fn = lambda lkb: lkb.get_param("buyer_country") is not None,
            sop           = "Calculate tax and verify trade restrictions for buyer jurisdiction",
            score_fn      = lambda lkb: 1.0,
            tool_schema   = {
                "name":        "RUN_COMPLIANCE_CHECKS",
                "description": "Run full compliance verification: calculate applicable tax "
                               "for the buyer's jurisdiction and check trade restrictions. "
                               "Use when a sale has been agreed and payment is pending authorisation.",
                "parameters":  {"type": "object",
                                "properties": {"buyer_country": {"type": "string"}},
                                "required":   []},
            }
        ),
    ]
}

compliance_operators = {
    "FETCH_TAX":   op_tax,
    "CHECK_TRADE": op_trade,
}


# ══════════════════════════════════════════════════════════════════════
# AGENT OBJECTIVES  (BDI desire component)
# ══════════════════════════════════════════════════════════════════════

BUYER_OBJ = AgentObjective(
    role         = "product procurement",
    goal_summary = "purchase products at the lowest price within walk-away limit",
    constraints  = {"max_price_pct": 0.95, "preferred_payment": "VISA"},
    priorities   = ["minimise_price", "ensure_delivery_within_14_days"],
)

SELLER_OBJ = AgentObjective(
    role         = "inventory management and pricing",
    goal_summary = "maximise revenue while maintaining minimum 15% margin",
    constraints  = {"min_margin": 0.15, "reject_below_cost": True},
    priorities   = ["never_sell_below_cost", "clear_overstocked_items"],
)

COMPLIANCE_OBJ = AgentObjective(
    role         = "regulatory compliance",
    goal_summary = "ensure all transactions comply with tax and trade regulations",
    constraints  = {"block_restricted_countries": True, "apply_correct_vat": True},
    priorities   = ["compliance_first", "then_process_payment"],
)


# ══════════════════════════════════════════════════════════════════════
# CONSTRAINT PROPAGATOR
# ══════════════════════════════════════════════════════════════════════

def build_propagator() -> ConstraintPropagator:
    p = ConstraintPropagator()
    p._register("CHECK_STOCK", [
        TaskConstraint("product_id_known",
            lambda lkb: lkb.get_param("product_id") is not None)
    ])
    p._register("EVALUATE_OFFER", [
        TaskConstraint("stock_available",
            lambda lkb: lkb.get_param("in_stock", True) is True)
    ])
    p._register("FETCH_TAX", [
        TaskConstraint("agreed_price_positive",
            lambda lkb: (lkb.get_param("agreed_price") or 0) > 0)
    ])
    return p


# ══════════════════════════════════════════════════════════════════════
# TRIGGER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def buyer_trigger(var, val):      return var == "product_id"     and val is not None
def seller_trigger(var, val):     return var == "offered_price"  and val is not None
def compliance_trigger(var, val): return var == "payment_status" and val == "AUTHORISED"


# ══════════════════════════════════════════════════════════════════════
# BUILD CREW
# ══════════════════════════════════════════════════════════════════════

def build_crew(scenario: dict) -> tuple:
    pid            = scenario["product_id"]
    buyer_country  = scenario.get("buyer_country",  "LK")
    buyer_currency = scenario.get("buyer_currency", "LKR")

    # ── Each agent gets its OWN CommunicationModule instance ──────────
    # A shared instance means set_agent_context() is called 3 times and
    # the last agent (compliance) overwrites the tool registry for all —
    # so the seller evaluates incoming CFPs against compliance's tools.
    comm_buyer      = CommunicationModule(api_key=GEMINI_KEY, model_id=GEMINI_MODEL)
    comm_seller     = CommunicationModule(api_key=GEMINI_KEY, model_id=GEMINI_MODEL)
    comm_compliance = CommunicationModule(api_key=GEMINI_KEY, model_id=GEMINI_MODEL)

    propagator = build_propagator()
    crew       = AgentCrew()

    # ── LKBs ──────────────────────────────────────────────────────────
    lkb_buyer = LocalKnowledgeBase("BUYER_AGENT", {
        "product_id":    pid,
        "buyer_country": buyer_country,
        "buyer_currency":buyer_currency,
        "offer_pct":     scenario.get("offer_pct", 0.82),
    })
    lkb_seller = LocalKnowledgeBase("SELLER_AGENT", {
        "product_id":    pid,
        "buyer_country": buyer_country,
    })
    lkb_compliance = LocalKnowledgeBase("COMPLIANCE_AGENT", {
        "buyer_country": buyer_country,
    })

    # ── ConstraintLearner on buyer ────────────────────────────────────
    learner = ConstraintLearner(lkb_buyer, agent_id="BUYER_AGENT", max_snapshots=20)

    # ── Agents ────────────────────────────────────────────────────────
    buyer = Agent(
        ID           = "BUYER_AGENT",
        lkb          = lkb_buyer,
        methods      = buyer_methods,
        operators    = buyer_operators,
        trigger_func = buyer_trigger,
        comm_module  = comm_buyer,
        propagator   = propagator,
        learner      = learner,
        objective    = BUYER_OBJ,
    )
    buyer.observer.subscribe("product_id", "INITIATE_PURCHASE")

    seller = Agent(
        ID           = "SELLER_AGENT",
        lkb          = lkb_seller,
        methods      = seller_methods,
        operators    = seller_operators,
        trigger_func = seller_trigger,
        comm_module  = comm_seller,
        propagator   = propagator,
        objective    = SELLER_OBJ,
    )
    seller.observer.subscribe("offered_price", "EVALUATE_PURCHASE_REQUEST")

    compliance = Agent(
        ID           = "COMPLIANCE_AGENT",
        lkb          = lkb_compliance,
        methods      = compliance_methods,
        operators    = compliance_operators,
        trigger_func = compliance_trigger,
        comm_module  = comm_compliance,
        objective    = COMPLIANCE_OBJ,
    )
    compliance.observer.subscribe("payment_status", "RUN_COMPLIANCE_CHECKS")

    for agent in [buyer, seller, compliance]:
        crew.add_agent(agent)

    buyer.crew  = crew
    seller.crew = crew
    compliance.crew = crew

    return crew, {"BUYER": lkb_buyer, "SELLER": lkb_seller,
                  "COMPLIANCE": lkb_compliance}


# ══════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════

async def run(scenario: dict) -> dict:
    global_trace.clear_all()
    crew, lkbs = build_crew(scenario)

    # Single trigger: update product_id on BUYER's LKB
    # This fires buyer_trigger → Observer → evaluate_and_trigger
    # → INITIATE_PURCHASE → FETCH_PRODUCT → COMPUTE_OFFER
    # → REQUEST_SELLER → SELLER evaluates autonomously
    # → REQUEST_COMPLIANCE → COMPLIANCE runs tax + trade check
    await crew.agents["BUYER_AGENT"].observer.on_update_received(
        "product_id", scenario["product_id"]
    )

    return {
        "logs":         global_trace.get_all_logs(),
        "graph":        global_trace.get_graph_json(),
        "buyer_lkb":    lkbs["BUYER"].get_all(),
        "seller_lkb":   lkbs["SELLER"].get_all(),
        "compliance_lkb": lkbs["COMPLIANCE"].get_all(),
    }


if __name__ == "__main__":
    result = asyncio.run(run({
        "product_id":     1,
        "buyer_country":  "LK",
        "buyer_currency": "LKR",
        "offer_pct":      0.82,
    }))
    print("\n=== BUYER LKB ===")
    for k, v in result["buyer_lkb"].items():
        if not str(k).startswith("acl:"):
            print(f"  {k}: {v}")
    print("\n=== SELLER LKB ===")
    for k, v in result["seller_lkb"].items():
        if not str(k).startswith("acl:"):
            print(f"  {k}: {v}")
    print("\n=== COMPLIANCE LKB ===")
    for k, v in result["compliance_lkb"].items():
        if not str(k).startswith("acl:"):
            print(f"  {k}: {v}")
    print(f"\n=== LOGS ({len(result['logs'])}) ===")
    for log in result["logs"][-15:]:
        # TraceLogger stores keys: "agent", "text", "timestamp"
        print(f"  [{log.get('agent','?')}] {log.get('text','')}")