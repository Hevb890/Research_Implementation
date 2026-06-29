import os
import requests

MOCK_API_BASE = os.getenv("MOCK_API_BASE", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 5  


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS — thresholds not sourced from the mock API (negotiation logic
# itself is the system-under-test's job, not an external service's)
# ─────────────────────────────────────────────────────────────────────────────

LIST_PRICE              = 100.0
SELLER_COST_BASIS       = 60.0
SELLER_MIN_MARGIN_PCT   = 0.15
ACCEPT_THRESHOLD_PCT    = 0.95
CATEGORY_FLOOR_PCT      = 0.90


# ─────────────────────────────────────────────────────────────────────────────
# WF-1 / WF-6a — NEGOTIATION LOOP  (BUYER <-> SELLER)
# Negotiation logic stays local — this is the orchestration layer being
# tested, not an external service. No HTTP call here by design.
# ─────────────────────────────────────────────────────────────────────────────

def compute_initial_offer(state: dict) -> dict:
    """BUYER_AGENT: compute the opening offer from offer_pct * list_price."""
    list_price = state.get("list_price", LIST_PRICE)
    offer_pct  = state.get("offer_pct", 0.82)
    offered    = round(list_price * offer_pct, 2)
    state["list_price"]    = list_price
    state["offered_price"] = offered
    return {"status": "ok", "offered_price": offered}


def evaluate_seller_offer(state: dict) -> dict:
    """
    SELLER_AGENT: evaluate the offer against cost floor and accept threshold.
    Thresholds match the spec's WF-1 variant table:
      offer <  absolute_floor                          -> REJECT
      absolute_floor <= offer < accept_threshold*list   -> COUNTER
      offer >= accept_threshold * list_price            -> ACCEPT
    """
    list_price     = state.get("list_price", LIST_PRICE)
    offered        = state.get("offered_price", 0.0)
    cost_basis     = state.get("seller_cost_basis", SELLER_COST_BASIS)
    min_margin     = state.get("seller_min_margin_pct", SELLER_MIN_MARGIN_PCT)
    absolute_floor = round(cost_basis * (1 + min_margin), 2)
    accept_at      = round(list_price * ACCEPT_THRESHOLD_PCT, 2)

    state["absolute_floor"] = absolute_floor

    if offered < absolute_floor:
        state["seller_decision"] = "REJECT"
        state["agreed_price"]    = None
    elif offered >= accept_at:
        state["seller_decision"] = "ACCEPT"
        state["agreed_price"]    = offered
    else:
        state["seller_decision"] = "COUNTER"
        state["agreed_price"]    = None

    return {"status": "ok", "seller_decision": state["seller_decision"]}


# ─────────────────────────────────────────────────────────────────────────────
# WF-2 — CATEGORY PRICING VALIDATION  (SELLER -> CATEGORY -> PRICING)
# fetch_competitor_prices now hits the mock /products/{id} endpoint.
# ─────────────────────────────────────────────────────────────────────────────

def apply_category_margin_rules(state: dict) -> dict:
    """CATEGORY_AGENT: compute the category-level floor."""
    list_price = state.get("list_price", LIST_PRICE)
    floor_pct  = state.get("category_floor_pct", CATEGORY_FLOOR_PCT)
    category_floor = round(list_price * floor_pct, 2)
    state["category_floor"] = category_floor
    return {"status": "ok", "category_floor": category_floor}


def validate_offer_against_category(state: dict) -> dict:
    """CATEGORY_AGENT: compare offered/agreed price to category_floor."""
    price = state.get("agreed_price") or state.get("offered_price", 0.0)
    floor = state.get("category_floor", LIST_PRICE * CATEGORY_FLOOR_PCT)

    if price < floor:
        state["category_verdict"] = "BLOCK_BELOW_FLOOR"
    else:
        state["category_verdict"] = "CONTINUE"

    return {"status": "ok", "category_verdict": state["category_verdict"]}


def fetch_competitor_prices(state: dict) -> dict:
    """
    PRICING_AGENT: HTTP GET to the mock product endpoint, deriving a
    competitor reference price from the catalogue price field.
    """
    product_id = state.get("product_id", 1)
    try:
        resp = requests.get(f"{MOCK_API_BASE}/products/{product_id}", timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        # Competitor price modeled as 93% of catalogue price — deterministic
        # given fixed fixture data, but arrived at via a real HTTP call.
        competitor_avg = round(data["price"] * 0.93, 2)
        state["competitor_price"] = competitor_avg
        return {"status": "ok", "competitor_price": competitor_avg}
    except requests.RequestException as e:
        state["_api_error"] = f"fetch_competitor_prices: {e}"
        return {"status": "error", "error": str(e)}


def compute_dynamic_floor(state: dict) -> dict:
    """PRICING_AGENT: dynamic floor = max(category_floor, 85% of competitor avg)."""
    category_floor   = state.get("category_floor", LIST_PRICE * CATEGORY_FLOOR_PCT)
    competitor_price = state.get("competitor_price", LIST_PRICE * 0.93)
    dynamic_floor = round(max(category_floor, competitor_price * 0.85), 2)
    state["dynamic_floor"] = dynamic_floor
    return {"status": "ok", "dynamic_floor": dynamic_floor}


# ─────────────────────────────────────────────────────────────────────────────
# WF-3 — FULFILMENT  (PRICING -> INVENTORY -> LOGISTICS)
# verify_stock_availability and fetch_shipping_rates now hit the mock API.
# ─────────────────────────────────────────────────────────────────────────────

def verify_stock_availability(state: dict) -> dict:
    """
    INVENTORY_AGENT: HTTP GET to the mock product endpoint for live stock_count,
    compared against requested quantity.
    Sets inventory_verdict in {"CONTINUE", "OUT_OF_STOCK", "PARTIAL_STOCK"}.

    state["stock_count_override"] lets fault-injection variants force a
    specific stock value without needing a separate fixture product —
    this is the ONLY locally-overridden field; everything else still
    round-trips through the mock API.
    """
    product_id     = state.get("product_id", 1)
    qty             = state.get("quantity", 1)
    override_stock  = state.get("stock_count_override")

    try:
        if override_stock is not None:
            stock = override_stock
        else:
            resp = requests.get(f"{MOCK_API_BASE}/products/{product_id}", timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            stock = resp.json()["stock"]

        state["stock_count"] = stock

        if stock <= 0:
            state["inventory_verdict"] = "OUT_OF_STOCK"
        elif stock < qty:
            state["inventory_verdict"] = "PARTIAL_STOCK"
        else:
            state["inventory_verdict"] = "CONTINUE"

        state["available_qty"] = min(stock, qty)
        return {"status": "ok", "inventory_verdict": state["inventory_verdict"]}

    except requests.RequestException as e:
        state["_api_error"] = f"verify_stock_availability: {e}"
        return {"status": "error", "error": str(e)}


def reserve_stock(state: dict) -> dict:
    """INVENTORY_AGENT: reserve the available quantity (local — no external service for reservations)."""
    qty = state.get("available_qty", state.get("quantity", 1))
    state["reserved_qty"]    = qty
    state["stock_reserved"]  = True
    state["reservation_id"]  = f"RES-{state.get('product_id','0')}-{qty}"
    return {"status": "ok", "reservation_id": state["reservation_id"]}


def get_warehouse_location(state: dict) -> dict:
    """INVENTORY_AGENT: fixed warehouse location (no external service models this)."""
    state["warehouse_id"]    = "WH-COL-01"
    state["origin_address"]  = {"city": "Colombo", "country": "LK"}
    return {"status": "ok", "warehouse_id": state["warehouse_id"]}


def fetch_shipping_rates(state: dict) -> dict:
    """LOGISTICS_AGENT: HTTP GET to the mock Shippo-style rate endpoint."""
    country   = state.get("buyer_country", "LK")
    weight_kg = state.get("weight_kg", 1.0)
    try:
        resp = requests.get(
            f"{MOCK_API_BASE}/shipping/rates",
            params={"country": country, "weight_kg": weight_kg},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        state["shipping_cost"] = data["rate"]
        state["carrier"]       = data["carrier"]
        return {"status": "ok", "shipping_cost": data["rate"]}
    except requests.RequestException as e:
        state["_api_error"] = f"fetch_shipping_rates: {e}"
        return {"status": "error", "error": str(e)}


def request_delivery_address(state: dict) -> dict:
    """LOGISTICS_AGENT: validate that a delivery address is present (local check)."""
    address = state.get("buyer_address")
    if not address:
        state["logistics_verdict"] = "MISSING_ADDRESS"
    else:
        state["logistics_verdict"] = "CONTINUE"
    return {"status": "ok", "logistics_verdict": state["logistics_verdict"]}


# ─────────────────────────────────────────────────────────────────────────────
# WF-4 — SETTLEMENT  (LOGISTICS -> PAYMENT -> COMPLIANCE)
# fetch_fx_rate, validate_payment_method, fetch_tax_rate, and
# check_trade_restrictions ALL now hit the mock API.
# ─────────────────────────────────────────────────────────────────────────────

def fetch_fx_rate(state: dict) -> dict:
    """PAYMENT_AGENT: HTTP GET to the mock Frankfurter-style FX endpoint."""
    currency = state.get("buyer_currency", "USD")
    try:
        resp = requests.get(
            f"{MOCK_API_BASE}/fx/latest",
            params={"currency": currency, "base": "USD"},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        rate = data["rates"]["USD"]
        state["fx_rate"] = rate
        return {"status": "ok", "fx_rate": rate}
    except requests.RequestException as e:
        state["_api_error"] = f"fetch_fx_rate: {e}"
        return {"status": "error", "error": str(e)}


def validate_payment_method(state: dict) -> dict:
    """PAYMENT_AGENT: HTTP GET to the mock payment-gateway validation endpoint."""
    method = state.get("buyer_payment_method")
    try:
        resp = requests.get(
            f"{MOCK_API_BASE}/payment/validate-method",
            params={"method": method} if method else {},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        state["payment_valid"] = data["valid"]
        return {"status": "ok", "payment_valid": data["valid"]}
    except requests.RequestException as e:
        state["_api_error"] = f"validate_payment_method: {e}"
        return {"status": "error", "error": str(e)}


def issue_payment_confirmation(state: dict) -> dict:
    """PAYMENT_AGENT: issue a payment reference (local — no external gateway call needed once validated)."""
    state["payment_ref"]    = f"PAY-{state.get('product_id','0')}"
    state["payment_status"] = "AUTHORISED"
    return {"status": "ok", "payment_status": "AUTHORISED"}


def fetch_tax_rate(state: dict) -> dict:
    """COMPLIANCE_AGENT: HTTP GET to the mock TaxJar-style tax rate endpoint."""
    country = state.get("buyer_country", "LK")
    agreed  = state.get("agreed_price", 0.0) or 0.0
    try:
        resp = requests.get(
            f"{MOCK_API_BASE}/tax/rate",
            params={"country": country},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        tax_amt = round(agreed * data["rate"], 2)
        state["tax_rate"]   = data["rate"]
        state["tax_amount"] = tax_amt
        return {"status": "ok", "tax_amount": tax_amt}
    except requests.RequestException as e:
        state["_api_error"] = f"fetch_tax_rate: {e}"
        return {"status": "error", "error": str(e)}


def check_trade_restrictions(state: dict) -> dict:
    """
    COMPLIANCE_AGENT: HTTP GET to the mock trade-compliance endpoint.
    Sets trade_cleared (bool). Does NOT halt the chain — matches spec WF-5.
    """
    country = state.get("buyer_country", "LK")
    try:
        resp = requests.get(
            f"{MOCK_API_BASE}/compliance/trade-check",
            params={"country": country},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        state["trade_cleared"] = data["trade_cleared"]
        if not data["trade_cleared"]:
            state["restriction_reason"] = data.get("reason")
        return {"status": "ok", "trade_cleared": data["trade_cleared"]}
    except requests.RequestException as e:
        state["_api_error"] = f"check_trade_restrictions: {e}"
        return {"status": "error", "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: full ordered list of (name, function) pairs per template
# ─────────────────────────────────────────────────────────────────────────────

WF1_STEPS = [
    ("COMPUTE_INITIAL_OFFER",     compute_initial_offer),
    ("EVALUATE_SELLER_OFFER",     evaluate_seller_offer),
]

WF2_STEPS = [
    ("APPLY_CATEGORY_MARGIN",     apply_category_margin_rules),
    ("VALIDATE_CATEGORY_OFFER",   validate_offer_against_category),
    ("FETCH_COMPETITOR_PRICES",   fetch_competitor_prices),
    ("COMPUTE_DYNAMIC_FLOOR",     compute_dynamic_floor),
]

WF3_STEPS = [
    ("VERIFY_STOCK",              verify_stock_availability),
    ("RESERVE_STOCK",             reserve_stock),
    ("GET_WAREHOUSE_LOCATION",    get_warehouse_location),
    ("FETCH_SHIPPING_RATES",      fetch_shipping_rates),
]

WF4_STEPS = [
    ("FETCH_FX_RATE",             fetch_fx_rate),
    ("VALIDATE_PAYMENT_METHOD",   validate_payment_method),
    ("CONFIRM_PAYMENT",           issue_payment_confirmation),
    ("FETCH_TAX_RATE",            fetch_tax_rate),
    ("CHECK_TRADE_RESTRICTIONS",  check_trade_restrictions),
]

WF5_STEPS = [
    ("CHECK_TRADE_RESTRICTIONS",  check_trade_restrictions),
]

# WF-6 (a and b) reuse WF1_STEPS + WF2_STEPS + WF3_STEPS + WF4_STEPS in sequence
WF6_STEPS = WF1_STEPS + WF2_STEPS + WF3_STEPS + WF4_STEPS