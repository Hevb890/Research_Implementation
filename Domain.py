import requests
import datetime
import uuid
import os
from Agent.Core.HTN_Elements import Capability, Method, Operator
from Agent.Modules.Local_Knowledge import LocalKnowledgeBase
from Agent.Modules.Communication_Module import CommunicationModule
from Agent.Agent_Entity import Agent
from Agent.Agent_Crew import AgentCrew
from dotenv import load_dotenv

load_dotenv()

DUMMYJSON = os.getenv("DUMMYJSON_BASE")
SHIPPO_KEY = os.getenv("GO_SHIPPO_API_KEY")
TAXJAR_KEY = os.getenv("TAXJAR_API_TOKEN")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL_ID")

FRANKFURTER_BASE   = "https://api.frankfurter.dev"
RESTCOUNTRIES_BASE = "https://restcountries.com/v3.1"
SHIPPO_BASE        = "https://api.goshippo.com"
TAXJAR_BASE        = "https://api.taxjar.com/v2"


# FRANKFURTER_ENDPOINT = "https://api.frankfurter.dev/v2/"
# GO_SHIPOO_API_KEY = "shippo_test_ca6ddac2f3558c0d51f7dfd4e80fb1648a09bc2f"
# TAXJAR_API_TOKEN = "a5cbce54c820073efa29ee20c40f4921"
# RESTCOUNTRIES_ENDPOINT = "https://restcountries.com/v3.1"

# STATIC LOOKUP TABLES

VAT_RATES = {
    "LK": 0.18, "US":0.08, "GB":0.20, "DE":0.19, "FR":0.20, "AU":0.10, "IN": 0.18, "SG": 0.09, "AE":0.05, "JP":0.10
}

DEFAULT_VAT = 0.15

SHIPPING_RATES = {
    "LK":5.0, "IN":8.0, "SG":12.0, "AE":15.0, "GB":18.0, "DE":18.0, "FR":18.0, "AU":20.0, "US":22.0, "JP":16.0
}

DEFAULT_SHIPPING = 20.0

TRADE_RESTRICTIONS = {
    "US": ["weapons", "chemicals", "explosives"],
    "EU": ["weapons", "explosives"],
    "CN": ["weapons", "encryption-devices"],
    "RU": ["electronics", "weapons"]
}

CATEGORY_MAP = {
    "smartphones": "Electronics", "laptops": "Electronics", "tablets": "Electronics", "mobile-accessories": "Electronics",
    "mens-shirts": "Clothing", "womens-dresses": "Clothing", "tops": "Clothing",
    "mens-shoes": "Shoes", "womens-shoes": "Shoes",
    "womens-bags": "Accessories", "mens-watches": "Accessories", "womens-watches": "Accessories", "sunglasses": "Accessories",
    "furniture": "Furniture", "home-decoration": "Home",
    "kitchen-accessories": "Home", "groceries": "Groceries",
    "beauty": "Beauty", "fragrances": "Beauty", "skin-care": "Beauty",
    "sports-accessories": "Sports", "vehicle": "Automotive",
    "motorcycle": "Automotive",
}

CATEGORY_MARGINS = {
    "ELECTRONICS": 0.05, "Clothing": 0.40,  "Shoes": 0.30, "Accessories": 0.25, "Furniture": 0.35, "Home": 0.30, "Groceries": 0.10, "Beauty": 0.25, "Sports": 0.20, "Automative": 0.15, "General": 0.15
}

# Frankfurter doesn't cover some Asian currencies — static fallback
STATIC_FX = {
    "LKR": 320.0, "PKR": 278.0, "BDT": 110.0,
    "NPR": 133.0, "MMK": 2100.0,
}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – CAPABILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

# Buyer

def fetch_product_details(agent, context, **kwargs):
    product_id = agent.lkb.get_param("product_id")

    try:
        response = requests.get(f"{DUMMYJSON}/products/{product_id}", timeout=8)
        response.raise_for_status()
        data = response.json()
        raw_category = data.get("category", "general")
        domain_category = CATEGORY_MAP.get(raw_category, "General")

        agent.lkb.update_param("list_price",      data.get("price", 0))
        agent.lkb.update_param("product_name",    data.get("title", "Unknown"))
        agent.lkb.update_param("category_name",   domain_category)
        agent.lkb.update_param("raw_category",    raw_category)
        agent.lkb.update_param("stock",           data.get("stock", 0))
        agent.lkb.update_param("discount_pct",    data.get("discountPercentage", 0))
        agent.lkb.update_param("weight_kg",       data.get("weight", 1.0))
        agent.lkb.update_param("brand",           data.get("brand", "Unknown"))
        agent.lkb.update_param("product_fetched", True)
        return {"status": "ok", "list_price": data.get("price"), "category": domain_category}
    except Exception as e:
        agent.lkb.update_param("product_fetched", False)
        agent.lkb.update_param("fetch_error", str(e))
        return {"status": "error", "reason": str(e)}

def compute_initial_offer(agent, context, **kwargs):
    list_price    = agent.lkb.get_param("list_price", 0)
    offer_pct     = agent.lkb.get_param("offer_percentage", 0.82)
    offered_price = round(list_price * offer_pct, 2)
    agent.lkb.update_param("offered_price",  offered_price)
    agent.lkb.update_param("offer_strategy", f"{int(offer_pct * 100)}% of list price")
    return {"status": "ok", "offered_price": offered_price}

def evaluate_final_deal(agent, context, **kwargs):
    offered       = agent.lkb.get_param("offered_price", 0)
    agreed        = agent.lkb.get_param("agreed_price",  offered)
    walk_away_pct = agent.lkb.get_param("walk_away_pct", 0.95)
    list_price    = agent.lkb.get_param("list_price", 0)
    walk_away     = round(list_price * walk_away_pct, 2)
    accepted      = agreed <= walk_away
 
    agent.lkb.update_param("deal_accepted", accepted)
    agent.lkb.update_param("deal_reason",
        f"Agreed ${agreed} {'within' if accepted else 'exceeds'} walk-away ${walk_away}")
    return {"status": "ok", "deal_accepted": accepted}


# Seller

def check_seller_inventory(agent, context, **kwargs):
    """
    Checks stock from internal override dict, or falls back to DummyJSON.
    Writes: stock_count, in_stock, warehouse_id.
    """
    product_id  = agent.lkb.get_param("product_id")
    override_db = agent.lkb.get_param("inventory_db", {})
    if str(product_id) in override_db:
        stock = override_db[str(product_id)]
    else:
        try:
            resp  = requests.get(f"{DUMMYJSON_BASE}/products/{product_id}", timeout=8)
            stock = resp.json().get("stock", 0)
        except Exception:
            stock = 0
 
    agent.lkb.update_param("stock_count",  stock)
    agent.lkb.update_param("in_stock",     stock > 0)
    agent.lkb.update_param("warehouse_id", "WH-COL-01")
    return {"status": "ok", "stock_count": stock}
 
 
def compute_seller_cost_price(agent, context, **kwargs):
    """
    Uses cost_db override if present, else estimates 60% of list price.
    Writes: cost_price, min_margin_pct, absolute_floor.
    """
    product_id = agent.lkb.get_param("product_id")
    cost_db    = agent.lkb.get_param("cost_db", {})
    cost_price = cost_db.get(str(product_id), 0)
    if cost_price == 0:
        cost_price = round(agent.lkb.get_param("list_price", 0) * 0.60, 2)
 
    min_margin     = agent.lkb.get_param("min_margin_pct", 0.15)
    absolute_floor = round(cost_price * (1 + min_margin), 2)
 
    agent.lkb.update_param("cost_price",      cost_price)
    agent.lkb.update_param("min_margin_pct",  min_margin)
    agent.lkb.update_param("absolute_floor",  absolute_floor)
    return {"status": "ok", "cost_price": cost_price, "floor": absolute_floor}
 
 
def evaluate_seller_offer(agent, context, **kwargs):
    """
    offered >= 95% of list → ACCEPT
    offered >= floor       → COUNTER at midpoint
    offered < floor        → REJECT, counter at floor
    """
    offered    = agent.lkb.get_param("offered_price", 0)
    floor      = agent.lkb.get_param("absolute_floor", 0)
    list_price = agent.lkb.get_param("list_price", 0)
 
    if offered >= list_price * 0.95:
        decision, counter = "ACCEPT", offered
    elif offered >= floor:
        decision = "COUNTER"
        counter  = round((offered + list_price) / 2, 2)
    else:
        decision, counter = "REJECT", floor
 
    agent.lkb.update_param("seller_decision", decision)
    agent.lkb.update_param("counter_price",   counter)
    agent.lkb.update_param("agreed_price",    counter if decision == "ACCEPT" else None)
    return {"status": "ok", "decision": decision, "counter": counter}

# Category

def apply_category_margin_rules(agent, context, **kwargs):
    """category_floor = list_price * (1 - margin)"""
    category   = agent.lkb.get_param("category_name", "General")
    list_price = agent.lkb.get_param("list_price", 0)
    margin     = CATEGORY_MARGINS.get(category, 0.15)
    floor      = round(list_price * (1 - margin), 2)
    agent.lkb.update_param("category_margin", margin)
    agent.lkb.update_param("category_floor",  floor)
    return {"status": "ok", "margin": margin, "floor": floor}
 
 
def validate_offer_against_category(agent, context, **kwargs):
    offered = agent.lkb.get_param("offered_price", 0)
    floor   = agent.lkb.get_param("category_floor", 0)
    valid   = offered >= floor
    agent.lkb.update_param("offer_valid",      valid)
    agent.lkb.update_param("category_verdict", "PASS" if valid else "FAIL")
    return {"status": "ok", "valid": valid}


# Pricing

def fetch_competitor_prices(agent, context, **kwargs):
    """
    GET https://dummyjson.com/products/category/{category}
    Computes average price across up to 10 products in the same category.
    Writes: competitor_price, market_position, competitor_count.
    """
    raw_category = agent.lkb.get_param("raw_category", "smartphones")
    offered      = agent.lkb.get_param("offered_price", 0)
    list_price   = agent.lkb.get_param("list_price", 0)
    try:
        url      = f"{DUMMYJSON}/products/category/{raw_category}?limit=10"
        resp     = requests.get(url, timeout=8)
        resp.raise_for_status()
        products = resp.json().get("products", [])
        prices   = [p["price"] for p in products if "price" in p]
        avg      = round(sum(prices) / len(prices), 2) if prices else list_price
 
        if offered >= avg:            position = "COMPETITIVE"
        elif offered >= avg * 0.90:   position = "SLIGHTLY_BELOW"
        else:                         position = "UNDERCUT"
 
        agent.lkb.update_param("competitor_price", avg)
        agent.lkb.update_param("market_position",  position)
        agent.lkb.update_param("competitor_count", len(prices))
        return {"status": "ok", "competitor_price": avg, "position": position}
    except Exception as e:
        agent.lkb.update_param("competitor_price", list_price)
        agent.lkb.update_param("market_position",  "UNKNOWN")
        return {"status": "fallback", "reason": str(e)}
 
 
def compute_dynamic_floor(agent, context, **kwargs):
    """dynamic_floor = max(category_floor, 85% of avg competitor price)"""
    cat_floor    = agent.lkb.get_param("category_floor",   0)
    comp_price   = agent.lkb.get_param("competitor_price",  0)
    comp_floor   = round(comp_price * 0.85, 2)
    dyn_floor    = max(cat_floor, comp_floor)
    agent.lkb.update_param("dynamic_floor", dyn_floor)
    agent.lkb.update_param("floor_reason",
        f"max(category_floor={cat_floor}, 85%_competitor={comp_floor})")
    return {"status": "ok", "dynamic_floor": dyn_floor}


# Inventory

def verify_stock_availability(agent, context, **kwargs):
    stock   = agent.lkb.get_param("stock_count", 0)
    qty     = agent.lkb.get_param("quantity",    1)
    avail   = stock >= qty
    agent.lkb.update_param("available",     avail)
    agent.lkb.update_param("available_qty", stock)
    agent.lkb.update_param("restock_days",  0 if avail else 7)
    return {"status": "ok", "available": avail}
 
 
def reserve_stock(agent, context, **kwargs):
    product_id = agent.lkb.get_param("product_id")
    qty        = agent.lkb.get_param("quantity", 1)
    res_id     = f"RES-{product_id}-{uuid.uuid4().hex[:6].upper()}"
    agent.lkb.update_param("reservation_id", res_id)
    agent.lkb.update_param("reserved_qty",   qty)
    agent.lkb.update_param("stock_reserved", True)
    return {"status": "ok", "reservation_id": res_id}
 
 
def get_warehouse_location(agent, context, **kwargs):
    agent.lkb.update_param("origin_address", {
        "name":    "Main Warehouse",
        "street1": "123 Industrial Zone, Peliyagoda",
        "city":    "Colombo", "state": "Western Province",
        "zip":     "00100",   "country": "LK",
    })
    return {"status": "ok", "warehouse": "WH-COL-01"}


# Logistics

def fetch_shipping_rates(agent, context, **kwargs):
    """
    Calls Shippo API to get real carrier rates for the shipment.
    POST https://api.goshippo.com/shipments/
    Falls back to flat-rate table if Shippo key not configured or call fails.
    Writes: shipping_cost, carrier, estimated_days, shipment_id.
    """
    origin        = agent.lkb.get_param("origin_address", {})
    destination   = agent.lkb.get_param("buyer_address",  {})
    weight_kg     = agent.lkb.get_param("weight_kg",      1.0)
    buyer_country = agent.lkb.get_param("buyer_country",  "LK")
 
    if SHIPPO_KEY and origin and destination:
        try:
            headers = {"Authorization": f"ShippoToken {SHIPPO_KEY}"}
            payload = {
                "address_from": origin,
                "address_to":   destination,
                "parcels": [{
                    "length": "20", "width": "15", "height": "10",
                    "distance_unit": "cm",
                    "weight": str(weight_kg),
                    "mass_unit": "kg",
                }],
                "async": False,
            }
            resp  = requests.post(f"{SHIPPO_BASE}/shipments/",
                                  json=payload, headers=headers, timeout=12)
            resp.raise_for_status()
            data  = resp.json()
            rates = data.get("rates", [])
 
            if rates:
                cheapest      = min(rates, key=lambda r: float(r.get("amount", 9999)))
                cost          = round(float(cheapest.get("amount", 0)), 2)
                carrier       = cheapest.get("provider", "Unknown")
                estimated_days= str(cheapest.get("estimated_days", "N/A"))
                shipment_id   = data.get("object_id", "N/A")
 
                agent.lkb.update_param("shipping_cost",   cost)
                agent.lkb.update_param("carrier",         carrier)
                agent.lkb.update_param("estimated_days",  estimated_days)
                agent.lkb.update_param("shipment_id",     shipment_id)
                agent.lkb.update_param("shipping_source", "shippo")
                return {"status": "ok", "shipping_cost": cost, "carrier": carrier}
        except Exception as e:
            agent.lkb.update_param("shippo_error", str(e))
            # fall through to flat-rate fallback
 
    # ── Flat-rate fallback ───────────────────────────────────────────────────
    cost    = SHIPPING_RATES.get(buyer_country, DEFAULT_SHIPPING)
    carrier = ("Lanka Speed Post" if cost <= 8
               else "DHL Express" if cost <= 15
               else "FedEx International")
 
    # Use RestCountries for region → delivery days estimate
    try:
        resp         = requests.get(f"{RESTCOUNTRIES_BASE}/alpha/{buyer_country}", timeout=6)
        country_data = resp.json()
        region       = (country_data[0].get("subregion", "Unknown")
                        if isinstance(country_data, list) else "Unknown")
    except Exception:
        region = "Unknown"
 
    days_map = {
        "South Asia": "2-4", "Southeast Asia": "4-7",
        "Western Europe": "7-10", "Eastern Europe": "8-12",
        "Northern America": "10-14", "Eastern Asia": "5-8",
        "Australia and New Zealand": "10-14",
    }
    estimated_days = days_map.get(region, "7-14")
 
    agent.lkb.update_param("shipping_cost",   cost)
    agent.lkb.update_param("carrier",         carrier)
    agent.lkb.update_param("estimated_days",  estimated_days)
    agent.lkb.update_param("shipping_source", "flat_rate_fallback")
    return {"status": "fallback", "shipping_cost": cost, "carrier": carrier}
 
 
def compute_total_landed_cost(agent, context, **kwargs):
    agreed   = agent.lkb.get_param("agreed_price",  0)
    shipping = agent.lkb.get_param("shipping_cost", 0)
    tax_amt  = agent.lkb.get_param("tax_amount",    0)
    landed   = round(agreed + shipping + tax_amt, 2)
    agent.lkb.update_param("landed_cost", landed)
    agent.lkb.update_param("cost_breakdown", {
        "product": agreed, "shipping": shipping,
        "tax": tax_amt,    "total": landed,
    })
    return {"status": "ok", "landed_cost": landed}
 
 
def generate_dispatch_order(agent, context, **kwargs):
    dispatch_id = f"DSP-{uuid.uuid4().hex[:8].upper()}"
    agent.lkb.update_param("dispatch_id",     dispatch_id)
    agent.lkb.update_param("dispatch_status", "CONFIRMED")
    agent.lkb.update_param("dispatch_ts",     datetime.datetime.utcnow().isoformat())
    return {"status": "ok", "dispatch_id": dispatch_id}


# Payment

def fetch_fx_rate(agent, context, **kwargs):
    """
    Frankfurter API (ECB data, no key):
      GET https://api.frankfurter.dev/v2/rates?base=USD&quotes={currency}
    Falls back to static table for currencies Frankfurter doesn't cover (e.g. LKR).
    Writes: fx_rate, local_currency, local_price, fx_source.
    """
    currency   = agent.lkb.get_param("buyer_currency", "LKR")
    agreed_usd = agent.lkb.get_param("agreed_price",   0)
 
    if currency in STATIC_FX:
        fx_rate     = STATIC_FX[currency]
        local_price = round(agreed_usd * fx_rate, 2)
        agent.lkb.update_param("fx_rate",        fx_rate)
        agent.lkb.update_param("local_currency",  currency)
        agent.lkb.update_param("local_price",     local_price)
        agent.lkb.update_param("fx_source",       "static_table")
        return {"status": "ok", "fx_rate": fx_rate, "local_price": local_price}
 
    try:
        resp = requests.get(f"{FRANKFURTER_BASE}/v2/rates",
                            params={"base": "USD", "quotes": currency}, timeout=6)
        resp.raise_for_status()
        fx_rate     = resp.json().get("rates", {}).get(currency, 1.0)
        local_price = round(agreed_usd * fx_rate, 2)
        agent.lkb.update_param("fx_rate",        fx_rate)
        agent.lkb.update_param("local_currency",  currency)
        agent.lkb.update_param("local_price",     local_price)
        agent.lkb.update_param("fx_source",       "frankfurter_ecb")
        return {"status": "ok", "fx_rate": fx_rate, "local_price": local_price}
    except Exception as e:
        agent.lkb.update_param("fx_rate",       1.0)
        agent.lkb.update_param("local_price",   agreed_usd)
        agent.lkb.update_param("fx_source",     "fallback_1:1")
        return {"status": "fallback", "reason": str(e)}
 
 
def validate_payment_method(agent, context, **kwargs):
    accepted = agent.lkb.get_param("accepted_payment_methods",
                                    ["VISA", "MASTERCARD", "PAYPAL", "AMEX"])
    method   = agent.lkb.get_param("buyer_payment_method", "VISA")
    valid    = method.upper() in [a.upper() for a in accepted]
    agent.lkb.update_param("payment_valid",  valid)
    agent.lkb.update_param("payment_method", method)
    return {"status": "ok", "valid": valid}
 
 
def issue_payment_confirmation(agent, context, **kwargs):
    ref = f"PAY-{uuid.uuid4().hex[:10].upper()}"
    agent.lkb.update_param("payment_ref",    ref)
    agent.lkb.update_param("payment_status", "AUTHORISED")
    return {"status": "ok", "payment_ref": ref}


# Compliance

def fetch_tax_rate(agent, context, **kwargs):
    """
    Calls TaxJar API for real VAT/sales-tax rates by country + zip.
    GET https://api.taxjar.com/v2/rates/{zip}?country={code}
    Falls back to static VAT_RATES table if key not configured or call fails.
    Writes: tax_rate, tax_amount, tax_jurisdiction, tax_source.
    """
    buyer_country = agent.lkb.get_param("buyer_country", "LK")
    buyer_zip     = agent.lkb.get_param("buyer_zip",     "00100")
    agreed_price  = agent.lkb.get_param("agreed_price",  0)
 
    if TAXJAR_KEY:
        try:
            headers = {"Authorization": f"Token token={TAXJAR_KEY}"}
            resp    = requests.get(
                f"{TAXJAR_BASE}/rates/{buyer_zip}",
                params={"country": buyer_country},
                headers=headers,
                timeout=8,
            )
            resp.raise_for_status()
            rate_data    = resp.json().get("rate", {})
            tax_rate     = float(rate_data.get("combined_rate", 0))
            jurisdiction = rate_data.get("country", buyer_country)
 
            # TaxJar returns 0 for some countries — fall back to static table
            if tax_rate == 0:
                tax_rate     = VAT_RATES.get(buyer_country, DEFAULT_VAT)
                tax_source   = "taxjar_zero_fallback_static"
            else:
                tax_source   = "taxjar_live"
 
            tax_amt = round(agreed_price * tax_rate, 2)
            agent.lkb.update_param("tax_rate",         tax_rate)
            agent.lkb.update_param("tax_amount",        tax_amt)
            agent.lkb.update_param("tax_jurisdiction",  jurisdiction)
            agent.lkb.update_param("tax_source",        tax_source)
            return {"status": "ok", "tax_rate": tax_rate, "tax_amount": tax_amt}
 
        except Exception as e:
            agent.lkb.update_param("taxjar_error", str(e))
            # fall through to static fallback
 
    # ── Static fallback ──────────────────────────────────────────────────────
    tax_rate = VAT_RATES.get(buyer_country, DEFAULT_VAT)
    tax_amt  = round(agreed_price * tax_rate, 2)
 
    try:
        resp         = requests.get(f"{RESTCOUNTRIES_BASE}/alpha/{buyer_country}", timeout=6)
        country_data = resp.json()
        jurisdiction = (country_data[0].get("name", {}).get("common", buyer_country)
                        if isinstance(country_data, list) else buyer_country)
    except Exception:
        jurisdiction = buyer_country
 
    agent.lkb.update_param("tax_rate",         tax_rate)
    agent.lkb.update_param("tax_amount",        tax_amt)
    agent.lkb.update_param("tax_jurisdiction",  jurisdiction)
    agent.lkb.update_param("tax_source",        "static_table_fallback")
    return {"status": "fallback", "tax_rate": tax_rate, "tax_amount": tax_amt}
 
 
def check_trade_restrictions(agent, context, **kwargs):
    buyer_country = agent.lkb.get_param("buyer_country",  "LK")
    category      = agent.lkb.get_param("category_name",  "General").lower()
    blocked       = [c.lower() for c in TRADE_RESTRICTIONS.get(buyer_country, [])]
    cleared       = category not in blocked
    agent.lkb.update_param("trade_cleared",     cleared)
    agent.lkb.update_param("restriction_reason",
        f"{category} restricted in {buyer_country}" if not cleared else "None")
    return {"status": "ok", "cleared": cleared}

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – CAPABILITIES
# ═══════════════════════════════════════════════════════════════════════════════
 
cap_fetch_product      = Capability("fetch_product_details",   fetch_product_details,          "dummyjson")
cap_compute_offer      = Capability("compute_initial_offer",   compute_initial_offer,           "internal")
cap_evaluate_deal      = Capability("evaluate_final_deal",     evaluate_final_deal,             "internal")
cap_check_inventory    = Capability("check_seller_inventory",  check_seller_inventory,          "dummyjson")
cap_cost_price         = Capability("compute_seller_cost",     compute_seller_cost_price,       "internal")
cap_evaluate_offer     = Capability("evaluate_seller_offer",   evaluate_seller_offer,           "internal")
cap_category_margin    = Capability("apply_category_margin",   apply_category_margin_rules,     "internal")
cap_validate_category  = Capability("validate_category_offer", validate_offer_against_category, "internal")
cap_competitor_prices  = Capability("fetch_competitor_prices", fetch_competitor_prices,         "dummyjson")
cap_dynamic_floor      = Capability("compute_dynamic_floor",   compute_dynamic_floor,           "internal")
cap_verify_stock       = Capability("verify_stock",            verify_stock_availability,       "internal")
cap_reserve_stock      = Capability("reserve_stock",           reserve_stock,                   "internal")
cap_warehouse_loc      = Capability("warehouse_location",      get_warehouse_location,          "internal")
cap_shipping_rates     = Capability("fetch_shipping_rates",    fetch_shipping_rates,            "shippo_api")
cap_landed_cost        = Capability("compute_landed_cost",     compute_total_landed_cost,       "internal")
cap_dispatch           = Capability("generate_dispatch",       generate_dispatch_order,         "internal")
cap_fx_rate            = Capability("fetch_fx_rate",           fetch_fx_rate,                   "frankfurter")
cap_payment_validation = Capability("validate_payment",        validate_payment_method,         "internal")
cap_payment_confirm    = Capability("confirm_payment",         issue_payment_confirmation,      "internal")
cap_tax_rate           = Capability("fetch_tax_rate",          fetch_tax_rate,                  "taxjar_api")
cap_trade_check        = Capability("check_trade",             check_trade_restrictions,        "trade_table")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – OPERATORS
# ═══════════════════════════════════════════════════════════════════════════════
 
op_fetch_product      = Operator("FETCH_PRODUCT_DETAILS",   cap_fetch_product)
op_compute_offer      = Operator("COMPUTE_INITIAL_OFFER",   cap_compute_offer)
op_evaluate_deal      = Operator("EVALUATE_FINAL_DEAL",     cap_evaluate_deal)
op_request_seller     = Operator("REQUEST_SELLER",          cap_compute_offer,
                                  params={"target_agent": "SELLER_AGENT",
                                          "intent": "evaluate buyer offer and check stock"})
op_check_inv          = Operator("CHECK_SELLER_INVENTORY",  cap_check_inventory)
op_cost_price         = Operator("COMPUTE_SELLER_COST",     cap_cost_price)
op_eval_offer         = Operator("EVALUATE_SELLER_OFFER",   cap_evaluate_offer)
op_request_category   = Operator("REQUEST_CATEGORY",        cap_evaluate_offer,
                                  params={"target_agent": "CATEGORY_AGENT",
                                          "intent": "validate offer against category pricing rules"})
op_category_margin    = Operator("APPLY_CATEGORY_MARGIN",   cap_category_margin)
op_validate_cat       = Operator("VALIDATE_CATEGORY_OFFER", cap_validate_category)
op_request_pricing    = Operator("REQUEST_PRICING",         cap_validate_category,
                                  params={"target_agent": "PRICING_AGENT",
                                          "intent": "compute dynamic price floor from competitor data"})
op_competitor         = Operator("FETCH_COMPETITOR_PRICES", cap_competitor_prices)
op_dynamic_floor      = Operator("COMPUTE_DYNAMIC_FLOOR",   cap_dynamic_floor)
op_request_inventory  = Operator("REQUEST_INVENTORY",       cap_dynamic_floor,
                                  params={"target_agent": "INVENTORY_AGENT",
                                          "intent": "verify stock and reserve units"})
op_verify_stock       = Operator("VERIFY_STOCK",            cap_verify_stock)
op_reserve            = Operator("RESERVE_STOCK",           cap_reserve_stock)
op_warehouse          = Operator("GET_WAREHOUSE_LOCATION",  cap_warehouse_loc)
op_request_logistics  = Operator("REQUEST_LOGISTICS",       cap_warehouse_loc,
                                  params={"target_agent": "LOGISTICS_AGENT",
                                          "intent": "get shipping quote and generate dispatch"})
op_shipping_rates     = Operator("FETCH_SHIPPING_RATES",    cap_shipping_rates)
op_landed_cost        = Operator("COMPUTE_LANDED_COST",     cap_landed_cost)
op_dispatch           = Operator("GENERATE_DISPATCH",       cap_dispatch)
op_request_payment    = Operator("REQUEST_PAYMENT",         cap_dispatch,
                                  params={"target_agent": "PAYMENT_AGENT",
                                          "intent": "validate payment method and convert currency"})
op_fx_rate            = Operator("FETCH_FX_RATE",           cap_fx_rate)
op_validate_payment   = Operator("VALIDATE_PAYMENT_METHOD", cap_payment_validation)
op_confirm_payment    = Operator("CONFIRM_PAYMENT",         cap_payment_confirm)
op_request_compliance = Operator("REQUEST_COMPLIANCE",      cap_payment_confirm,
                                  params={"target_agent": "COMPLIANCE_AGENT",
                                          "intent": "check trade restrictions and tax obligations"})
op_tax_rate           = Operator("FETCH_TAX_RATE",          cap_tax_rate)
op_trade_check        = Operator("CHECK_TRADE_RESTRICTIONS",cap_trade_check)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – METHODS
# ═══════════════════════════════════════════════════════════════════════════════
 
buyer_methods = {
    "INITIATE_PURCHASE": [
        Method("standard_purchase_flow", "INITIATE_PURCHASE",
               ["FETCH_PRODUCT_DETAILS", "COMPUTE_INITIAL_OFFER",
                "REQUEST_SELLER", "EVALUATE_FINAL_DEAL"],
               lambda lkb: lkb.get_param("product_id") is not None,
               "Fetch product from DummyJSON, open at 82%, negotiate with SELLER, evaluate deal."),
        Method("direct_list_price", "INITIATE_PURCHASE",
               ["FETCH_PRODUCT_DETAILS", "EVALUATE_FINAL_DEAL"],
               lambda lkb: lkb.get_param("buy_at_list_price", False),
               "Accept list price without negotiation."),
    ]
}
buyer_operators = {
    "FETCH_PRODUCT_DETAILS": op_fetch_product,
    "COMPUTE_INITIAL_OFFER": op_compute_offer,
    "REQUEST_SELLER":        op_request_seller,
    "EVALUATE_FINAL_DEAL":   op_evaluate_deal,
}
 
seller_methods = {
    "EVALUATE_PURCHASE_REQUEST": [
        Method("full_evaluation", "EVALUATE_PURCHASE_REQUEST",
               ["CHECK_SELLER_INVENTORY", "COMPUTE_SELLER_COST",
                "EVALUATE_SELLER_OFFER", "REQUEST_CATEGORY"],
               lambda lkb: lkb.get_param("product_id") is not None,
               "Check stock, compute cost floor, evaluate offer, pass to CATEGORY."),
        Method("out_of_stock", "EVALUATE_PURCHASE_REQUEST",
               ["CHECK_SELLER_INVENTORY"],
               lambda lkb: lkb.get_param("in_stock", True) is False,
               "Reject immediately if out of stock."),
    ]
}
seller_operators = {
    "CHECK_SELLER_INVENTORY": op_check_inv,
    "COMPUTE_SELLER_COST":    op_cost_price,
    "EVALUATE_SELLER_OFFER":  op_eval_offer,
    "REQUEST_CATEGORY":       op_request_category,
}
 
category_methods = {
    "VALIDATE_CATEGORY_PRICING": [
        Method("apply_and_validate", "VALIDATE_CATEGORY_PRICING",
               ["APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER", "REQUEST_PRICING"],
               lambda lkb: lkb.get_param("category_name") is not None,
               "Apply margin rules, validate offer, delegate to PRICING."),
        Method("block_below_floor", "VALIDATE_CATEGORY_PRICING",
               ["APPLY_CATEGORY_MARGIN", "VALIDATE_CATEGORY_OFFER"],
               lambda lkb: (lkb.get_param("offered_price", 0) <
                             lkb.get_param("category_floor", float("inf"))),
               "Block offers below category floor without forwarding."),
    ]
}
category_operators = {
    "APPLY_CATEGORY_MARGIN":   op_category_margin,
    "VALIDATE_CATEGORY_OFFER": op_validate_cat,
    "REQUEST_PRICING":         op_request_pricing,
}
 
pricing_methods = {
    "SET_DYNAMIC_FLOOR": [
        Method("competitor_based", "SET_DYNAMIC_FLOOR",
               ["FETCH_COMPETITOR_PRICES", "COMPUTE_DYNAMIC_FLOOR", "REQUEST_INVENTORY"],
               lambda lkb: lkb.get_param("raw_category") is not None,
               "Fetch DummyJSON category avg, compute floor, delegate to INVENTORY."),
        Method("fallback_floor", "SET_DYNAMIC_FLOOR",
               ["COMPUTE_DYNAMIC_FLOOR", "REQUEST_INVENTORY"],
               lambda lkb: lkb.get_param("raw_category") is None,
               "Fallback: use only category floor when raw_category unknown."),
    ]
}
pricing_operators = {
    "FETCH_COMPETITOR_PRICES": op_competitor,
    "COMPUTE_DYNAMIC_FLOOR":   op_dynamic_floor,
    "REQUEST_INVENTORY":       op_request_inventory,
}
 
inventory_methods = {
    "PROCESS_INVENTORY_REQUEST": [
        Method("verify_and_reserve", "PROCESS_INVENTORY_REQUEST",
               ["VERIFY_STOCK", "RESERVE_STOCK",
                "GET_WAREHOUSE_LOCATION", "REQUEST_LOGISTICS"],
               lambda lkb: lkb.get_param("available", True),
               "Verify stock, soft-reserve, get warehouse, delegate to LOGISTICS."),
        Method("out_of_stock", "PROCESS_INVENTORY_REQUEST",
               ["VERIFY_STOCK"],
               lambda lkb: not lkb.get_param("available", True),
               "Report out-of-stock with restock lead time."),
    ]
}
inventory_operators = {
    "VERIFY_STOCK":           op_verify_stock,
    "RESERVE_STOCK":          op_reserve,
    "GET_WAREHOUSE_LOCATION": op_warehouse,
    "REQUEST_LOGISTICS":      op_request_logistics,
}
 
logistics_methods = {
    "ARRANGE_SHIPMENT": [
        Method("full_with_payment", "ARRANGE_SHIPMENT",
               ["FETCH_SHIPPING_RATES", "COMPUTE_LANDED_COST",
                "GENERATE_DISPATCH", "REQUEST_PAYMENT"],
               lambda lkb: lkb.get_param("origin_address") is not None,
               "Get rate, compute landed cost, generate dispatch, delegate to PAYMENT."),
        Method("local_only", "ARRANGE_SHIPMENT",
               ["FETCH_SHIPPING_RATES", "COMPUTE_LANDED_COST", "GENERATE_DISPATCH"],
               lambda lkb: (lkb.get_param("buyer_country", "LK") == "LK" and
                             lkb.get_param("skip_payment_agent", False)),
               "Local delivery only, skips PAYMENT_AGENT."),
    ]
}
logistics_operators = {
    "FETCH_SHIPPING_RATES": op_shipping_rates,
    "COMPUTE_LANDED_COST":  op_landed_cost,
    "GENERATE_DISPATCH":    op_dispatch,
    "REQUEST_PAYMENT":      op_request_payment,
}
 
payment_methods = {
    "PROCESS_PAYMENT": [
        Method("fx_and_authorise", "PROCESS_PAYMENT",
               ["FETCH_FX_RATE", "VALIDATE_PAYMENT_METHOD",
                "CONFIRM_PAYMENT", "REQUEST_COMPLIANCE"],
               lambda lkb: lkb.get_param("agreed_price", 0) > 0,
               "FX from Frankfurter, validate method, authorise, delegate to COMPLIANCE."),
        Method("payment_rejected", "PROCESS_PAYMENT",
               ["VALIDATE_PAYMENT_METHOD"],
               lambda lkb: not lkb.get_param("payment_valid", True),
               "Reject immediately if payment method not accepted."),
    ]
}
payment_operators = {
    "FETCH_FX_RATE":           op_fx_rate,
    "VALIDATE_PAYMENT_METHOD": op_validate_payment,
    "CONFIRM_PAYMENT":         op_confirm_payment,
    "REQUEST_COMPLIANCE":      op_request_compliance,
}
 
compliance_methods = {
    "RUN_COMPLIANCE_CHECKS": [
        Method("full_compliance", "RUN_COMPLIANCE_CHECKS",
               ["FETCH_TAX_RATE", "CHECK_TRADE_RESTRICTIONS"],
               lambda lkb: lkb.get_param("buyer_country") is not None,
               "VAT from static table + RestCountries name, check trade restrictions."),
    ]
}
compliance_operators = {
    "FETCH_TAX_RATE":           op_tax_rate,
    "CHECK_TRADE_RESTRICTIONS": op_trade_check,
}



# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 – LOCAL KNOWLEDGE BASES
# ═══════════════════════════════════════════════════════════════════════════════
 
def build_lkbs(scenario: dict) -> dict:
    print(scenario)

    pid            = str(scenario["product_id"])
    qty            = scenario.get("quantity",       1)
    buyer_currency = scenario.get("buyer_currency", "LKR")
    buyer_country  = scenario.get("buyer_country",  "LK")
 
    return {
        "BUYER_AGENT": LocalKnowledgeBase("BUYER_AGENT", {
            "product_id":           pid,
            "quantity":             qty,
            "offer_percentage":     scenario.get("offer_pct",     0.82),
            "walk_away_pct":        scenario.get("walk_away_pct", 0.95),
            "buyer_currency":       buyer_currency,
            "buyer_country":        buyer_country,
            "buyer_payment_method": scenario.get("buyer_payment", "VISA"),
        }),
        "SELLER_AGENT": LocalKnowledgeBase("SELLER_AGENT", {
            "product_id":     pid,  "quantity":       qty,
            "inventory_db":   scenario.get("inventory_db", {}),
            "cost_db":        scenario.get("cost_db",      {}),
            "min_margin_pct": 0.15,
        }),
        "CATEGORY_AGENT":   LocalKnowledgeBase("CATEGORY_AGENT",   {"product_id": pid, "quantity": qty}),
        "PRICING_AGENT":    LocalKnowledgeBase("PRICING_AGENT",    {"product_id": pid, "quantity": qty}),
        "INVENTORY_AGENT":  LocalKnowledgeBase("INVENTORY_AGENT",  {
            "product_id": pid, "quantity": qty,
            "inventory_db": scenario.get("inventory_db", {}),
        }),
        "LOGISTICS_AGENT":  LocalKnowledgeBase("LOGISTICS_AGENT", {
            "product_id":    pid,
            "quantity":      qty,
            "buyer_country": buyer_country,
            "weight_kg":     scenario.get("weight_kg", 1.0),
            # Buyer's delivery address — used by Shippo for real carrier rates
            "buyer_address": scenario.get("buyer_address", {
                "name":    "Buyer",
                "street1": "1 Main Street",
                "city":    "Colombo",
                "state":   "Western Province",
                "zip":     scenario.get("buyer_zip", "00100"),
                "country": buyer_country,
            }),
        }),
        "PAYMENT_AGENT":    LocalKnowledgeBase("PAYMENT_AGENT", {
            "buyer_currency":           buyer_currency,
            "buyer_payment_method":     scenario.get("buyer_payment", "VISA"),
            "accepted_payment_methods": ["VISA", "MASTERCARD", "PAYPAL", "AMEX"],
        }),
        "COMPLIANCE_AGENT": LocalKnowledgeBase("COMPLIANCE_AGENT", {
            "buyer_country": buyer_country,
            "buyer_zip":     scenario.get("buyer_zip", "00100"),
        }),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 – TRIGGER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
 
def buyer_trigger(v, val):      return v == "product_id"     and val is not None
def seller_trigger(v, val):     return v == "offered_price"  and val is not None
def category_trigger(v, val):   return v == "category_name"  and val is not None
def pricing_trigger(v, val):    return v == "category_floor" and val is not None
def inventory_trigger(v, val):  return v == "dynamic_floor"  and val is not None
def logistics_trigger(v, val):  return v == "stock_reserved" and val is True
def payment_trigger(v, val):    return v == "dispatch_status" and val == "CONFIRMED"
def compliance_trigger(v, val): return v == "payment_status"  and val == "AUTHORISED"

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 – CREW ASSEMBLY
# ═══════════════════════════════════════════════════════════════════════════════
 
def build_crew(scenario: dict) -> tuple:
    lkbs = build_lkbs(scenario)
    comm = CommunicationModule(api_key=GEMINI_KEY, model_id=GEMINI_MODEL)
    crew = AgentCrew()
 
    config = [
        ("BUYER_AGENT",      buyer_methods,      buyer_operators,      buyer_trigger,      "product_id",      "INITIATE_PURCHASE"),
        ("SELLER_AGENT",     seller_methods,     seller_operators,     seller_trigger,     "offered_price",   "EVALUATE_PURCHASE_REQUEST"),
        ("CATEGORY_AGENT",   category_methods,   category_operators,   category_trigger,   "category_name",   "VALIDATE_CATEGORY_PRICING"),
        ("PRICING_AGENT",    pricing_methods,    pricing_operators,    pricing_trigger,    "category_floor",  "SET_DYNAMIC_FLOOR"),
        ("INVENTORY_AGENT",  inventory_methods,  inventory_operators,  inventory_trigger,  "dynamic_floor",   "PROCESS_INVENTORY_REQUEST"),
        ("LOGISTICS_AGENT",  logistics_methods,  logistics_operators,  logistics_trigger,  "stock_reserved",  "ARRANGE_SHIPMENT"),
        ("PAYMENT_AGENT",    payment_methods,    payment_operators,    payment_trigger,    "dispatch_status", "PROCESS_PAYMENT"),
        ("COMPLIANCE_AGENT", compliance_methods, compliance_operators, compliance_trigger, "payment_status",  "RUN_COMPLIANCE_CHECKS"),
    ]
 
    for agent_id, methods, operators, trigger_fn, watch_var, task in config:
        agent = Agent(
            ID=agent_id, lkb=lkbs[agent_id],
            methods=methods, operators=operators,
            trigger_func=trigger_fn, comm_module=comm,
        )
        agent.observer.subscribe(watch_var)
        crew.add_agent(agent)
 
    return crew, lkbs