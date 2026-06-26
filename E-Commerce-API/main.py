from fastapi import FastAPI, HTTPException, Query
from typing import Optional
import time

app = FastAPI(title="Mock External API Server", version="1.0")


PRODUCTS_DB = {
    1:  {"id": 1,  "title": "Wireless Mouse",       "category": "Electronics", "price": 100.0, "stock": 99,  "brand": "Logitech"},
    2:  {"id": 2,  "title": "Bluetooth Speaker",     "category": "Electronics", "price": 100.0, "stock": 50,  "brand": "JBL"},
    3:  {"id": 3,  "title": "Face Serum",            "category": "Beauty",      "price": 100.0, "stock": 30,  "brand": "Essence"},
    5:  {"id": 5,  "title": "Office Chair",          "category": "Furniture",   "price": 100.0, "stock": 15,  "brand": "IKEA"},
    10: {"id": 10, "title": "Mechanical Keyboard",   "category": "Electronics", "price": 100.0, "stock": 0,   "brand": "Razer"},
    99: {"id": 99, "title": "Limited Edition Watch", "category": "Accessories", "price": 100.0, "stock": 1,   "brand": "Casio"},
}
SHIPPING_RATES = {
    "LK": {"rate": 3.0,  "carrier": "SriLankaPost", "eta_days": "5-7"},
    "US": {"rate": 12.0, "carrier": "USPS",          "eta_days": "3-5"},
    "GB": {"rate": 10.0, "carrier": "RoyalMail",     "eta_days": "4-6"},
    "DE": {"rate": 11.0, "carrier": "DeutschePost",  "eta_days": "4-6"},
    "SG": {"rate": 8.0,  "carrier": "SingPost",      "eta_days": "3-5"},
    "RU": {"rate": 18.0, "carrier": "RussianPost",   "eta_days": "10-14"},
    "IR": {"rate": 20.0, "carrier": "IranPost",      "eta_days": "14-21"},
    "KP": {"rate": 25.0, "carrier": "KoreaPost",     "eta_days": "21-30"},
}
DEFAULT_SHIPPING = {"rate": 15.0, "carrier": "GenericIntl", "eta_days": "10-15"}

TAX_RATES = {
    "LK": {"rate": 0.08, "tax_type": "VAT",  "jurisdiction": "Sri Lanka"},
    "US": {"rate": 0.00, "tax_type": "NONE", "jurisdiction": "United States (varies by state)"},
    "GB": {"rate": 0.20, "tax_type": "VAT",  "jurisdiction": "United Kingdom"},
    "DE": {"rate": 0.19, "tax_type": "VAT",  "jurisdiction": "Germany"},
    "SG": {"rate": 0.07, "tax_type": "GST",  "jurisdiction": "Singapore"},
    "RU": {"rate": 0.20, "tax_type": "VAT",  "jurisdiction": "Russia"},
    "IR": {"rate": 0.09, "tax_type": "VAT",  "jurisdiction": "Iran"},
    "KP": {"rate": 0.00, "tax_type": "NONE", "jurisdiction": "North Korea"},
}
DEFAULT_TAX = {"rate": 0.10, "tax_type": "VAT", "jurisdiction": "Unknown"}
FX_RATES = {
    "LKR": 0.0030, "USD": 1.0, "GBP": 1.27, "EUR": 1.08,
    "SGD": 0.74,   "RUB": 0.011, "IRR": 0.000024, "KPW": 0.00044,
}
SANCTIONED_COUNTRIES = {"RU", "IR", "KP"}

ACCEPTED_PAYMENT_METHODS = {"VISA", "MASTERCARD", "PAYPAL", "AMEX"}


@app.get("/products/{product_id}")
def get_product(product_id: int):
    """Mimics DummyJSON's GET /products/{id} response shape."""
    product = PRODUCTS_DB.get(product_id)
    if product is None:
        raise HTTPException(status_code=404, detail="Product not found")
    return {
        "id":       product["id"],
        "title":    product["title"],
        "category": product["category"],
        "price":    product["price"],
        "stock":    product["stock"],
        "brand":    product["brand"],
    }


@app.get("/shipping/rates")
def get_shipping_rate(country: str = Query(...), weight_kg: float = Query(1.0)):
    """Mimics a Shippo-style rate quote response."""
    base = SHIPPING_RATES.get(country.upper(), DEFAULT_SHIPPING)
    surcharge = max(0.0, (weight_kg - 1.0)) * 0.50
    return {
        "country":     country.upper(),
        "carrier":     base["carrier"],
        "rate":        round(base["rate"] + surcharge, 2),
        "currency":    "USD",
        "eta_days":    base["eta_days"],
    }



@app.get("/tax/rate")
def get_tax_rate(country: str = Query(...)):
    """Mimics a TaxJar-style tax rate lookup response."""
    info = TAX_RATES.get(country.upper(), DEFAULT_TAX)
    return {
        "country":      country.upper(),
        "rate":         info["rate"],
        "tax_type":     info["tax_type"],
        "jurisdiction": info["jurisdiction"],
    }


@app.get("/fx/latest")
def get_fx_rate(currency: str = Query(...), base: str = Query("USD")):
    """Mimics Frankfurter's GET /latest?from=&to=USD response shape."""
    rate = FX_RATES.get(currency.upper())
    if rate is None:
        raise HTTPException(status_code=404, detail=f"Unknown currency: {currency}")
    return {
        "amount": 1.0,
        "base":   currency.upper(),
        "date":   "2026-06-26",  
        "rates":  {base.upper(): rate},
    }



@app.get("/compliance/trade-check")
def trade_check(country: str = Query(...)):
    """Checks a country against the sanctioned-jurisdictions fixture list."""
    is_sanctioned = country.upper() in SANCTIONED_COUNTRIES
    return {
        "country":        country.upper(),
        "trade_cleared":  not is_sanctioned,
        "reason":         f"{country.upper()} is a sanctioned jurisdiction" if is_sanctioned else None,
    }


@app.get("/payment/validate-method")
def validate_payment_method_endpoint(method: Optional[str] = Query(None)):
    """Checks a payment method against the accepted-methods fixture list."""
    valid = bool(method) and method.upper() in ACCEPTED_PAYMENT_METHODS
    return {
        "method": (method or "").upper(),
        "valid":  valid,
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "mock_api_server", "timestamp": time.time()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)