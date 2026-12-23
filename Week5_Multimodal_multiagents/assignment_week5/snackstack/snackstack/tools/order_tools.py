"""Order lookup tool and identifier extraction."""

from __future__ import annotations

import re

from langchain_core.tools import tool

from snackstack.data.orders import ORDERS
from snackstack.logger import setup_logger

logger = setup_logger(__name__)

ORDER_ID_PATTERN = re.compile(r"\bORD[-\s]?(\d{3})\b", re.IGNORECASE)
TRACKING_ID_PATTERN = re.compile(r"\bSS\d{3}TRK\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def extract_identifier(text: str) -> str | None:
    """Return the first order ID, tracking ID or email found in ``text``."""
    if match := ORDER_ID_PATTERN.search(text):
        return f"ORD-{match.group(1)}"
    if match := TRACKING_ID_PATTERN.search(text):
        return match.group(0).upper()
    if match := EMAIL_PATTERN.search(text):
        return match.group(0).lower()
    return None


def find_order(identifier: str) -> dict | None:
    """Match an identifier against order_id, tracking_id or customer_email."""
    key = extract_identifier(identifier) or identifier.strip()
    if key.upper() in ORDERS:
        return ORDERS[key.upper()]
    for order in ORDERS.values():
        if key.upper() == order["tracking_id"] or key.lower() == order["customer_email"]:
            return order
    return None


@tool
def get_order_status(identifier: str) -> dict:
    """Look up a SnackStack order.

    Args:
        identifier: An Order ID (e.g. "ORD-201"), Tracking ID (e.g. "SS201TRK")
            or the customer's email address.
    """
    order = find_order(identifier)
    logger.info("get_order_status(%r) -> %s", identifier, order["order_id"] if order else "none")
    if order is None:
        return {"error": f"No order found for '{identifier}'."}
    return order
