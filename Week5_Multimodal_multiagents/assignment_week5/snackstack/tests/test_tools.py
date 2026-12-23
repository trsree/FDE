import pytest

from snackstack.tools.order_tools import extract_identifier, get_order_status
from tests.conftest import requires_openai


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Track order ORD-201", "ORD-201"),
        ("where is ord203?", "ORD-203"),
        ("tracking SS204TRK please", "SS204TRK"),
        ("my email is Priya@Example.com", "priya@example.com"),
        ("Where is my order?", None),
    ],
)
def test_extract_identifier(text, expected):
    assert extract_identifier(text) == expected


@pytest.mark.parametrize(
    ("identifier", "order_id"),
    [("ORD-201", "ORD-201"), ("ss202trk", "ORD-202"), ("sneha@example.com", "ORD-203")],
)
def test_get_order_status_lookups(identifier, order_id):
    assert get_order_status.invoke({"identifier": identifier})["order_id"] == order_id


def test_get_order_status_not_found():
    assert "error" in get_order_status.invoke({"identifier": "ORD-999"})


@requires_openai
def test_search_vegan_filter():
    from snackstack.tools.menu_tools import search_menu_catalog

    names = {d["name"] for d in search_menu_catalog.invoke({"query": "vegan", "dietary": "vegan"})}
    assert names == {"Vegan Pasta Primavera", "Vegan Buddha Bowl", "Aglio e Olio"}


@requires_openai
def test_search_indian_under_300():
    from snackstack.tools.menu_tools import search_menu_catalog

    hits = search_menu_catalog.invoke(
        {"query": "Indian food", "max_price": 300, "cuisine": "Indian"}
    )
    assert {d["name"] for d in hits} == {"Paneer Tikka", "Mango Lassi"}


@requires_openai
def test_semantic_search_ranks_pizza_first():
    from snackstack.tools.menu_tools import search_menu_catalog

    assert search_menu_catalog.invoke({"query": "pizza"})[0]["name"] == "Margherita Pizza"
