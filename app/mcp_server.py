from __future__ import annotations

from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import Settings
from .db import connect, init_db
from .seed import seed_listings
from .tools import RentalTools


settings = Settings.from_env()
init_db(settings.db_path)
with connect(settings.db_path) as _conn:
    seed_listings(_conn)
_tools = RentalTools(settings.db_path, Path(__file__).resolve().parent.parent / "knowledge")

mcp = FastMCP("rental-copilot-readonly")


@mcp.tool()
def search_listings(max_rent: int | None = None, district: str | None = None,
                    rent_type: str | None = None, facilities: list[str] | None = None,
                    limit: int = 5) -> dict:
    """Search synthetic available listings using structured filters."""
    args = {"max_rent": max_rent, "district": district, "rent_type": rent_type,
            "facilities": facilities or [], "limit": limit}
    return _tools.search_listings("mcp-anonymous", {k: v for k, v in args.items() if v is not None})


@mcp.tool()
def search_rental_knowledge(query: str, top_k: int = 3) -> dict:
    """Retrieve passages from the bundled rental knowledge documents."""
    return _tools.search_rental_knowledge(query, top_k)


@mcp.tool()
def estimate_move_in_cost(listing_id: int) -> dict:
    """Calculate first-month cash need from rent, deposit and service fee."""
    return _tools.estimate_move_in_cost(listing_id)


if __name__ == "__main__":
    mcp.run()
