"""Sends the sample match to the local service and prints what an MCP client needs to connect to it.

Run from the repo root while the service runs: python scripts/try_mcp.py
It uses COACH_SECRET and MCP_TOKEN_SECRET from .env. Like any match, this one gets a report and a callback.
"""

import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "python scripts/try_mcp.py" finds app

from app.desperado import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign  # noqa: E402
from app.main import get_settings  # noqa: E402
from app.mcp_http import mcp_access  # noqa: E402

SERVICE = "http://localhost:8000"


def main() -> None:
    settings = get_settings()
    access = mcp_access(settings, "match-sample-1").get("mcp")
    if not access:
        sys.exit("MCP is off: set MCP_TOKEN_SECRET in .env and restart the service.")

    body, now = (ROOT / "tests" / "fixtures" / "sample_match.json").read_bytes(), int(time.time())
    response = httpx.post(f"{SERVICE}/webhooks/desperado", content=body, headers={
        TIMESTAMP_HEADER: str(now), SIGNATURE_HEADER: sign(settings.coach_secret, now, body)})
    response.raise_for_status()
    print(f"URL:     {SERVICE}/mcp\nToken:   {access['token']}\nExpires: {access['expiresAt']}")


if __name__ == "__main__":
    main()
