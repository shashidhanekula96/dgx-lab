"""Loopback-only uvicorn entrypoint for the DGX Lab API + UI."""

from __future__ import annotations

import argparse
import os

from dgx_lab.ports import API_PORT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dgxlab-server", description="DGX Lab local control plane")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (loopback only)")
    parser.add_argument("--port", type=int, default=API_PORT)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    # In a container the server must listen on all interfaces; the host publishes the port on 127.0.0.1 only.
    in_container = os.environ.get("DGX_LAB_CONTAINER") == "1" and args.host == "0.0.0.0"
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not in_container:
        raise SystemExit(f"Refusing to bind on {args.host}; DGX Lab server is loopback-only (use 127.0.0.1).")

    from pathlib import Path

    import uvicorn

    token_path = Path(os.environ.get("DGX_LAB_ROOT", Path.home() / "dgx-lab")) / ".api_token"
    if not os.environ.get("DGX_LAB_API_TOKEN") and token_path.is_file():
        os.environ["DGX_LAB_API_TOKEN"] = token_path.read_text(encoding="utf-8").strip()

    uvicorn.run(
        "dgx_lab.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
