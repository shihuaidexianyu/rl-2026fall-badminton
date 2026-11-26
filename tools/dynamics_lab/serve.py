"""Lightweight local HTTP server for viewing ``t1_dynamics_lab.html`` from any browser.

Usage:
    python tools/dynamics_lab/serve.py --port 8765
    # On remote server, forward port from your laptop:
    # ssh -L 8765:localhost:8765 <user>@<host>
    # Then open http://localhost:8765/t1_dynamics_lab.html
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default 8765).")
    args = parser.parse_args()

    html_path = LAB_DIR / "t1_dynamics_lab.html"
    if not html_path.exists():
        raise FileNotFoundError(f"{html_path} not found. Run `python tools/dynamics_lab/build_web.py` first.")

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(LAB_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving T1 Dynamics Lab at http://{args.host}:{args.port}/t1_dynamics_lab.html")
    print(f"SSH port forward hint: ssh -L {args.port}:localhost:{args.port} <your-server>")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
