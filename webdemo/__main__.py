"""Chạy web demo: `FuseLinker2026/.venv/bin/python -m webdemo`."""
from __future__ import annotations

import argparse

import uvicorn

from webdemo.api import create_app
from webdemo.registry import Registry


def main() -> None:
    p = argparse.ArgumentParser(prog="webdemo", description="Web demo PrismLink-Lite")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda:0", help="cuda:0 hoặc cpu")
    p.add_argument("--seed", type=int, default=42, help="seed của checkpoint cần nạp")
    args = p.parse_args()

    app = create_app(registry=Registry(device=args.device, seed=args.seed))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
