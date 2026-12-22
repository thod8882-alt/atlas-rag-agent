"""Preview real host measurements or report them to a trusted loopback Atlas server."""

from __future__ import annotations

import argparse
from getpass import GetPassWarning, getpass
import http.client
import json
import re
import shutil
import sys
import time
import warnings

try:
    import psutil
except ImportError:
    psutil = None


def sample() -> dict:
    """Advertise no model capacity. Omit unavailable measurements rather than estimate them."""
    disk = shutil.disk_usage(".")
    values = {
        "models": [],
        "healthy": True,
        "disk_total_gb": round(disk.total / 1e9, 3),
        "disk_free_gb": round(disk.free / 1e9, 3),
    }
    if psutil is not None:
        memory = psutil.virtual_memory()
        values.update(
            cpu_pct=psutil.cpu_percent(interval=0.25),
            ram_pct=memory.percent,
            ram_total_gb=round(memory.total / 1e9, 3),
            uptime_seconds=max(0, int(time.time() - psutil.boot_time())),
        )
    return values


def report(node_id: str, token: str, port: int) -> None:
    if (
        not re.fullmatch("[a-f0-9]{32}", node_id)
        or not 1 <= port <= 65535
        or not re.fullmatch(r"atlas_node_[A-Za-z0-9_-]{43}", token)
    ):
        raise ValueError("Check the node ID, node credential and port.")
    data = json.dumps(sample(), allow_nan=False).encode()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            "POST",
            f"/v1/nodes/{node_id}/heartbeat",
            body=data,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        # This monitor has no executor. Never read, follow or act on worker instructions.
        if connection.getresponse().status != 200:
            raise RuntimeError("Atlas rejected the heartbeat.")
    finally:
        connection.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-id", help="Send measurements only for this registered real node.")
    parser.add_argument("--port", type=int, default=8787, help="Loopback port of the trusted server.")
    parser.add_argument("--watch", action="store_true", help="Report every 30 seconds until interrupted.")
    args = parser.parse_args(argv)
    if not args.node_id:
        if args.watch:
            parser.error("--watch requires --node-id")
        print(json.dumps({"simulated": False, "source": "host", "measurements": sample()}))
        return
    if not sys.stdin.isatty():
        raise SystemExit("Enter the node credential at an interactive terminal.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            token = getpass("Node credential (hidden): ")
        while True:
            report(args.node_id, token, args.port)
            print("Host measurements accepted. No models advertised.", flush=True)
            if not args.watch:
                return
            time.sleep(30)
    except KeyboardInterrupt:
        return
    except (ValueError, OSError, RuntimeError, http.client.HTTPException, GetPassWarning, EOFError):
        raise SystemExit(
            "Report failed. Check the local server, terminal, node ID, port and credential."
        ) from None


if __name__ == "__main__":
    main()
