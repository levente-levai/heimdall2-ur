#!/usr/bin/env python3
"""Find IP cameras on the LAN. Standard library only -- no deps, no root needed.

Three independent methods, because any one of them can miss:
  1. ARP sweep      -- ping every host, then match MAC OUIs against known vendors.
  2. ONVIF WS-Discovery -- multicast probe; most IP cameras answer.
  3. Hikvision SADP -- active probe/listen on UDP 37020.

Then TCP-probes the usual camera ports (80 / 554 / 8000) to confirm.
Do not run this CLI while the showcase server is also discovering; both contend
for Hikvision SADP UDP 37020 across process boundaries.

    python3 scripts/discover_cameras.py                 # auto-detect subnet
    python3 scripts/discover_cameras.py --subnet 192.168.0.0/24 --sadp-wait 15
"""

from __future__ import annotations

import argparse
import ipaddress
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heimdall_vision.showcase.discovery import discover_cameras, format_report, local_ipv4_cidr  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover IP cameras on the LAN.",
        epilog="Do not run this CLI while the showcase server is also discovering; both contend for SADP UDP 37020.",
    )
    parser.add_argument("--subnet", help="CIDR to sweep, e.g. 192.168.0.0/24")
    parser.add_argument("--sadp-wait", type=float, default=8.0, help="seconds to probe/listen for Hikvision SADP")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args(argv)

    subnet = args.subnet or local_ipv4_cidr()
    if not subnet:
        print("Could not determine local subnet; pass --subnet", file=sys.stderr)
        return 2
    net = ipaddress.ip_network(subnet, strict=False)
    print(f"Scanning {net} ({net.num_addresses - 2} hosts)\n")
    if not args.skip_sweep:
        print("[1] ARP sweep ...")
    print("[2] ONVIF WS-Discovery ...")
    print(f"[3] Hikvision SADP -- probing/listening {args.sadp_wait:.0f}s ...")

    cameras = discover_cameras(subnet=subnet, sadp_wait=args.sadp_wait, skip_sweep=args.skip_sweep)
    print("\n".join(format_report(cameras).splitlines()[1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
