#!/usr/bin/env python3
"""Find IP cameras on the LAN. Standard library only — no deps, no root needed.

Three independent methods, because any one of them can miss:
  1. ARP sweep      — ping every host, then match MAC OUIs against known vendors.
  2. ONVIF WS-Discovery — multicast probe; most IP cameras answer.
  3. Hikvision SADP — passive listen on UDP 37020 (cameras broadcast periodically).

Then TCP-probes the usual camera ports (80 / 554 / 8000) to confirm.

    python3 scripts/discover_cameras.py                 # auto-detect subnet
    python3 scripts/discover_cameras.py --subnet 192.168.0.0/24 --sadp-wait 15
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import socket
import struct
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

# Hikvision-registered OUI prefixes (not exhaustive; unknown vendors still get
# reported when camera ports are open).
VENDOR_OUIS = {
    "ac:b9:2f": "Hikvision", "44:47:cc": "Hikvision", "4c:bd:8f": "Hikvision",
    "58:03:fb": "Hikvision", "c0:56:e3": "Hikvision", "28:57:be": "Hikvision",
    "bc:ad:28": "Hikvision", "54:c4:15": "Hikvision", "e0:ca:3c": "Hikvision",
    "24:0f:9b": "Hikvision", "b4:a3:82": "Hikvision", "68:6d:bc": "Hikvision",
    "00:40:8c": "Axis",      "ac:cc:8e": "Axis",      "e8:27:25": "Dahua",
    "38:af:29": "Dahua",     "90:02:a9": "Dahua",     "3c:ef:8c": "Dahua",
}
CAMERA_PORTS = (80, 554, 8000)


def local_ipv4_cidr() -> str | None:
    """Best-effort detection of this host's primary IPv4 network."""
    try:
        out = subprocess.run(["ip", "-4", "-brief", "addr"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        return None
    for line in out.splitlines():
        m = re.search(r"(\d+\.\d+\.\d+\.\d+/\d+)", line)
        if m and not m.group(1).startswith(("127.", "172.17.")):
            return str(ipaddress.ip_network(m.group(1), strict=False))
    return None


def ping(ip: str) -> bool:
    try:
        return subprocess.run(["ping", "-c", "1", "-W", "1", ip],
                              capture_output=True, timeout=3).returncode == 0
    except Exception:
        return False


def arp_table() -> dict[str, str]:
    """ip -> mac from the neighbour table."""
    table: dict[str, str] = {}
    try:
        out = subprocess.run(["ip", "neigh", "show"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        return table
    for line in out.splitlines():
        m = re.match(r"(\d+\.\d+\.\d+\.\d+).*lladdr ([0-9a-f:]{17})", line)
        if m:
            table[m.group(1)] = m.group(2).lower()
    return table


def port_open(ip: str, port: int, timeout: float = 0.6) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((ip, port)) == 0


def onvif_discover(timeout: float = 4.0) -> set[str]:
    """WS-Discovery multicast probe for ONVIF NetworkVideoTransmitters."""
    probe = f"""<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
 xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
<e:Header>
 <w:MessageID>uuid:{uuid.uuid4()}</w:MessageID>
 <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
 <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
</e:Header>
<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>
</e:Envelope>""".encode()

    found: set[str] = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        s.settimeout(timeout)
        try:
            s.sendto(probe, ("239.255.255.250", 3702))
        except OSError:
            return found
        while True:
            try:
                data, addr = s.recvfrom(65535)
            except (TimeoutError, OSError):
                break
            found.add(addr[0])
            for url in re.findall(rb"https?://([0-9.]+)[:/]", data):
                found.add(url.decode())
    return found


def sadp_listen(seconds: float) -> dict[str, dict[str, str]]:
    """Passively listen for Hikvision SADP broadcasts on UDP 37020."""
    results: dict[str, dict[str, str]] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("", 37020))
            mreq = struct.pack("4sl", socket.inet_aton("239.255.255.250"), socket.INADDR_ANY)
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        except OSError as exc:
            print(f"  (SADP listen unavailable: {exc})")
            return results
        s.settimeout(seconds)
        while True:
            try:
                data, addr = s.recvfrom(65535)
            except (TimeoutError, OSError):
                break
            text = data.decode("utf-8", "ignore")
            info = {k: (re.search(rf"<{k}>(.*?)</{k}>", text) or [None, ""])[1]
                    for k in ("IPv4Address", "MAC", "DeviceDescription", "Activated",
                              "SoftwareVersion", "DeviceSN")}
            ip = info.get("IPv4Address") or addr[0]
            results[ip] = {k: v for k, v in info.items() if v}
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Discover IP cameras on the LAN.")
    ap.add_argument("--subnet", help="CIDR to sweep, e.g. 192.168.0.0/24")
    ap.add_argument("--sadp-wait", type=float, default=8.0,
                    help="seconds to listen for Hikvision SADP broadcasts")
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args(argv)

    subnet = args.subnet or local_ipv4_cidr()
    if not subnet:
        print("Could not determine local subnet; pass --subnet", file=sys.stderr)
        return 2
    net = ipaddress.ip_network(subnet, strict=False)
    print(f"Scanning {net} ({net.num_addresses - 2} hosts)\n")

    alive: list[str] = []
    if not args.skip_sweep:
        hosts = [str(h) for h in net.hosts()]
        with ThreadPoolExecutor(max_workers=128) as pool:
            alive = [ip for ip, ok in zip(hosts, pool.map(ping, hosts)) if ok]
        print(f"[1] ARP sweep: {len(alive)} host(s) responded")

    arp = arp_table()

    print("[2] ONVIF WS-Discovery ...")
    onvif = onvif_discover()
    print(f"    {len(onvif)} responder(s)")

    print(f"[3] Hikvision SADP — listening {args.sadp_wait:.0f}s ...")
    sadp = sadp_listen(args.sadp_wait)
    print(f"    {len(sadp)} device(s)")

    candidates = sorted(set(alive) | onvif | set(sadp),
                        key=lambda x: tuple(int(p) for p in x.split(".")))
    print("\n" + "=" * 72)
    cameras = []
    for ip in candidates:
        mac = arp.get(ip, "")
        vendor = VENDOR_OUIS.get(mac[:8], "")
        open_ports = [p for p in CAMERA_PORTS if port_open(ip, p)]
        is_cam = bool(vendor) or 554 in open_ports or ip in onvif or ip in sadp
        if not is_cam:
            continue
        cameras.append(ip)
        tags = []
        if vendor:
            tags.append(vendor)
        if ip in sadp:
            tags.append("SADP")
        if ip in onvif:
            tags.append("ONVIF")
        print(f"\n  CAMERA  {ip}   {mac or '(mac unknown)'}   {' / '.join(tags)}")
        print(f"          open ports: {open_ports or 'none'}")
        if ip in sadp:
            for k, v in sadp[ip].items():
                print(f"          {k}: {v}")
            if sadp[ip].get("Activated", "").lower() == "false":
                print("          !! NOT ACTIVATED — set an admin password before it will stream")
        if 554 in open_ports:
            print(f"          RTSP main: rtsp://<user>:<pass>@{ip}:554/Streaming/Channels/101")
            print(f"          RTSP sub : rtsp://<user>:<pass>@{ip}:554/Streaming/Channels/102")
        if 80 in open_ports:
            print(f"          Web UI   : http://{ip}/")

    if not cameras:
        print("\n  No cameras found.")
        print("  - Cameras powered? Check the switch's PoE port LEDs.")
        print("  - Brand-new Hikvision units may sit on 192.168.1.64 if no DHCP was offered;")
        print("    try: --subnet 192.168.1.0/24")
        print("  - Un-activated cameras answer SADP but may refuse other traffic.")
    print("\n" + "=" * 72)
    print(f"Found {len(cameras)} camera(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
