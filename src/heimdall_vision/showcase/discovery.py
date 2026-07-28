"""LAN camera discovery helpers for the showcase tool.

This module intentionally stays standard-library-only so the standalone
``scripts/discover_cameras.py`` helper remains useful on a bare field machine.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import struct
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

# Hikvision-registered OUI prefixes (not exhaustive; unknown vendors still get
# reported when camera ports are open).
VENDOR_OUIS = {
    "ac:b9:2f": "Hikvision",
    "44:47:cc": "Hikvision",
    "4c:bd:8f": "Hikvision",
    "58:03:fb": "Hikvision",
    "c0:56:e3": "Hikvision",
    "28:57:be": "Hikvision",
    "bc:ad:28": "Hikvision",
    "54:c4:15": "Hikvision",
    "e0:ca:3c": "Hikvision",
    "24:0f:9b": "Hikvision",
    "b4:a3:82": "Hikvision",
    "68:6d:bc": "Hikvision",
    "00:40:8c": "Axis",
    "ac:cc:8e": "Axis",
    "e8:27:25": "Dahua",
    "38:af:29": "Dahua",
    "90:02:a9": "Dahua",
    "3c:ef:8c": "Dahua",
}
CAMERA_PORTS = (80, 554, 8000)
SADP_PORT = 37020
SADP_MULTICAST_ADDR = "239.255.255.250"
SADP_FIELDS = ("IPv4Address", "MAC", "DeviceDescription", "Activated", "DHCP", "SoftwareVersion", "DeviceSN")
LOGGER = logging.getLogger(__name__)
_SADP_DISCOVERY_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class CameraCandidate:
    """One discovered camera-like network device."""

    host: str
    mac: str = ""
    model: str = ""
    activated: bool | None = None
    vendor: str = ""
    open_ports: tuple[int, ...] = ()
    sources: tuple[str, ...] = field(default_factory=tuple)
    sadp: dict[str, str] = field(default_factory=dict)

    def to_api_record(self) -> dict[str, object]:
        """Return the compact shape exposed by the showcase API."""

        return {
            "host": self.host,
            "mac": self.mac,
            "model": self.model or self.vendor,
            "activated": self.activated,
        }


def local_ipv4_cidr() -> str | None:
    """Best-effort detection of this host's primary IPv4 network."""

    try:
        out = subprocess.run(
            ["ip", "-4", "-brief", "addr"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except Exception:
        return None
    for line in out.splitlines():
        match = re.search(r"(\d+\.\d+\.\d+\.\d+/\d+)", line)
        if match and not match.group(1).startswith(("127.", "172.17.")):
            return str(ipaddress.ip_network(match.group(1), strict=False))
    return None


def ping(ip: str) -> bool:
    """Return whether one ICMP ping receives a reply."""

    try:
        return (
            subprocess.run(
                ["ping", "-c", "1", "-W", "1", ip],
                capture_output=True,
                timeout=3,
                check=False,
            ).returncode
            == 0
        )
    except Exception:
        return False


def arp_table() -> dict[str, str]:
    """Return ``ip -> mac`` records from the neighbour table."""

    table: dict[str, str] = {}
    try:
        out = subprocess.run(
            ["ip", "neigh", "show"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except Exception:
        return table
    for line in out.splitlines():
        match = re.match(r"(\d+\.\d+\.\d+\.\d+).*lladdr ([0-9a-f:]{17})", line)
        if match:
            table[match.group(1)] = match.group(2).lower()
    return table


def port_open(ip: str, port: int, timeout: float = 0.6) -> bool:
    """Return whether a TCP port accepts a connection."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((ip, port)) == 0


def onvif_discover(timeout: float = 4.0) -> set[str]:
    """Send a WS-Discovery multicast probe for ONVIF transmitters."""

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
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(timeout)
        try:
            sock.sendto(probe, ("239.255.255.250", 3702))
        except OSError:
            return found
        while True:
            try:
                data, addr = sock.recvfrom(65535)
            except (TimeoutError, OSError):
                break
            found.add(addr[0])
            for url in re.findall(rb"https?://([0-9.]+)[:/]", data):
                found.add(url.decode())
    return found


def sadp_listen(seconds: float, *, cidr: str | None = None) -> dict[str, dict[str, str]]:
    """Actively probe and listen for Hikvision SADP replies on UDP 37020."""

    with _SADP_DISCOVERY_LOCK:
        return _sadp_listen_unlocked(seconds, cidr=cidr)


def _sadp_listen_unlocked(seconds: float, *, cidr: str | None = None) -> dict[str, dict[str, str]]:
    """Run one SADP probe/listen cycle; callers must hold ``_SADP_DISCOVERY_LOCK``."""

    results: dict[str, dict[str, str]] = {}
    probe = _sadp_probe()
    destinations = _sadp_destinations(cidr)
    sock = _open_sadp_socket()
    if sock is None:
        return results
    with sock:
        deadline = time.monotonic() + max(seconds, 0.0)
        next_probe_at = time.monotonic()
        probe_count = 3 if seconds > 0 else 1
        probes_left = probe_count
        probe_interval = seconds / (probe_count - 1) if probe_count > 1 else 0.0
        while probes_left > 0 or time.monotonic() < deadline:
            now = time.monotonic()
            if probes_left > 0 and now >= next_probe_at:
                for destination in destinations:
                    try:
                        sock.sendto(probe, destination)
                    except OSError:
                        continue
                probes_left -= 1
                next_probe_at = now + probe_interval
            timeout = _sadp_recv_timeout(deadline=deadline, next_probe_at=next_probe_at, probes_left=probes_left)
            sock.settimeout(timeout)
            try:
                data, addr = sock.recvfrom(65535)
            except (TimeoutError, OSError):
                continue
            info = _parse_sadp_message(data)
            if not info:
                continue
            ip = _sadp_result_key(info, addr[0])
            results[ip] = {**results.get(ip, {}), **info}
    return results


def discover_cameras(
    *,
    subnet: str | None = None,
    sadp_wait: float = 8.0,
    skip_sweep: bool = False,
    onvif_timeout: float = 4.0,
    max_workers: int = 128,
) -> list[CameraCandidate]:
    """Discover camera-like devices on the LAN."""

    cidr = subnet or local_ipv4_cidr()
    alive: list[str] = []
    if cidr and not skip_sweep:
        hosts = [str(host) for host in ipaddress.ip_network(cidr, strict=False).hosts()]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            alive = [ip for ip, ok in zip(hosts, pool.map(ping, hosts), strict=False) if ok]

    return normalize_candidates(
        alive=alive,
        arp=arp_table(),
        onvif=onvif_discover(timeout=onvif_timeout),
        sadp=sadp_listen(sadp_wait, cidr=cidr),
        port_probe=port_open,
    )


def normalize_candidates(
    *,
    alive: list[str],
    arp: dict[str, str],
    onvif: set[str],
    sadp: dict[str, dict[str, str]],
    port_probe: Callable[[str, int], bool],
) -> list[CameraCandidate]:
    """Merge raw discovery sources into sorted camera candidates."""

    candidates = sorted(set(alive) | onvif | set(sadp), key=_ip_sort_key)
    cameras: list[CameraCandidate] = []
    for ip in candidates:
        mac = _normalize_mac(sadp.get(ip, {}).get("MAC") or arp.get(ip, ""))
        vendor = VENDOR_OUIS.get(mac[:8], "")
        open_ports = tuple(port for port in CAMERA_PORTS if port_probe(ip, port))
        is_camera = bool(vendor) or 554 in open_ports or ip in onvif or ip in sadp
        if not is_camera:
            continue
        sources: list[str] = []
        if ip in sadp:
            sources.append("SADP")
        if ip in onvif:
            sources.append("ONVIF")
        if ip in alive:
            sources.append("ARP")
        cameras.append(
            CameraCandidate(
                host=ip,
                mac=mac,
                model=sadp.get(ip, {}).get("DeviceDescription", ""),
                activated=_activated_value(sadp.get(ip, {}).get("Activated")),
                vendor=vendor,
                open_ports=open_ports,
                sources=tuple(sources),
                sadp=dict(sadp.get(ip, {})),
            )
        )
    return cameras


def format_report(cameras: list[CameraCandidate], *, subnet: str | None = None) -> str:
    """Format discovered cameras in the legacy CLI style."""

    lines: list[str] = []
    if subnet:
        net = ipaddress.ip_network(subnet, strict=False)
        lines.append(f"Scanning {net} ({net.num_addresses - 2} hosts)")
        lines.append("")
    lines.append("=" * 72)
    if not cameras:
        lines.extend(
            [
                "",
                "  No cameras found.",
                "  - Cameras powered? Check the switch's PoE port LEDs.",
                "  - Brand-new Hikvision units may sit on 192.168.1.64 if no DHCP was offered;",
                "    try: --subnet 192.168.1.0/24",
                "  - Un-activated cameras answer SADP but may refuse other traffic.",
            ]
        )
    for camera in cameras:
        tags = [camera.vendor, *camera.sources]
        tag_text = " / ".join(tag for tag in tags if tag)
        lines.append("")
        lines.append(f"  CAMERA  {camera.host}   {camera.mac or '(mac unknown)'}   {tag_text}")
        lines.append(f"          open ports: {list(camera.open_ports) or 'none'}")
        for key, value in camera.sadp.items():
            lines.append(f"          {key}: {value}")
        if camera.activated is False:
            lines.append("          !! NOT ACTIVATED -- set an admin password before it will stream")
        if 554 in camera.open_ports:
            lines.append(f"          RTSP main: rtsp://<user>:<pass>@{camera.host}:554/Streaming/Channels/101")
            lines.append(f"          RTSP sub : rtsp://<user>:<pass>@{camera.host}:554/Streaming/Channels/102")
        if 80 in camera.open_ports:
            lines.append(f"          Web UI   : http://{camera.host}/")
    lines.append("")
    lines.append("=" * 72)
    lines.append(f"Found {len(cameras)} camera(s).")
    return "\n".join(lines)


def _activated_value(raw: str | None) -> bool | None:
    if raw is None or raw == "":
        return None
    return raw.lower() == "true"


def _normalize_mac(raw: str) -> str:
    return raw.strip().lower().replace("-", ":")


def _sadp_probe() -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        f"<Probe><Uuid>{uuid.uuid4()}</Uuid><Types>inquiry</Types></Probe>"
    ).encode()


def _sadp_destinations(cidr: str | None) -> tuple[tuple[str, int], ...]:
    addresses = [SADP_MULTICAST_ADDR, "255.255.255.255"]
    if cidr:
        try:
            addresses.append(str(ipaddress.ip_network(cidr, strict=False).broadcast_address))
        except ValueError:
            pass
    deduped = list(dict.fromkeys(addresses))
    return tuple((address, SADP_PORT) for address in deduped)


def _open_sadp_socket() -> socket.socket | None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        reuse_port = getattr(socket, "SO_REUSEPORT", None)
        if reuse_port is not None:
            try:
                sock.setsockopt(socket.SOL_SOCKET, reuse_port, 1)
            except OSError as exc:
                LOGGER.debug("could not enable SADP SO_REUSEPORT: %s", exc)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
        try:
            sock.bind(("", SADP_PORT))
        except OSError as bind_error:
            LOGGER.warning(
                "could not bind SADP UDP %s; falling back to an ephemeral source port, "
                "so Hikvision broadcast replies to %s may be missed: %s",
                SADP_PORT,
                SADP_PORT,
                bind_error,
            )
            try:
                sock.bind(("", 0))
            except OSError as fallback_error:
                LOGGER.warning("could not open fallback SADP UDP socket; SADP discovery disabled: %s", fallback_error)
                sock.close()
                return None
            # Degraded fallback: probes still go out and the warning is visible,
            # but many Hikvision devices answer on UDP 37020, not this source port.
            return sock
        try:
            mreq = struct.pack("4sl", socket.inet_aton(SADP_MULTICAST_ADDR), socket.INADDR_ANY)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        except OSError as exc:
            LOGGER.warning("could not join SADP multicast group; continuing with broadcast receive: %s", exc)
        return sock
    except OSError as exc:
        LOGGER.warning("could not configure SADP UDP socket; SADP discovery disabled: %s", exc)
        sock.close()
        return None


def _parse_sadp_message(data: bytes) -> dict[str, str]:
    try:
        root = ET.fromstring(data.decode("utf-8", "ignore"))
    except ET.ParseError:
        return {}
    info: dict[str, str] = {}
    for element in root.iter():
        key = _xml_local_name(element.tag)
        if key not in SADP_FIELDS or element.text is None:
            continue
        value = element.text.strip()
        if value:
            info[key] = value
    return info


def _sadp_result_key(info: dict[str, str], source_host: str) -> str:
    if _valid_ipv4(source_host):
        return source_host
    declared_host = info.get("IPv4Address", "")
    if _valid_ipv4(declared_host):
        return declared_host
    return source_host


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _valid_ipv4(value: str) -> bool:
    try:
        return ipaddress.ip_address(value).version == 4
    except ValueError:
        return False


def _sadp_recv_timeout(*, deadline: float, next_probe_at: float, probes_left: int) -> float:
    now = time.monotonic()
    next_wait = max(next_probe_at - now, 0.0) if probes_left else max(deadline - now, 0.0)
    deadline_wait = max(deadline - now, 0.0)
    wait = min(next_wait, deadline_wait) if probes_left else deadline_wait
    return min(max(wait, 0.01), 0.25)


def _ip_sort_key(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in value.split("."))
    except ValueError:
        return (999, 999, 999, 999)
