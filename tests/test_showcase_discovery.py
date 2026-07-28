import logging
import socket

import pytest

from heimdall_vision.showcase import discovery
from heimdall_vision.showcase.discovery import CameraCandidate, format_report, normalize_candidates, sadp_listen

SADP_REPLY = b"""<?xml version="1.0" encoding="utf-8"?>
<ProbeMatch>
  <IPv4Address>192.168.1.64</IPv4Address>
  <MAC>ac:b9:2f:92:3e:ed</MAC>
  <DeviceDescription>DS-2CD2T66G2-2I</DeviceDescription>
  <Activated>false</Activated>
  <DHCP>true</DHCP>
  <SoftwareVersion>V5.7.18</SoftwareVersion>
  <DeviceSN>DS-2CD2T66G2-2I012345</DeviceSN>
</ProbeMatch>"""


def test_normalize_candidates_merges_sources_and_sadp_metadata() -> None:
    cameras = normalize_candidates(
        alive=["192.168.50.42", "192.168.50.10"],
        arp={"192.168.50.42": "ac:b9:2f:00:00:01", "192.168.50.10": "de:ad:be:ef:00:01"},
        onvif={"192.168.50.41"},
        sadp={
            "192.168.50.41": {
                "IPv4Address": "192.168.50.41",
                "MAC": "44:47:cc:00:00:02",
                "DeviceDescription": "DS-2CD2T66G2-2I",
                "Activated": "true",
            }
        },
        port_probe=lambda ip, port: ip == "192.168.50.42" and port == 554,
    )

    assert [camera.host for camera in cameras] == ["192.168.50.41", "192.168.50.42"]
    assert cameras[0].model == "DS-2CD2T66G2-2I"
    assert cameras[0].activated is True
    assert cameras[0].sources == ("SADP", "ONVIF")
    assert cameras[1].vendor == "Hikvision"
    assert cameras[1].open_ports == (554,)


def test_normalize_candidates_normalizes_sadp_mac_for_vendor_fallback() -> None:
    cameras = normalize_candidates(
        alive=[],
        arp={},
        onvif=set(),
        sadp={
            "192.168.0.228": {
                "IPv4Address": "192.168.0.228",
                "MAC": "ac-b9-2f-92-3e-ed",
                "Activated": "true",
            }
        },
        port_probe=lambda _ip, _port: False,
    )

    assert len(cameras) == 1
    assert cameras[0].mac == "ac:b9:2f:92:3e:ed"
    assert cameras[0].vendor == "Hikvision"
    assert cameras[0].to_api_record() == {
        "host": "192.168.0.228",
        "mac": "ac:b9:2f:92:3e:ed",
        "model": "Hikvision",
        "activated": True,
    }
    assert cameras[0].sadp["MAC"] == "ac-b9-2f-92-3e-ed"


def test_format_report_keeps_legacy_cli_details() -> None:
    report = format_report(
        [
            CameraCandidate(
                host="192.168.50.41",
                mac="44:47:cc:00:00:02",
                model="DS-2CD2T66G2-2I",
                activated=False,
                vendor="Hikvision",
                open_ports=(80, 554),
                sources=("SADP",),
                sadp={"Activated": "false"},
            )
        ]
    )

    assert "CAMERA  192.168.50.41" in report
    assert "RTSP main: rtsp://<user>:<pass>@192.168.50.41:554/Streaming/Channels/101" in report
    assert "!! NOT ACTIVATED -- set an admin password before it will stream" in report


def test_format_report_handles_no_cameras() -> None:
    report = format_report([])

    assert "No cameras found." in report
    assert "Found 0 camera(s)." in report


def test_sadp_listen_sends_inquiry_to_all_broadcasts_and_uses_source_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_socket = _FakeSadpSocket(replies=[(SADP_REPLY, ("192.168.0.228", discovery.SADP_PORT))])
    monkeypatch.setattr(discovery.socket, "socket", lambda _family, _kind: fake_socket)

    sadp = sadp_listen(0, cidr="192.168.0.0/24")

    destinations = {destination for _data, destination in fake_socket.sent}
    assert destinations == {
        ("239.255.255.250", discovery.SADP_PORT),
        ("255.255.255.255", discovery.SADP_PORT),
        ("192.168.0.255", discovery.SADP_PORT),
    }
    assert all(b"<Types>inquiry</Types>" in data for data, _destination in fake_socket.sent)
    assert "192.168.0.228" in sadp
    assert sadp["192.168.0.228"]["IPv4Address"] == "192.168.1.64"

    cameras = normalize_candidates(alive=[], arp={}, onvif=set(), sadp=sadp, port_probe=lambda _ip, _port: False)
    assert len(cameras) == 1
    assert cameras[0].host == "192.168.0.228"
    assert cameras[0].model == "DS-2CD2T66G2-2I"
    assert cameras[0].activated is False
    assert cameras[0].to_api_record()["activated"] is False


def test_sadp_listen_continues_when_multicast_join_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_socket = _FakeSadpSocket(
        replies=[(SADP_REPLY, ("192.168.0.187", discovery.SADP_PORT))],
        fail_multicast_join=True,
    )
    monkeypatch.setattr(discovery.socket, "socket", lambda _family, _kind: fake_socket)

    with caplog.at_level(logging.WARNING, logger=discovery.__name__):
        sadp = sadp_listen(0, cidr="192.168.0.0/24")

    assert fake_socket.binds == [("", discovery.SADP_PORT)]
    assert "could not join SADP multicast group" in caplog.text
    assert sadp["192.168.0.187"]["DeviceDescription"] == "DS-2CD2T66G2-2I"


def test_sadp_listen_bind_failure_uses_degraded_fallback_and_still_sends_probe(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_socket = _FakeSadpSocket(fail_sadp_bind=True)
    monkeypatch.setattr(discovery.socket, "socket", lambda _family, _kind: fake_socket)

    with caplog.at_level(logging.WARNING, logger=discovery.__name__):
        sadp = sadp_listen(0, cidr="192.168.0.0/24")

    assert fake_socket.binds == [("", discovery.SADP_PORT), ("", 0)]
    assert {destination for _data, destination in fake_socket.sent}
    assert "broadcast replies to 37020 may be missed" in caplog.text
    assert sadp == {}


def test_sadp_listen_ignores_self_echoed_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_socket = _FakeSadpSocket(
        replies=[
            (
                b'<Probe><Uuid>ignored</Uuid><Types>inquiry</Types></Probe>',
                ("192.168.0.186", discovery.SADP_PORT),
            )
        ],
    )
    monkeypatch.setattr(discovery.socket, "socket", lambda _family, _kind: fake_socket)

    sadp = sadp_listen(0, cidr="192.168.0.0/24")

    assert sadp == {}


def test_discover_cameras_passes_computed_cidr_to_sadp(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_cidrs: list[str | None] = []
    monkeypatch.setattr(discovery, "arp_table", lambda: {})
    monkeypatch.setattr(discovery, "onvif_discover", lambda timeout: set())
    monkeypatch.setattr(discovery, "sadp_listen", lambda _seconds, *, cidr=None: seen_cidrs.append(cidr) or {})

    cameras = discovery.discover_cameras(subnet="192.168.0.0/24", skip_sweep=True)

    assert cameras == []
    assert seen_cidrs == ["192.168.0.0/24"]


class _FakeSadpSocket:
    def __init__(
        self,
        *,
        replies: list[tuple[bytes, tuple[str, int]]] | None = None,
        fail_sadp_bind: bool = False,
        fail_multicast_join: bool = False,
    ) -> None:
        self.replies = list(replies or [])
        self.fail_sadp_bind = fail_sadp_bind
        self.fail_multicast_join = fail_multicast_join
        self.binds: list[tuple[str, int]] = []
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.sockopts: list[tuple[int, int, object]] = []
        self.timeout: float | None = None
        self.closed = False

    def __enter__(self) -> "_FakeSadpSocket":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def setsockopt(self, level: int, option: int, value: object) -> None:
        self.sockopts.append((level, option, value))
        if self.fail_multicast_join and level == socket.IPPROTO_IP and option == socket.IP_ADD_MEMBERSHIP:
            raise OSError("multicast join denied")

    def bind(self, address: tuple[str, int]) -> None:
        self.binds.append(address)
        if self.fail_sadp_bind and address[1] == discovery.SADP_PORT:
            raise OSError("address already in use")

    def sendto(self, data: bytes, destination: tuple[str, int]) -> None:
        self.sent.append((data, destination))

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def recvfrom(self, _size: int) -> tuple[bytes, tuple[str, int]]:
        if not self.replies:
            raise TimeoutError
        return self.replies.pop(0)

    def close(self) -> None:
        self.closed = True
