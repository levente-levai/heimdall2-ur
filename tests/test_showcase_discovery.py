from heimdall_vision.showcase.discovery import CameraCandidate, format_report, normalize_candidates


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

