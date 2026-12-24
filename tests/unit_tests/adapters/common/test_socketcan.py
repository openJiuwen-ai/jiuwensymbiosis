# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SocketCAN discovery names links by adapter serial, only reads, and never transmits."""

from __future__ import annotations

import dataclasses
import errno
import functools
import hashlib
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from jiuwensymbiosis.adapters._common import socketcan
from jiuwensymbiosis.adapters._common.socketcan import BusSample, CanInterface, RuleEntry

from ._kinematic_fakes import advancing_clock

# Synthetic adapter serials (same shape as a candleLight STM32 unique id).
_SERIAL_A = "TEST0000000000000000000A"
_SERIAL_B = "TEST0000000000000000000B"
_SO_RXQ_OVFL = 40  # asm-generic/socket.h (x86, ARM)


def _usb_link(
    root: Path,
    name: str,
    *,
    serial: str | None,
    port: str,
    operstate: str = "up",
    dev_port: str = "0",
    flags: str | None = None,
) -> None:
    """A gs_usb link laid out as sysfs does: ``class/net/<name>`` links to the net directory under the
    USB interface, whose parent is the USB device; ``device`` and ``device/driver`` are symlinks."""
    usb_device = root / "devices" / "usb1" / port
    interface = usb_device / f"{port}:1.0"
    interface.mkdir(parents=True, exist_ok=True)
    (usb_device / "idVendor").write_text("1d50\n")
    (usb_device / "product").write_text("candleLight USB to CAN adapter\n")
    if serial is not None:
        (usb_device / "serial").write_bytes(f"{serial}\n".encode())
    driver = root / "bus" / "usb" / "drivers" / "gs_usb"
    driver.mkdir(parents=True, exist_ok=True)
    if not (interface / "driver").is_symlink():
        (interface / "driver").symlink_to(driver)
    net = interface / "net" / name
    net.mkdir(parents=True)
    (net / "type").write_text("280\n")
    (net / "operstate").write_text(f"{operstate}\n")
    (net / "dev_port").write_text(f"{dev_port}\n")
    if flags is not None:
        (net / "flags").write_text(f"{flags}\n")
    (net / "device").symlink_to(interface)
    (root / "class" / "net").mkdir(parents=True, exist_ok=True)
    (root / "class" / "net" / name).symlink_to(net)


@pytest.fixture
def sysfs(tmp_path: Path) -> Path:
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4", dev_port="1")
    _usb_link(tmp_path, "can0", serial=_SERIAL_B, port="1-3.2", operstate="down")
    eth = tmp_path / "devices" / "eth0"
    eth.mkdir(parents=True)
    (eth / "type").write_text("1\n")
    (tmp_path / "class" / "net" / "eth0").symlink_to(eth)
    return tmp_path / "class" / "net"


def _executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def system_ip(tmp_path: Path, monkeypatch) -> Path:
    """An executable standing in for the system ``ip``; the module looks nowhere else."""
    ip = _executable(tmp_path / "sbin" / "ip", "exit 0")
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(ip),))
    return ip


def _details(name: str) -> dict | None:
    if name != "can_left":
        return None
    return {
        "operstate": "UP",
        "flags": ["NOARP", "UP", "LOWER_UP", "ECHO"],
        "linkinfo": {"info_kind": "can", "info_data": {"state": "ERROR-ACTIVE", "bittiming": {"bitrate": 1000000}}},
    }


def _link(name: str, serial: str | None, *, channel: int | None = 0, port: str = "1-5.4", **state) -> CanInterface:
    fields = {
        "usb_product": "candleLight USB to CAN adapter",
        "driver": "gs_usb",
        "operstate": "UP",
        "bitrate": 1000000,
        "can_state": "ERROR-ACTIVE",
        **state,
    }
    return CanInterface(name=name, adapter_serial=serial, usb_port=port, channel=channel, **fields)


def _entry(name: str = "can_left", serial: str = _SERIAL_A, channel: int = 0, bitrate: int = 1_000_000) -> RuleEntry:
    return RuleEntry(name=name, adapter_serial=serial, channel=channel, bitrate=bitrate)


# --- links -------------------------------------------------------------------------------------------


def test_links_report_adapter_serial_port_product_driver_channel_and_bus_settings(sysfs):
    links = socketcan.list_can_interfaces(sysfs_root=str(sysfs), link_details=_details)

    assert [link.name for link in links] == ["can0", "can_left"]  # eth0 is not a CAN link
    left = links[1]
    assert (left.adapter_serial, left.usb_port, left.usb_product, left.driver, left.channel) == (
        _SERIAL_A,
        "1-5.4",
        "candleLight USB to CAN adapter",
        "gs_usb",
        1,
    )
    assert (left.operstate, left.bitrate, left.can_state) == ("UP", 1000000, "ERROR-ACTIVE")
    assert left.admin_up is True and left.is_up is True
    # Without netlink details or sysfs flags, the sysfs operstate still says whether the link is usable.
    down = links[0]
    assert down.operstate == "down" and down.is_up is False and down.admin_up is None and down.bitrate is None


def test_a_missing_sysfs_directory_means_no_links(tmp_path):
    assert socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "absent"), link_details=_details) == []


def test_a_link_without_a_usb_device_has_no_adapter_fields(tmp_path):
    net = tmp_path / "vcan0"
    net.mkdir()
    (net / "type").write_text("280\n")

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path), link_details=lambda _name: None)

    assert (link.adapter_serial, link.usb_port, link.usb_product, link.driver, link.channel) == (None,) * 5


def test_up_means_brought_up_when_known_else_the_operstate():
    assert _link("can_left", _SERIAL_A, operstate="DOWN", admin_up=True).is_up is True  # bus-off
    assert _link("can_left", _SERIAL_A, operstate="UNKNOWN", admin_up=False).is_up is False
    assert _link("can_left", _SERIAL_A, operstate="unknown").is_up is True  # vcan and some drivers
    assert _link("can_left", _SERIAL_A, operstate=None).is_up is None


def test_bus_off_and_admin_state_are_read_from_ip_flags(sysfs):
    def details(name):
        return {"operstate": "DOWN", "flags": ["UP"], "linkinfo": {"info_data": {"state": "BUS-OFF"}}}

    links = socketcan.list_can_interfaces(sysfs_root=str(sysfs), link_details=details)

    assert all(link.admin_up and link.is_up and link.can_state == "BUS-OFF" for link in links)


@pytest.mark.parametrize(("flags", "up"), [("0x40081", True), ("0x80", False), ("0x1003", True), ("up", None)])
def test_without_ip_the_up_flag_comes_from_sysfs(tmp_path, flags, up):
    """A bus-off link reads operstate down; its IFF_UP flag still says it is up, so it is listened to."""
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4", operstate="down", flags=flags)

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"), link_details=lambda _: None)

    assert link.admin_up is up and link.is_up is (up if up is not None else False)


@pytest.mark.parametrize(
    "details",
    [
        {"operstate": 5, "linkinfo": "can"},
        {"operstate": "", "linkinfo": {"info_data": []}},
        {"operstate": ["UP"], "linkinfo": {"info_data": []}},
        {"linkinfo": {"info_data": {"bittiming": None, "state": 3}}},
        {"linkinfo": {"info_data": {"bittiming": {"bitrate": True}, "state": ""}}},
        {"flags": "UP", "linkinfo": {"info_data": {"bittiming": ["bitrate"]}}},
    ],
)
def test_unexpected_ip_json_shapes_are_ignored(sysfs, details):
    links = socketcan.list_can_interfaces(sysfs_root=str(sysfs), link_details=lambda _name: details)

    left = links[1]
    assert left.operstate == "up"  # falls back to sysfs
    assert (left.bitrate, left.can_state, left.admin_up) == (None, None, None)


@pytest.mark.parametrize("dev_port", ["²", "１", "1x", ""])
def test_a_dev_port_that_is_not_an_ascii_number_leaves_the_channel_unknown(tmp_path, dev_port):
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4", dev_port=dev_port)

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"), link_details=lambda _: None)
    entries, left_out = socketcan.rule_links([link], bitrate=1_000_000)

    assert link.channel is None
    assert entries == [] and "dev_port" in left_out[0][1]


@pytest.mark.parametrize("serial", [f" {_SERIAL_A}", f"{_SERIAL_A} ", f"{_SERIAL_A}\f", f"{_SERIAL_A}\r", "A\tB"])
def test_a_serial_keeps_all_but_the_kernels_newline_so_no_rule_matches_another_adapter(tmp_path, serial):
    """udev strips other trailing whitespace than ours; a serial with any is left out, not cut to another's."""
    _usb_link(tmp_path, "can_left", serial=serial, port="1-5.4")

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"), link_details=lambda _: None)
    entries, left_out = socketcan.rule_links([link], bitrate=1_000_000)

    assert link.adapter_serial == serial
    assert entries == [] and "cannot be matched exactly" in left_out[0][1]


def _recording_ip(tmp_path: Path, monkeypatch, output: str, *, exit_code: int = 0) -> Path:
    """A system ``ip`` that records its argv, one argument per line, and prints ``output``."""
    argv = tmp_path / "ip-argv.txt"
    ip = _executable(
        tmp_path / "sbin" / "ip",
        f"printf '%s\\n' \"$@\" > '{argv}'\nprintf '%s' '{output}'\nexit {exit_code}",
    )
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(ip),))
    return argv


def test_bus_settings_come_from_one_fixed_ip_argv_without_a_shell(tmp_path, monkeypatch):
    name = "can$(touch${IFS}pwned)"  # a link name is whatever root chose; a shell would run this
    _usb_link(tmp_path, name, serial=_SERIAL_A, port="1-5.4")
    output = (
        '[{"operstate":"UP","flags":["UP"],'
        '"linkinfo":{"info_data":{"state":"ERROR-PASSIVE","bittiming":{"bitrate":500000}}}}]'
    )
    argv = _recording_ip(tmp_path, monkeypatch, output)
    monkeypatch.chdir(tmp_path)

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"))

    assert argv.read_text().splitlines() == ["-details", "-json", "link", "show", "dev", name]
    assert not (tmp_path / "pwned").exists()
    assert (link.operstate, link.bitrate, link.can_state, link.admin_up) == ("UP", 500000, "ERROR-PASSIVE", True)


@pytest.mark.parametrize(("output", "exit_code"), [("[{}]", 1), ("not json", 0), ("{}", 0), ("[]", 0)])
def test_an_ip_that_fails_or_answers_nonsense_leaves_the_bus_settings_unknown(tmp_path, monkeypatch, output, exit_code):
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4", flags="0x1003")
    _recording_ip(tmp_path, monkeypatch, output, exit_code=exit_code)

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"))

    assert (link.operstate, link.bitrate, link.can_state) == ("up", None, None)
    assert link.admin_up is True  # from sysfs flags


def test_an_ip_that_prints_bytes_outside_utf8_falls_back_to_sysfs(tmp_path, monkeypatch):
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4", operstate="down", flags="0x40081")
    ip = _executable(tmp_path / "sbin" / "ip", "printf '\\377\\376'")
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(ip),))

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"))

    assert link.admin_up is True and link.is_up is True and link.bitrate is None


def test_an_ip_that_hangs_is_given_up_on(tmp_path, monkeypatch):
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4")
    ip = _executable(tmp_path / "sbin" / "ip", "exec sleep 30")
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(ip),))
    monkeypatch.setattr(socketcan, "_IP_TIMEOUT_S", 0.2)
    started = time.monotonic()

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"))

    assert time.monotonic() - started < 10 and link.operstate == "up" and link.bitrate is None


def test_without_an_executable_system_ip_no_query_runs(tmp_path, monkeypatch):
    _usb_link(tmp_path, "can_left", serial=_SERIAL_A, port="1-5.4")
    not_executable = tmp_path / "sbin" / "ip"
    not_executable.parent.mkdir()
    not_executable.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(not_executable), str(tmp_path / "bin" / "ip")))

    (link,) = socketcan.list_can_interfaces(sysfs_root=str(tmp_path / "class" / "net"))

    assert link.operstate == "up" and link.bitrate is None
    with pytest.raises(FileNotFoundError, match="no executable ip"):
        socketcan.udev_rules([_entry()])


def test_the_rule_takes_the_first_executable_candidate(tmp_path, monkeypatch):
    skipped = tmp_path / "usr" / "sbin" / "ip"
    skipped.parent.mkdir(parents=True)
    skipped.write_text("#!/bin/sh\n")  # not executable
    ip = _executable(tmp_path / "sbin" / "ip", "exit 0")
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(skipped), str(ip)))

    assert f'RUN+="{ip} link set dev can_left up"' in socketcan.udev_rules([_entry()])


def test_ip_is_looked_for_only_in_root_owned_system_directories():
    """The rule runs ``ip`` as root on every plug: no candidate may be relative or user-writable by design."""
    assert socketcan._IP_CANDIDATES
    for candidate in socketcan._IP_CANDIDATES:
        path = Path(candidate)
        assert path.is_absolute() and path.name == "ip"
        assert str(path.parent) in {"/usr/sbin", "/sbin", "/usr/bin", "/bin"}


# --- rules for links plugged in now -------------------------------------------------------------------


def test_rule_keeps_only_given_names_and_says_why_the_rest_are_left_out():
    links = [
        _link("can_left", _SERIAL_A),
        _link("can0", _SERIAL_B),
        _link("can5", "TEST5"),  # a hand-given name in the kernel's form is still plug-order dependent
        _link("can10", "TEST10"),
        _link("can_usb", None),
        _link("no_port", "TESTP", channel=None),
        _link("twin_a", "CLONE", port="1-1"),
        _link("twin_b", "CLONE", port="1-2"),
        _link("twin_c", "CLONE", channel=1, port="1-3"),
    ]

    entries, left_out = socketcan.rule_links(links, bitrate=500_000)

    assert entries == [_entry("can_left", bitrate=500_000), _entry("twin_c", "CLONE", channel=1, bitrate=500_000)]
    reasons = {link.name: reason for link, reason in left_out}
    assert "plug order" in reasons["can0"] and "sudo ip link set dev can0 down" in reasons["can0"]
    assert "plug order" in reasons["can5"] and "plug order" in reasons["can10"]
    assert "serial" in reasons["can_usb"] and "dev_port" in reasons["no_port"]
    assert "another adapter" in reasons["twin_a"] and "another adapter" in reasons["twin_b"]


def test_two_channels_of_one_adapter_on_one_dev_port_are_named_as_such():
    """A driver that does not set dev_port per channel reports 0 for both: that is not a second adapter."""
    links = [_link("can_a", "DUAL", port="1-4"), _link("can_b", "DUAL", port="1-4")]

    entries, left_out = socketcan.rule_links(links, bitrate=1_000_000)

    assert entries == []
    assert all("same adapter" in reason and "dev_port" in reason for _, reason in left_out)


def test_udev_rule_names_by_serial_and_channel_and_brings_link_up(system_ip):
    text = socketcan.udev_rules([_entry("can_right", _SERIAL_B, channel=1, bitrate=500_000), _entry("can_left")])

    assert text == (
        f"{socketcan.RULES_HEADER}\n"
        "# plug order, USB port and hub) and brings them up. Regenerate instead of editing by hand.\n"
        f'ACTION=="add", SUBSYSTEM=="net", ATTR{{type}}=="280", ATTRS{{serial}}=="{_SERIAL_A}", '
        f'ATTR{{dev_port}}=="0", NAME="can_left", RUN+="{system_ip} link set dev can_left type can bitrate 1000000", '
        f'RUN+="{system_ip} link set dev can_left up"\n'
        f'ACTION=="add", SUBSYSTEM=="net", ATTR{{type}}=="280", ATTRS{{serial}}=="{_SERIAL_B}", '
        f'ATTR{{dev_port}}=="1", NAME="can_right", RUN+="{system_ip} link set dev can_right type can bitrate 500000", '
        f'RUN+="{system_ip} link set dev can_right up"\n'
    )


@pytest.mark.parametrize("name", ["l", "master", "up", "dev", "type"])
def test_a_name_ip_could_read_as_a_keyword_follows_dev(system_ip, name):
    text = socketcan.udev_rules([_entry(name)])

    assert f'NAME="{name}", RUN+="{system_ip} link set dev {name} type can bitrate 1000000"' in text
    assert f'RUN+="{system_ip} link set dev {name} up"' in text


def test_rule_runs_ip_from_a_system_path_even_when_path_has_another(tmp_path, monkeypatch, system_ip):
    planted = _executable(tmp_path / "bin" / "ip", "")
    monkeypatch.setenv("PATH", f"{planted.parent}:/usr/sbin:/usr/bin")

    text = socketcan.udev_rules([_entry()])

    assert str(planted) not in text and f'RUN+="{system_ip} link set dev can_left up"' in text


@pytest.mark.parametrize(
    "entry",
    [
        _entry("can0"),
        _entry("can10"),
        _entry("a" * 16),
        _entry("can left"),
        _entry("cän"),
        _entry(""),
        _entry(serial='bad"serial'),
        *(_entry(serial=f"TEST{glob}") for glob in "*?[]|"),
        _entry(serial="S\nRUN+=/tmp/x"),
        _entry(serial="A" * 127),
        _entry(serial="TÉST"),
        _entry(serial=""),
        _entry(channel=-1),
        _entry(channel=True),
        _entry(bitrate=True),
        *(_entry(bitrate=bitrate) for bitrate in (0, 1, 1000, 500, 999_999, 1_000_001, 2_000_000)),
        _entry(bitrate=500_000.0),
    ],
)
def test_udev_rule_rejects_values_udev_the_kernel_or_the_controller_would_misread(entry, system_ip):
    with pytest.raises(ValueError, match="cannot name"):
        socketcan.udev_rules([entry])


@pytest.mark.parametrize(
    "entry",
    [_entry("a" * 15), _entry("x-y_z9"), _entry(serial="A" * 126), _entry(serial="a.b:c-d_0")]
    + [_entry(bitrate=bitrate) for bitrate in (10_000, 20_000, 50_000, 100_000, 125_000, 250_000, 500_000, 800_000)],
)
def test_udev_rule_accepts_values_at_the_edge_of_the_whitelists(entry, system_ip):
    assert f'NAME="{entry.name}"' in socketcan.udev_rules([entry])


@pytest.mark.parametrize("twin", [_entry("can_spare"), _entry(serial=_SERIAL_B)])
def test_udev_rule_rejects_two_rules_for_one_adapter_channel_or_one_name(twin, system_ip):
    with pytest.raises(ValueError, match="share"):
        socketcan.udev_rules([_entry(), twin])


# --- rules installed earlier ----------------------------------------------------------------------------

# The form the first version of this tool installed (``link set NAME``, as on a bench machine) and
# the current form (``link set dev NAME``), written out literally.
_INSTALLED_OLD = (
    'ACTION=="add", SUBSYSTEM=="net", ATTR{type}=="280", ATTRS{serial}=="TESTOLD0000000000000000A", '
    'ATTR{dev_port}=="0", NAME="can_left", RUN+="/usr/sbin/ip link set can_left type can bitrate 1000000", '
    'RUN+="/usr/sbin/ip link set can_left up"'
)
_INSTALLED_NEW = (
    'ACTION=="add", SUBSYSTEM=="net", ATTR{type}=="280", ATTRS{serial}=="TESTNEW0000000000000000B", '
    'ATTR{dev_port}=="1", NAME="master", RUN+="/sbin/ip link set dev master type can bitrate 500000", '
    'RUN+="/sbin/ip link set dev master up"'
)


def _rule_line(name: str, serial: str, channel: str = "0", bitrate: str = "1000000", ip: str = "/sbin/ip") -> str:
    return (
        f'ACTION=="add", SUBSYSTEM=="net", ATTR{{type}}=="280", ATTRS{{serial}}=="{serial}", '
        f'ATTR{{dev_port}}=="{channel}", NAME="{name}", RUN+="{ip} link set dev {name} type can bitrate {bitrate}", '
        f'RUN+="{ip} link set dev {name} up"'
    )


def test_installed_rules_in_the_old_and_the_new_form_are_kept_and_written_in_the_new_one(system_ip):
    installed = "\n".join([socketcan.RULES_HEADER, _INSTALLED_OLD, _INSTALLED_NEW, ""])

    kept, dropped = socketcan.carry_over(installed, [])
    text = socketcan.udev_rules(kept)

    assert dropped == []
    assert kept == [
        _entry("can_left", "TESTOLD0000000000000000A"),
        _entry("master", "TESTNEW0000000000000000B", channel=1, bitrate=500_000),
    ]
    assert f'RUN+="{system_ip} link set dev can_left type can bitrate 1000000"' in text
    assert f'RUN+="{system_ip} link set dev master up"' in text
    assert "/usr/sbin/ip" not in text and "link set can_left" not in text


def test_installed_rules_of_absent_adapters_are_kept_and_everything_else_is_dropped_with_a_reason():
    installed = "\n".join(
        [
            socketcan.RULES_HEADER,
            _rule_line("can_spare", "TESTC", bitrate="500000", ip="/opt/other/ip"),  # 2: kept
            _rule_line("can_left", _SERIAL_A),  # 3: its adapter channel is plugged in now
            _rule_line("can_old", "TESTD"),  # 4: link can_old exists now (another adapter)
            _rule_line("can_glob", "TEST*"),  # 5: serial fails the whitelist
            _rule_line("can_fast", "TESTE", bitrate="2000000"),  # 6: bitrate out of range
            _rule_line("can_x", "TESTF", channel="１"),  # 7: not an ASCII number
            'ACTION=="add", RUN+="/tmp/payload"',  # 8: not a line this tool writes
            _rule_line("can9", "TESTG"),  # 9: kernel name
            _rule_line("twin_a", "TESTH"),  # 10, 11: one adapter channel twice
            _rule_line("twin_b", "TESTH"),
            _rule_line("same", "TESTI"),  # 12, 13: one name twice
            _rule_line("same", "TESTJ"),
            _rule_line("can_y", "TESTK", channel="1x"),  # 14: hand-edited channel
            _rule_line("can_z", "TESTL") + ', RUN+="/tmp/x"',  # 15: more after the rule
            _rule_line("can_long", "A" * 127),  # 16: longer than a USB string
            "",
        ]
    )
    links = [_link("can_left", _SERIAL_A), _link("can_old", "TESTZ")]

    kept, dropped = socketcan.carry_over(installed, links)

    assert kept == [_entry("can_spare", "TESTC", bitrate=500_000)]
    reasons = dict(item.split(": ", 1) for item in dropped)
    assert list(reasons) == [f"line {n}" for n in range(3, 17)]  # in line order
    assert "plugged in now as link can_left" in reasons["line 3"] and "named can_old" in reasons["line 4"]
    assert "cannot be matched exactly" in reasons["line 5"] and "bitrate" in reasons["line 6"]
    assert "decimal" in reasons["line 7"] and "form" in reasons["line 8"] and "kernel name" in reasons["line 9"]
    assert "same adapter channel" in reasons["line 10"] and "same adapter channel" in reasons["line 11"]
    assert "also gives the name same" in reasons["line 12"] and "also gives the name same" in reasons["line 13"]
    assert "decimal" in reasons["line 14"] and "form" in reasons["line 15"]
    assert "cannot be matched exactly" in reasons["line 16"]


def test_an_installed_rule_stays_unless_its_own_adapter_channel_is_plugged_in():
    """Channel 0 of a two-channel adapter plugged in does not replace the rule for its channel 1."""
    installed = "\n".join([_rule_line("left", "DUAL", channel="0"), _rule_line("right", "DUAL", channel="1")])

    kept, dropped = socketcan.carry_over(installed, [_link("left", "DUAL", channel=0)])

    assert kept == [_entry("right", "DUAL", channel=1)]
    assert len(dropped) == 1 and dropped[0].startswith("line 1: its adapter channel is plugged in now as link left,")


def test_a_renamed_link_replaces_the_installed_rule_of_its_adapter_channel():
    kept, dropped = socketcan.carry_over(_rule_line("can_old", _SERIAL_A), [_link("can_new", _SERIAL_A)])

    assert kept == [] and "plugged in now as link can_new" in dropped[0]


def test_the_link_name_in_a_drop_reason_is_escaped():
    kept, dropped = socketcan.carry_over(_rule_line("can_old", _SERIAL_A), [_link("x\ny\x1b", _SERIAL_A)])

    assert kept == [] and "link 'x\\ny\\x1b'" in dropped[0] and "\n" not in dropped[0]


def test_installed_lines_are_split_only_where_udev_splits_them():
    """udev ends a line at \\n (after an optional \\r): a vertical tab or form feed does not split it.

    No line with a control character in it is read as a rule, so a \\r that udev may take as a line
    end, here inside the ``ip`` path, cannot turn two broken lines into a kept rule.
    """
    crlf = _rule_line("can_crlf", "TESTM") + "\r\n"
    joined = _rule_line("can_a", "TESTN") + "\x0b" + _rule_line("can_b", "TESTO")
    split_ip = _rule_line("can_r", "TESTR", ip="/sbin/i\rp")
    installed = "\n".join([crlf + joined, _rule_line("can_c", "TESTP") + "\f", split_ip])

    kept, dropped = socketcan.carry_over(installed, [])

    assert kept == [_entry("can_crlf", "TESTM")]
    assert dropped == [f"line {n}: not a rule in the form jiuwensymbiosis-can writes" for n in (2, 3, 4)]


def test_a_backslash_continuation_drops_both_lines_it_joins():
    installed = "\n".join(
        [
            _rule_line("can_a", "TESTA") + ", \\",  # 1: udev appends the next rule line to this one
            "# a comment does not end the continuation",
            _rule_line("can_b", "TESTB"),  # 3: appended to line 1
            _rule_line("can_c", "TESTC") + "\\",  # 4: continues into a blank line, which ends it
            "",
            _rule_line("can_d", "TESTD"),  # 6: a rule of its own again
            "# a comment ending in a backslash is skipped whole \\",
            _rule_line("can_e", "TESTE"),  # 8: a rule of its own
        ]
    )

    kept, dropped = socketcan.carry_over(installed, [])

    assert kept == [_entry("can_d", "TESTD"), _entry("can_e", "TESTE")]
    assert dropped == [
        "line 1: it ends with a backslash, so udev appends the next line to it",
        "line 3: udev appends it to line 1, which ends with a backslash",
        "line 4: it ends with a backslash, so udev appends the next line to it",
    ]


def test_carry_over_drops_the_saved_rule_if_kernel_named_links_share_an_adapter_channel():
    installed = _rule_line("can_left", _SERIAL_A)
    links = [_link("can0", _SERIAL_A), _link("can1", _SERIAL_A)]

    kept, dropped = socketcan.carry_over(installed, links)

    assert not kept
    assert len(dropped) == 1


def test_rule_links_reject_adapter_channels_with_the_same_udev_identity():
    links = [_link("can_left", _SERIAL_A), _link("can_right", _SERIAL_A + " ")]

    rules, omitted = socketcan.rule_links(links, bitrate=1_000_000)

    assert not rules
    assert [link for link, _reason in omitted] == links


def test_carry_over_requires_an_exact_serial_to_preserve_an_attached_rule():
    installed = _rule_line("can_left", _SERIAL_A)
    links = [_link("can0", _SERIAL_A + " ")]

    kept, dropped = socketcan.carry_over(installed, links)

    assert not kept
    assert len(dropped) == 1


def test_a_kept_rule_is_written_from_checked_values_not_copied(system_ip):
    installed = _rule_line("can_spare", "TESTC", ip="/opt/other/ip")

    kept, _ = socketcan.carry_over(installed, [])
    text = socketcan.udev_rules(kept)

    assert "/opt/other/ip" not in text and f'RUN+="{system_ip} link set dev can_spare up"' in text


# --- the install command ------------------------------------------------------------------------------


@pytest.fixture
def operator(tmp_path: Path, monkeypatch):
    """Simulate link operations and install only inside a temporary directory."""
    shell = shutil.which("sh")
    grep = shutil.which("grep")
    if shell is None or grep is None:
        pytest.skip("no POSIX shell or grep")
    bin_dir = tmp_path / "fakebin"
    log = tmp_path / "calls.log"
    installed = tmp_path / "installed.rules"
    installed.write_text("# previously installed\n")
    monkeypatch.setattr(socketcan, "UDEV_RULES_PATH", str(installed))
    record = f'printf "%s" "$0" >> "{log}"; for arg in "$@"; do printf "\t%s" "$arg" >> "{log}"; done; echo >> "{log}"'
    _executable(
        bin_dir / "sudo",
        f"""if [ "$1" = sh ]; then
    printf '%s\tsh\t%s\t%s\t%s\n' "$0" "$5" "$6" "$7" >> {shlex.quote(str(log))}
    [ "$7" = {shlex.quote(str(installed))} ] || exit 1
    [ "$FAIL_ON" != install ] || exit 1
    exec {shlex.quote(shell)} -c "$3" "$4" "$5" "$6" "$7"
fi
{record}
if [ -n "$FAIL_ON" ]; then case "$*" in *"$FAIL_ON"*) exit 1;; esac; fi
""",
    )
    (bin_dir / "grep").symlink_to(grep)
    ip = _executable(
        tmp_path / "sbin" / "ip",
        f'{record}\ncase " $DOWN " in *" $5 "*) exit 0;; esac\nprintf "3: %s: <UP>\n    bitrate %s\n" "$5" "$RATE"',
    )
    monkeypatch.setattr(socketcan, "_IP_CANDIDATES", (str(ip),))

    def run(command: str, *, fail_on: str = "", down: str = "", rate: int = 1_000_000):
        env = {"PATH": str(bin_dir), "FAIL_ON": fail_on, "DOWN": down, "RATE": str(rate)}
        result = subprocess.run(
            [shell, "-c", command], env=env, cwd=tmp_path, timeout=30, capture_output=True, text=True, check=False
        )
        calls = [line.split("\t") for line in log.read_text().splitlines()] if log.exists() else []
        log.unlink(missing_ok=True)
        return result, [[Path(call[0]).name, *call[1:]] for call in calls]

    run.ip = str(ip)
    run.installed = installed
    return run


@pytest.fixture
def rules_file(tmp_path):
    source = tmp_path / "-new rules's file.rules"
    source.write_text("# freshly generated\n")
    return source


def test_install_command_verifies_the_file_then_checks_each_named_link(rules_file, monkeypatch, operator):
    monkeypatch.chdir(rules_file.parent)
    entries = [_entry("can_left", _SERIAL_A), _entry("master", _SERIAL_B)]
    text = rules_file.read_text()
    command = socketcan.install_command(rules_file.name, entries, text=text)
    result, calls = operator(command)

    assert result.returncode == 0 and operator.installed.read_text() == text
    assert calls == [
        ["sudo", "sh", str(rules_file), hashlib.sha256(text.encode()).hexdigest(), str(operator.installed)],
        ["sudo", "udevadm", "control", "--reload-rules"],
        ["sudo", operator.ip, "link", "set", "dev", "can_left", "down"],
        ["sudo", "udevadm", "trigger", "--settle", "--action=add", "/sys/class/net/can_left"],
        ["ip", "-details", "link", "show", "dev", "can_left", "up"],
        ["sudo", operator.ip, "link", "set", "dev", "master", "down"],
        ["sudo", "udevadm", "trigger", "--settle", "--action=add", "/sys/class/net/master"],
        ["ip", "-details", "link", "show", "dev", "master", "up"],
    ]


def test_install_command_without_links_only_installs_and_reloads(operator, rules_file):
    command = socketcan.install_command(str(rules_file), [], text=rules_file.read_text())
    result, calls = operator(command)

    assert result.returncode == 0 and [call[:2] for call in calls] == [["sudo", "sh"], ["sudo", "udevadm"]]


@pytest.mark.parametrize(("fail_on", "steps"), [("install", 1), ("control", 2)])
def test_install_command_stops_before_any_link_goes_down_when_copy_or_reload_fails(
    operator, rules_file, fail_on, steps
):
    command = socketcan.install_command(str(rules_file), [_entry("can_left", _SERIAL_A)], text=rules_file.read_text())
    result, calls = operator(command, fail_on=fail_on)

    assert result.returncode != 0 and len(calls) == steps
    assert not any("down" in call for call in calls)


def test_install_command_preserves_the_installed_rules_if_the_generated_file_changed(operator, rules_file):
    command = socketcan.install_command(str(rules_file), [_entry("can_left", _SERIAL_A)], text=rules_file.read_text())
    rules_file.write_text("# edited after generation\n")

    result, calls = operator(command)

    assert result.returncode != 0 and "changed since generation" in result.stderr
    assert [call[:2] for call in calls] == [["sudo", "sh"]]
    assert operator.installed.read_text() == "# previously installed\n"
    assert not list(operator.installed.parent.glob(f"{operator.installed.name}.*"))


@pytest.mark.parametrize(
    ("down", "rate"), [("can_left", 1_000_000), ("", 800_000), ("", 10_000_000)], ids=["down", "wrong-rate", "prefix"]
)
def test_install_command_stops_at_a_link_that_did_not_return_with_the_expected_bitrate(
    operator, rules_file, down, rate
):
    entries = [_entry("can_left", _SERIAL_A), _entry("can_right", _SERIAL_B)]
    command = socketcan.install_command(str(rules_file), entries, text=rules_file.read_text())

    result, calls = operator(command, down=down, rate=rate)

    assert result.returncode != 0 and "can_left: expected an up CAN link at 1000000 bit/s" in result.stderr
    assert calls[-1] == ["ip", "-details", "link", "show", "dev", "can_left", "up"]
    assert not any("can_right" in arg for call in calls for arg in call)


# --- listening ------------------------------------------------------------------------------------------


class _FakeCanSocket:
    """Raw CAN socket double over a datagram socketpair, so ``poll`` waits on a real descriptor.

    It hands out the queued frames, each with its ancillary data, records options, the bind and the
    close, and has no send method, so any transmit attempt raises.
    """

    def __init__(self, frames=(), *, ancillary=(), option_error=None, bind_error=None, recv_error=None):
        self._near, self._far = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        for frame in frames:
            self._far.send(frame)
        self._ancillary = list(ancillary)
        self._option_error = option_error
        self._bind_error = bind_error
        self._recv_error = recv_error
        self.options = []
        self.bound = None
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        self._near.close()
        self._far.close()
        return False

    def fileno(self):
        return self._near.fileno()

    def setsockopt(self, level, option, value):
        self.options.append((level, option, value))
        if self._option_error is not None:
            raise self._option_error

    def bind(self, address):
        if self._bind_error is not None:
            raise self._bind_error
        self.bound = address

    def recvmsg(self, bufsize, ancbufsize):
        if self._recv_error is not None:
            raise self._recv_error
        data = self._near.recv(bufsize)
        ancillary = self._ancillary.pop(0) if self._ancillary else []
        return data, (ancillary if ancbufsize >= socket.CMSG_SPACE(4) else []), 0, None


def _raw_frame(can_id: int, data: bytes) -> bytes:
    """A struct can_frame as the kernel delivers it, byte by byte: id, length, 3 pad bytes, 8 data bytes."""
    return can_id.to_bytes(4, sys.byteorder) + bytes([len(data), 0, 0, 0]) + data.ljust(8, b"\0")


def test_listen_keeps_standard_data_frames_only_and_never_sends():
    eff, rtr, err = 0x80000000, 0x40000000, 0x20000000
    fake = _FakeCanSocket(
        [
            _raw_frame(0x2A1, b"\x01" + b"\0" * 7),
            _raw_frame(0x2A1, b"\x00" * 8),
            _raw_frame(0x2A5, b"\x01\x02"),
            _raw_frame(eff | 0x2A1, b"\xff" * 8),  # a 29-bit id whose low bits read 0x2A1
            _raw_frame(rtr | 0x2A6, b""),
            _raw_frame(err | 0x004, b"\0" * 8),
            b"\x01\x02\x03",  # not a whole frame
        ]
    )

    sample = socketcan.listen("can_left", 0.1, open_socket=lambda: fake, clock=advancing_clock(0.01))

    assert fake.bound == ("can_left",) and fake.closed
    assert sample.counts == {0x2A1: 2, 0x2A5: 1} and sample.total == 3
    assert sample.last == {0x2A1: b"\0" * 8, 0x2A5: b"\x01\x02"}
    assert sample.ored == {0x2A1: b"\x01" + b"\0" * 7, 0x2A5: b"\x01\x02" + b"\0" * 6}  # padded at the end
    assert sample.lengths == {0x2A1: frozenset({8}), 0x2A5: frozenset({2})}
    assert not hasattr(fake, "send") and not hasattr(fake, "sendmsg")


def test_listen_records_the_time_it_measured_not_the_time_it_was_asked_for():
    fake = _FakeCanSocket([_raw_frame(0x2A1, bytes(8))] * 3)

    sample = socketcan.listen("can_left", 0.05, open_socket=lambda: fake, clock=advancing_clock(0.02))

    # Clock reads: 0.02 start, 0.04 and 0.06 inside the window (one frame each), 0.08 ends it, 0.10 at the end.
    assert sample.duration_s == pytest.approx(0.08) and sample.counts == {0x2A1: 2}
    assert sample.rate_hz(0x2A1) == pytest.approx(25.0)


def test_listen_on_a_quiet_bus_returns_at_its_deadline():
    """A link that carries nothing must not hold the scan: the wait is bounded by the time left."""
    fake = _FakeCanSocket()
    done = []
    worker = threading.Thread(target=lambda: done.append(socketcan.listen("can_left", 0.05, open_socket=lambda: fake)))
    worker.daemon = True

    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "listen blocked on a quiet bus"
    assert 0.05 <= done[0].duration_s < 0.5 and done[0].total == 0


def test_listen_counts_the_frames_the_kernel_dropped(monkeypatch):
    monkeypatch.setattr(socketcan, "_SO_RXQ_OVFL", _SO_RXQ_OVFL)
    first = (socket.SOL_SOCKET, _SO_RXQ_OVFL, (2).to_bytes(4, sys.byteorder))
    last = (socket.SOL_SOCKET, _SO_RXQ_OVFL, (5).to_bytes(4, sys.byteorder))
    other = (socket.SOL_SOCKET, 29, bytes(16))  # a timestamp, say: not a drop count
    fake = _FakeCanSocket([_raw_frame(0x2A1, bytes(8))] * 3, ancillary=[[first], [last], [other]])

    sample = socketcan.listen("can_left", 0.05, open_socket=lambda: fake, clock=advancing_clock(0.01))

    assert fake.options == [(socket.SOL_SOCKET, _SO_RXQ_OVFL, 1)]
    assert sample.dropped == 5 and sample.total == 3


@pytest.mark.parametrize("supported_option", [False, True], ids=["option-unavailable", "option-rejected"])
def test_listen_receives_frames_when_the_drop_counter_cannot_be_enabled(monkeypatch, supported_option):
    option = _SO_RXQ_OVFL if supported_option else None
    monkeypatch.setattr(socketcan, "_SO_RXQ_OVFL", option)
    error = OSError(errno.EINVAL, "unsupported socket option")
    fake = _FakeCanSocket([_raw_frame(0x2A1, bytes(8))], option_error=error)

    sample = socketcan.listen("can_left", 0.05, open_socket=lambda: fake, clock=advancing_clock(0.01))

    assert fake.bound == ("can_left",) and fake.closed
    assert fake.options == ([(socket.SOL_SOCKET, option, 1)] if supported_option else [])
    assert sample.counts == {0x2A1: 1}
    assert sample.dropped is None


@pytest.mark.parametrize("duration_s", [math.nan, math.inf, -1.0])
def test_listen_refuses_a_duration_that_is_not_a_finite_non_negative_number(duration_s):
    with pytest.raises(ValueError, match="finite"):
        socketcan.listen("can_left", duration_s, open_socket=lambda: pytest.fail("must not open a socket"))


def test_listen_closes_the_socket_when_the_link_cannot_be_bound():
    fake = _FakeCanSocket(bind_error=OSError(errno.ENODEV, "No such device"))

    with pytest.raises(OSError) as raised:
        socketcan.listen("can9", 0.05, open_socket=lambda: fake)

    assert raised.value.errno == errno.ENODEV and fake.closed


def test_listen_raises_when_the_link_fails_while_listened_to():
    """A link taken down reports ENETDOWN on receive: that is an error, not a quiet bus."""
    fake = _FakeCanSocket([_raw_frame(0x2A1, bytes(8))], recv_error=OSError(errno.ENETDOWN, "Network is down"))

    with pytest.raises(OSError) as raised:
        socketcan.listen("can_left", 0.05, open_socket=lambda: fake)

    assert raised.value.errno == errno.ENETDOWN and fake.closed


def test_a_sample_without_duration_has_no_rate():
    sample = BusSample.from_frames("can_left", 0.0, [(0x2A1, bytes(8))])

    assert sample.rate_hz(0x2A1) is None and sample.dropped == 0


# --- scanning -------------------------------------------------------------------------------------------


def test_scan_listens_unless_a_link_is_known_to_be_down():
    heard = []

    def listener(name, duration_s):
        heard.append((name, duration_s))
        return BusSample(interface=name, duration_s=duration_s)

    links = [
        _link("can_up", _SERIAL_A),
        _link("can_down", _SERIAL_B, operstate="DOWN"),
        _link("can_unraised", "TESTC", operstate="DOWN", admin_up=False),
        _link("can_unknown", "TESTD", operstate="unknown"),
        _link("can_bus_off", "TESTE", operstate="DOWN", can_state="BUS-OFF", admin_up=True),
        _link("can_unread", "TESTF", operstate=None),
    ]

    rows = socketcan.scan(lambda sample: sample.total, listen_s=0.2, interfaces=links, listener=listener)

    assert heard == [("can_up", 0.2), ("can_unknown", 0.2), ("can_bus_off", 0.2), ("can_unread", 0.2)]
    errors = {row.link.name: row.listen_error for row in rows}
    assert errors["can_down"] == "link is DOWN; not listened"
    assert errors["can_unraised"] == "link is not brought up (administratively down); not listened"
    assert [row.decoded for row in rows] == [0, None, None, 0, 0, 0]


def test_scan_reports_a_link_that_fails_while_listened_to_on_its_row():
    error = OSError(errno.ENETDOWN, os.strerror(errno.ENETDOWN))
    fake = _FakeCanSocket([_raw_frame(0x2A1, bytes(8))], recv_error=error)
    listener = functools.partial(socketcan.listen, open_socket=lambda: fake)

    rows = socketcan.scan(len, listen_s=0.05, interfaces=[_link("can_left", _SERIAL_A)], listener=listener)

    assert rows[0].decoded is None and rows[0].listen_error == f"OSError: {error}"


def test_render_lists_each_link_with_its_adapter_bus_and_decoded_traffic():
    rows = [
        socketcan.ScanRow(link=_link("can_left", _SERIAL_A), decoded=7, listen_error=None),
        socketcan.ScanRow(
            link=_link("can1", None, operstate="DOWN", bitrate=None, can_state=None, port=None, usb_product=None),
            decoded=None,
            listen_error="link is DOWN; not listened",
        ),
    ]

    text = socketcan.render_scan(rows, lambda frames: f"{frames} frames")

    assert text == (
        "can_left\n"
        f"  adapter {_SERIAL_A} on USB 1-5.4 (candleLight USB to CAN adapter)\n"
        "  link UP 1000000 bit/s ERROR-ACTIVE\n"
        "  7 frames\n"
        "can1\n"
        "  adapter - on USB - (gs_usb)\n"
        "  link DOWN ? bit/s\n"
        "  link is DOWN; not listened"
    )


def test_render_escapes_device_strings_that_could_drive_the_terminal():
    link = dataclasses.replace(_link("can\udcff", "\x1b]0;owned\x07"), usb_product="\x1b[2J")

    text = socketcan.render_scan([socketcan.ScanRow(link=link, decoded=0, listen_error=None)], str)

    assert text.isascii() and "\x1b" not in text and "\x07" not in text
    assert "'can\\udcff'" in text and "'\\x1b]0;owned\\x07'" in text and "'\\x1b[2J'" in text


def test_render_without_links_says_what_to_check():
    assert "USB-CAN adapter" in socketcan.render_scan([], str)
