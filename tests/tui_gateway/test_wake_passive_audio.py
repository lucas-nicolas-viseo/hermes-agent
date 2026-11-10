"""Passive desktop wake RPCs must not initialize the host audio backend."""

import importlib
import threading
import types
from unittest.mock import Mock

import pytest

import pm
from tools import wake_word
from tui_gateway import server


@pytest.fixture
def wake_rpc(monkeypatch):
    config = {"enabled": False, "surface": "auto", "capture": "auto",
              "provider": "openwakeword", "input_device": " Desk mic "}
    audio = Mock()
    audio.query_devices.return_value = {"name": "Desk mic", "max_input_channels": 1}
    imported = Mock(return_value=(audio, object()))
    monkeypatch.setattr(wake_word, "_import_audio", imported)
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: dict(config))
    monkeypatch.setattr(pm, "available", lambda _: True)
    monkeypatch.setattr(importlib.import_module("pm.install"), "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(wake_word, "_stt_ready", lambda: True)
    monkeypatch.setattr(wake_word, "_tts_ready", lambda: True)
    monkeypatch.setattr(wake_word, "_detector", None)
    monkeypatch.setattr(wake_word, "_detector_owner", None)
    monkeypatch.setattr(server, "_wake_owner_transport", None)
    monkeypatch.setattr(server, "_wake_owner_surface", "")
    listener = Mock()
    monkeypatch.setattr(wake_word, "start_listening", listener)
    persisted = Mock(return_value=True)
    monkeypatch.setattr(server, "_persist_wake_enabled", persisted)

    def call(method, **params):
        replies = []
        done = threading.Event()

        def write(reply):
            replies.append(reply)
            done.set()
            return True

        transport = types.SimpleNamespace(write=write, _closed=False)
        reply = server.dispatch({"jsonrpc": "2.0", "id": method, "method": method,
                                 "params": {"surface": "gui", "client_capture": True, **params}},
                                transport=transport)
        if reply is None:
            assert done.wait(10), f"No reply to {method}"
            reply = replies[-1]
        assert "error" not in reply, reply
        return reply["result"]

    return types.SimpleNamespace(call=call, config=config, imported=imported, audio=audio,
                                 listener=listener, persisted=persisted)


@pytest.mark.parametrize("capture", ["auto", "local", "client"])
@pytest.mark.parametrize("enabled,surface", [(False, "auto"), (True, "tui")])
def test_ineligible_desktop_startup_never_probes_audio(wake_rpc, capture, enabled, surface):
    wake_rpc.config.update(capture=capture, enabled=enabled, surface=surface)
    status = wake_rpc.call("wake.status")
    started = wake_rpc.call("wake.start")

    wake_rpc.imported.assert_not_called()
    wake_rpc.audio.query_devices.assert_not_called()
    wake_rpc.listener.assert_not_called()
    wake_rpc.persisted.assert_not_called()
    assert status["enabled"] is enabled
    assert status["available"] is True  # Keep the ear toggle available for deliberate enable.
    assert status["listening"] is False
    assert status["input_device"] == {"selector": "Desk mic"}
    assert started == {"started": False,
                       "reason": "disabled_for_surface" if enabled else "disabled"}


@pytest.mark.parametrize("persist", [False, True])
def test_eligible_start_still_probes_and_arms(wake_rpc, persist):
    wake_rpc.config["enabled"] = not persist
    status = wake_rpc.call("wake.status")
    if not persist:
        assert status["available"] is True
        assert wake_rpc.imported.called
    wake_rpc.imported.reset_mock()
    started = wake_rpc.call("wake.start", persist=persist)

    assert started["started"] is True
    assert started["capture"] == "local"  # auto still prefers a working backend microphone.
    assert started["enabled_persisted"] is persist
    assert wake_rpc.imported.called
    wake_rpc.audio.query_devices.assert_called()
    wake_rpc.listener.assert_called_once()
    assert wake_rpc.listener.call_args.kwargs["config"]["enabled"] is True
    assert wake_rpc.listener.call_args.kwargs["external_audio"] is False
    if persist:
        wake_rpc.persisted.assert_called_once_with(True)
    else:
        wake_rpc.persisted.assert_not_called()


@pytest.mark.parametrize("capture", ["local", "client"])
def test_explicit_capture_precedence_is_preserved(wake_rpc, capture):
    wake_rpc.config.update(enabled=True, capture=capture)
    started = wake_rpc.call("wake.start")
    assert started["capture"] == capture
    assert wake_rpc.listener.call_args.kwargs["external_audio"] is (capture == "client")


def test_unavailable_explicit_enable_does_not_persist(wake_rpc, monkeypatch):
    monkeypatch.setattr(wake_word, "_stt_ready", lambda: False)
    started = wake_rpc.call("wake.start", persist=True)
    assert started["started"] is False
    assert started["reason"] == "unavailable"
    assert wake_rpc.imported.called
    wake_rpc.persisted.assert_not_called()
    wake_rpc.listener.assert_not_called()


def test_explicit_enable_cannot_override_surface_exclusion(wake_rpc):
    wake_rpc.config["surface"] = "tui"
    started = wake_rpc.call("wake.start", persist=True)
    assert started == {"started": False, "reason": "disabled_for_surface"}
    wake_rpc.imported.assert_not_called()
    wake_rpc.persisted.assert_not_called()
    wake_rpc.listener.assert_not_called()


def test_disabled_status_retains_active_detector_diagnostics(wake_rpc, monkeypatch):
    details = {"selector": 3, "name": "Active microphone", "max_input_channels": 1}
    detector = types.SimpleNamespace(input_device_details=details)
    monkeypatch.setattr(wake_word, "_detector", detector)
    monkeypatch.setattr(wake_word, "detector_frame_info", lambda: {
        "sample_rate": 16000, "frame_length": 1280, "external_audio": True})
    monkeypatch.setattr(wake_word, "owns_listener", lambda _: True)
    monkeypatch.setattr(wake_word, "is_listening", lambda: True)
    monkeypatch.setattr(wake_word, "audio_is_silent", lambda: True)
    status = wake_rpc.call("wake.status")
    assert status["enabled"] is False
    assert status["listening"] is True
    assert status["audio_silent"] is True
    assert status["input_device"] == details
    assert status["capture"] == "client"
    assert status["hint"]
    wake_rpc.imported.assert_not_called()
