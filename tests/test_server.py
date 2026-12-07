"""Milestone 5 backend verification: FastAPI REST endpoints and WebSocket play/inspect loop."""

from fastapi.testclient import TestClient

from server.app import app

client = TestClient(app)


def test_rest_endpoints() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_config"]["n_layers"] == 6

    r_adapters = client.get("/api/adapters")
    assert r_adapters.status_code == 200
    assert len(r_adapters.json()["adapters"]) >= 1

    r_diff = client.get("/api/model-diff/low_gravity")
    assert r_diff.status_code == 200
    diff = r_diff.json()
    assert len(diff["layers"]) == 6
    assert "patch_notes" in diff
    assert "headline" in diff["patch_notes"]

    r_probes = client.get("/api/probes")
    assert r_probes.status_code == 200
    assert len(r_probes.json()["probes"]) == 24


def test_websocket_play_alpha_and_inspect() -> None:
    with client.websocket_connect("/ws/play") as ws:
        # Initial step + inspect pair
        init_step = ws.receive_json()
        assert init_step["type"] == "step"
        assert init_step["base_frame"].startswith("data:image/png;base64,")
        assert len(init_step["residual_deltas"]) == 6

        init_inspect = ws.receive_json()
        assert init_inspect["type"] == "inspect"
        assert len(init_inspect["logit_lens_post_frames"]) == 6

        # Step with JUMP action
        ws.send_json({"type": "step", "action": 3})
        step1 = ws.receive_json()
        assert step1["type"] == "step"
        assert step1["action_name"] == "JUMP"

        # Scrub alpha to 0.0 -> zero divergence
        ws.send_json({"type": "set_alpha", "alpha": 0.0, "with_lens": False})
        step_a0 = ws.receive_json()
        assert step_a0["alpha"] == 0.0
        assert step_a0["num_changed_patches"] == 0

        # Switch to imagination mode and step
        ws.send_json({"type": "set_mode", "mode": "imagination"})
        mode_resp = ws.receive_json()
        assert mode_resp["mode"] == "imagination"

        # Patch-specific inspection
        ws.send_json({"type": "inspect", "query_patch": [5, 3]})
        insp = ws.receive_json()
        assert insp["type"] == "inspect"
        assert insp["query_patch"] == [5, 3]
        assert len(insp["patch_attn_t"]) == 6
