"""Replay before and after report: a missing manifest is not a failure, and replay output never invalidates the manifest."""
import e2e_helpers as H


def test_replay_report_replay_keeps_manifest_valid(rid):
    run = H.run_path(rid)
    code, _ = H.rek("dev", "--case", "rms", "--device", "cpu", "--seed", "81", "--run", f"runs/{rid}")
    assert code == 0
    for _ in range(3):
        code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
        assert code == 0, out
        code, _ = H.rek("report", "--run", f"runs/{rid}")
        assert code == 0
    code, out = H.rek("replay", "--run", f"runs/{rid}", "--verify")
    assert code == 0, out
    out = H.read(sorted((run / "replay").glob("verify-*.json"))[-1])
    assert out["manifest"]["ok"] is True and out["chain"]["ok"] and out["seal"]["ok"]
    summary = H.read(run / "summary.json")
    assert summary["replay"]["ok"] is True
