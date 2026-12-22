"""Small deterministic fixtures only. No network requests or model fitting."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gnn_tactics.phase_export import History, clip_indices, export, sliding_clip
from gnn_tactics.phase_models import MODELS, PhaseClassifier, graph_batch
from gnn_tactics.phase_training import load_checkpoint, metrics, target
from gnn_tactics.skillcorner import STEPS, fetch, read_match, split_matches


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("skillcorner")
    folder = root / "1886347"
    folder.mkdir()
    players = [{"id": i, "team_id": 10 if i < 11 else 11, "number": (i % 11) + 1,
                "player_role": {"acronym": ["GK", "LB", "CB", "CB", "RB", "AM", "DM", "SUB",
                                            "RW", "CF", "LW"][i % 11]}} for i in range(22)]
    meta = dict(id=1886347, players=players, pitch_length=105, pitch_width=68,
                home_team=dict(id=10, name="Home"), away_team=dict(id=11, name="Away"))
    (folder / "1886347_match.json").write_text(json.dumps(meta))
    with (folder / "1886347_phases_of_play.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("frame_start frame_end period team_in_possession_id attacking_side team_in_possession_phase_type team_possession_lead_to_shot".split())
        writer.writerows([[0, 100, 1, 10, "left_to_right", "build_up", "True"],
                          [100, 200, 2, 11, "right_to_left", "create", "False"]])
    points = np.random.default_rng(0).uniform(-25, 25, size=(22, 2))
    with (folder / "1886347_tracking_extrapolated.jsonl").open("w") as out:
        for i in range(0, 200, 2):
            track = [dict(player_id=j, x=x+i/10, y=y) for j, (x, y) in enumerate(points)]
            if i % 4:
                track.reverse()
            out.write(json.dumps(dict(frame=i, period=1 if i < 100 else 2, timestamp="00:00:02.0",
                                      player_data=track, ball_data=dict(x=0, y=-2))) + "\n")
    game = read_match(fetch(root, folder.name, offline=True))
    game["teams"] = {folder.name: ["Home", "Away"]}
    return game


def test_importer(sample):
    assert sample["frames"].shape == (8, STEPS, 23, 4)
    assert sample["frame"].tolist() == [20, 40, 60, 80, 120, 140, 160, 180]
    assert sample["roles"][0, :8].tolist() == [0, 1, 1, 1, 1, 2, 2, 6]
    assert sample["lineup"][4, 0] == 11
    assert sample["label"][4] == "create"
    assert sample["shot"].tolist() == [1]*4+[0]*4
    assert np.allclose(sample["frames"][:4, :, :22, 2], 1, atol=1e-4)
    assert np.allclose(sample["frames"][4:, :, :22, 2], -1, atol=1e-4)
    assert sample["frames"][4, -1, -1, 1] == -2


def test_match_isolation_and_metrics():
    split = split_matches([str(i) for i in range(20)])
    assert [len(ids) for ids in split.values()] == [14, 3, 3]
    assert len(set(sum(split.values(), []))) == 20
    score = metrics([0, 1, 1], [0, 0, 1], ["a", "b"])
    assert score["accuracy"] == pytest.approx(2/3)
    assert score["precision"] == score["recall"] == .75
    assert score["f1"] == pytest.approx(2/3)
    with pytest.raises(ValueError, match="absent"):
        target({"label": ["unexpected"]}, ["a", "b"])


def test_clips_and_history(sample):
    runs = list(clip_indices(sample, 2))
    assert [len(r) for r in runs] == [4, 4]
    clip = sliding_clip(sample, runs[0])
    assert len(clip["frames"]) == 31
    assert np.array_equal(clip["frames"][::STEPS], sample["frames"][:4])
    # Four repeated observations of one phase must count once.
    assert not History(sample).lookup(clip["frames"])
    train = {**sample, "phase": np.arange(8)}
    recommendations = History(train).lookup(clip["frames"])
    assert recommendations[0] == dict(phase="build_up", shots=4, count=4)


def test_export_contract_and_checkpoint_guard(tmp_path, sample, monkeypatch):
    labels = ["build_up", "create"]
    args = SimpleNamespace(work=tmp_path, clips=2, models=["gatv2", "role"], batch=4, device="cpu")
    # Only test serialization. Never compute real results or write to public/.
    for name in args.models:
        weights = PhaseClassifier(name, 2, hidden=8).state_dict()
        torch.save(dict(name=name, hidden=8, weights=weights, epoch=0, dataset="fixture",
                        labels=labels), tmp_path / f"{name}.pt")
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(tmp_path / "role.pt", "different-split", labels, "cpu")

    def fake_scores(model, data, batch, device):
        return np.full((len(data["frames"]), 2), .5)

    monkeypatch.setattr("gnn_tactics.phase_export.predict", fake_scores)
    output = tmp_path / "ui.json"
    train = {**sample, "match": np.full(8, "1874553")}
    export(args, train, sample, labels, {"train": ["1874553"], "test": ["1886347"]},
           "fixture", tmp_path, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert list(report["models"]) == args.models
    assert len(report["clips"]) == 2
    for clip in report["clips"]:
        assert all(len(scores) == len(clip["frames"]) for scores in clip["predictions"].values())


def test_offline_rejects_lfs_pointers(tmp_path):
    folder = tmp_path / "1886347"
    folder.mkdir()
    (folder / "1886347_match.json").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="Git LFS pointer"):
        fetch(tmp_path, folder.name, offline=True)


@pytest.mark.parametrize("name", MODELS)
def test_inference_contract(sample, name):
    torch.set_num_threads(1)
    data = [torch.from_numpy(sample[key][:2]) for key in ("frames", "roles", "edges")]
    b = graph_batch(*data)
    src, dst = b.edge_index
    assert (b.batch[src] == b.batch[dst]).all()
    assert b.h.shape == (2 * STEPS * 25, 9)
    model = PhaseClassifier(name, 3, hidden=8).eval()
    with torch.no_grad():
        output = model(*data)
        assert output.shape == (2, 3) and torch.isfinite(output).all()
        if name == "d2":
            mirrored = data[0] * torch.tensor([1., -1., 1., -1.])
            assert torch.allclose(output, model(mirrored, *data[1:]), atol=1e-5)
