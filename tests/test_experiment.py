import json
from pathlib import Path

import pytest

from physical_ai.bc import EpisodeSubset
from physical_ai.scenes import build_scene
from scripts.compare_ppo import select_expert


def test_selection():
    assert select_expert({"original": 40, "variant": 40}) == "original"
    assert select_expert({"original": 41, "variant": 42}) == "variant"

    with pytest.raises(RuntimeError):
        select_expert({"original": 39, "variant": 37})


def test_episode_subset():
    class Source:
        metadata = list(range(8))
        proprio_dim = 16
        offsets = [0, 1, 3, 6, 10, 15, 21, 28, 36]

        def __getitem__(self, index):
            return index

        def iter_proprio(self):
            return iter(self.metadata)

    source = Source()
    subset = EpisodeSubset(source, 2, 0)

    assert subset.metadata == EpisodeSubset(source, 2, 0).metadata
    assert len(set(subset.metadata)) == 2
    assert list(subset.iter_proprio()) == subset.metadata
    assert list(subset) == [
        frame
        for i in subset.metadata
        for frame in range(source.offsets[i], source.offsets[i + 1])
    ]

    with pytest.raises(ValueError):
        EpisodeSubset(source, 9, 0)


def test_scene_groups():
    groups = json.loads(Path("configs/ur5e_cup_plate.json").read_text())
    assert set(groups) == {"train", "validation", "held_out"}

    seen = set()
    for group in groups.values():
        assert set(group) == {"table", "camera", "light"}
        for params in group.values():
            assert len(params) == 1
            xml = build_scene("ur5e", "cup_plate", params)
            assert xml not in seen
            seen.add(xml)


def test_pipeline_order_and_submission(tmp_path, monkeypatch):
    from scripts import experiment as exp

    root = tmp_path / "runs"
    monkeypatch.setattr(exp, "ROOT", root)
    monkeypatch.setattr(exp, "DATA", tmp_path / "data")

    for name in ("submission.example.json", "configs/ur5e_cup_plate.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(Path(name).read_bytes())
    monkeypatch.chdir(tmp_path)

    (root / "original").mkdir(parents=True)
    expert = root / "original/last.zip"
    expert.write_bytes(b"fixture")
    digest = exp.sha256(expert)

    (root / "expert.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(expert),
                sha256=digest,
                winner="original",
                scores={"original": 40, "variant": 39},
            )
        )
    )
    (root / "original/selection.json").write_text(
        json.dumps(dict(checkpoint_sha256=digest, n=50, successes=40))
    )

    calls = []

    def assess(model, group, scene="base", params=None, kind="bc"):
        calls.append((group, scene))
        return {"successes": 40}

    def fit(name, training, validation, count=None):
        assert ("final", "base") not in calls
        assert count == (25 if name == "quarter" else None)
        return root / name / "best.ts"

    monkeypatch.setattr(exp, "assess", assess)
    monkeypatch.setattr(exp, "fit", fit)
    monkeypatch.setattr(exp, "gather", lambda expert, split, *args: split)

    exp.run()

    assert calls.count(("final", "base")) == 5
    assert calls.count(("final", "camera")) == 2

    (model,) = exp.read(Path("submission.json"))["models"]
    assert "quarter" not in str(model)
    assert model["bc_robust"] == str(root / "robust/best.ts")
