"""Validate the local submission and its recorded evidence on CPU."""

import csv
import hashlib
import json
from pathlib import Path

from physical_ai.data import EpisodeDataset
from physical_ai.env import ManipulationEnv
from physical_ai.evaluate import checkpoint_policy

ROOT = Path("runs/experiment")
DATA = Path("data/ur5e/cup_plate")
PAIR = ("ur5e", "cup_plate")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(f"Check failed: {label}")


def check_files():
    manifest = Path("SHA256SUMS")
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            require(digest(Path(name)) == expected, name)


def check_data(expert_hash, scenes):
    used = set()
    splits = {}

    for split, count, seed, group in [
        ("train", 100, 1000, None),
        ("val", 20, 10000, None),
        ("augmented_train", 100, 20000, "train"),
        ("augmented_val", 20, 30000, "validation"),
    ]:
        path = DATA / split
        manifest = read(path / "manifest.json")
        dataset = EpisodeDataset(path)
        bank = list(scenes[group].values()) if group else [{}]

        require(manifest["accepted"] == len(dataset.metadata) == count, split)
        seeds = [r["seed"] for r in manifest["attempts"] if r["success"]]
        require(seeds == [r["seed"] for r in dataset.metadata], split)

        for row, start in zip(dataset.metadata, dataset.offsets):
            index = row["seed"] - seed
            require(0 <= index < count * 5 and row["seed"] not in used, split)
            require(row["parameters"] == bank[index % len(bank)], split)
            require(row["expert_sha256"] == expert_hash and row["success"], split)
            require(row["source"] == "ppo" and (row["robot"], row["task"]) == PAIR, split)
            require(tuple(dataset[start][0].shape) == (3, 84, 84), split)
            used.add(row["seed"])

        splits[split] = {r["seed"]: r["parameters"] for r in dataset.metadata}
        print(split, count, "episodes,", len(dataset), "frames", flush=True)

    return splits


def check_scores(name, model, scenes):
    cases = {"base": {}}

    if name in ("proprio", "robust"):
        cases.update(scenes["held_out"])

    for scene, params in cases.items():
        path = ROOT / "final" / name / scene
        result = read(path.with_suffix(".json"))
        require(result["parameters"] == params, path)
        require(result["checkpoint_sha256"] == digest(model), path)
        require(result["n"] == len(result["episodes"]) == 50, path)
        require([r["seed"] for r in result["episodes"]] == list(range(60000, 60050)), path)

        with path.with_suffix(".csv").open() as file:
            rows = list(csv.DictReader(file))

        for row, recorded in zip(rows, result["episodes"], strict=True):
            require(all(str(recorded[k]) == v for k, v in row.items()), path)

        successes = sum(r["success"] for r in result["episodes"])
        require(successes == result["successes"] and successes / 50 == result["success_rate"], path)
        print(name, scene, successes, "/ 50", flush=True)


def main():
    check_files()
    submission = read(Path("submission.json"))
    entry, = submission["models"]
    require((entry["robot"], entry["task"]) == PAIR, "pair")
    require(Path(submission["report"]).is_file(), "report")

    scenes = read(Path("configs/ur5e_cup_plate.json"))
    splits = check_data(digest(Path(entry["rl"])), scenes)
    paths = {k: Path(entry[k]) for k in ("rl", "bc_baseline", "bc_proprio", "bc_robust")}
    paths["bc_quarter"] = ROOT / "quarter/best.ts"

    with ManipulationEnv(*PAIR) as env:
        for key, model in paths.items():
            name = key.removeprefix("bc_")
            kind = "rl" if key == "rl" else "bc"
            require(not model.is_absolute() and ".." not in model.parts, model)
            policy, _, meta = checkpoint_policy(model, kind, *PAIR)

            if kind == "bc":
                history = read(model.parent / "history.json")
                require(len(history) == 30, name)
                require(min(history, key=lambda r: r["val_mse"])["epoch"] == meta["epoch"], name)

                for split in ("train", "val"):
                    dataset = splits[("augmented_" if name == "robust" else "") + split]
                    keys = meta[f"{split}_episode_keys"]
                    size = 25 if name == "quarter" and split == "train" else len(dataset)
                    require(len(keys) == len({r["seed"] for r in keys}) == size, name)
                    require(all(dataset[r["seed"]] == r["parameters"] for r in keys), name)

            state, _ = env.reset(seed=60000)
            for _ in range(1000):
                action = policy(state if kind == "rl" else env.bc_observation())
                state, _, done, truncated, info = env.step(action)
                if done or truncated:
                    break

            require(info["is_success"], f"replay {name}, seed 60000")
            check_scores(name, model, scenes)

    print("Submission verified")


if __name__ == "__main__":
    main()
