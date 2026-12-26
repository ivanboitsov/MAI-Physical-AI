"""Collect demonstrations, train BC and evaluate the frozen experiment plan."""

import json
from pathlib import Path

import torch

from physical_ai.bc import train
from physical_ai.data import collect
from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.rl import sha256
from scripts.compare_ppo import PAIR, ROOT, TARGET, select_expert

DATA = Path("data") / TARGET


def read(path):
    return json.loads(path.read_text())


def assess(model, group, scene="base", params=None, kind="bc"):
    seed = 60000 if group == "final" else 50000
    label = "rl" if kind == "rl" else model.parent.name
    dest = ROOT / group / label / f"{scene}.json"
    seeds = range(seed, seed + 50)

    if dest.exists():
        result = read(dest)
        if (
            result["checkpoint_sha256"] != sha256(model)
            or result["parameters"] != (params or {})
            or [r["seed"] for r in result["episodes"]] != list(seeds)
        ):
            raise ValueError(f"Stale evaluation: {dest}")

        return result

    print("Evaluate", dest, flush=True)
    policy, obs, meta = checkpoint_policy(model, kind, *PAIR)
    result = evaluate(*PAIR, policy, obs, seeds, params)
    result.update(kind=kind, checkpoint=str(model), checkpoint_sha256=meta["sha256"])

    if group == "final" and kind == "bc":
        failure = next((row for row in result["episodes"] if not row["success"]), None)
        if failure:
            evaluate(
                *PAIR,
                policy,
                obs,
                [failure["seed"]],
                params,
                video_dir=dest.parent / scene,
            )

    save_result(result, dest)
    return result


def gather(expert, split, count, seed, scenes=None):
    out = DATA / split

    if not out.exists():
        print("Collect", out, flush=True)
        collect(
            *PAIR,
            expert,
            out,
            episodes=count,
            seed=seed,
            max_attempts=count * 5,
            scene_bank=scenes,
        )

    rows = [
        json.loads(s) for s in (out / "meta/provenance.jsonl").read_text().splitlines()
    ]
    digest = sha256(expert)
    bank = scenes or [{}]

    if len(rows) != count or read(out / "manifest.json")["accepted"] != count:
        raise ValueError(f"Incomplete dataset: {out}")

    for row in rows:
        index = row["seed"] - seed
        if (
            not 0 <= index < count * 5
            or not row["success"]
            or row["expert_sha256"] != digest
            or row["parameters"] != bank[index % len(bank)]
        ):
            raise ValueError(f"Unexpected episode in {out}")

    return out


def fit(name, training, validation, count=None):
    out = ROOT / name

    if not (out / "history.json").exists():
        print("Train", name, flush=True)
        train(
            training,
            validation,
            out,
            use_proprio=name != "baseline",
            epochs=30,
            seed=0,
            train_episodes=count,
        )

    if len(read(out / "history.json")) != 30:
        raise ValueError(f"Incomplete training: {out}")

    return out / "best.ts"


def run():
    torch.set_num_threads(2)

    choice = read(ROOT / "expert.json")
    expert = Path(choice["checkpoint"])

    if expert.is_absolute():
        expert = expert.relative_to(Path.cwd(), walk_up=True)

    if (
        choice["winner"] != select_expert(choice["scores"])
        or sha256(expert) != choice["sha256"]
    ):
        raise ValueError("Invalid selected expert")

    evidence = read(ROOT / choice["winner"] / "selection.json")
    if (
        evidence["checkpoint_sha256"] != choice["sha256"]
        or evidence["n"] != 50
        or evidence["successes"] < 40
    ):
        raise ValueError("Expert has not passed evaluation")

    training = gather(expert, "train", 100, 1000)
    validation = gather(expert, "val", 20, 10000)

    models = {}
    for name in ("baseline", "proprio", "quarter"):
        models[name] = fit(
            name, training, validation, 25 if name == "quarter" else None
        )
        assess(models[name], "selection")

    scenes = read(Path("configs/ur5e_cup_plate.json"))

    for name, params in scenes["validation"].items():
        assess(models["proprio"], "selection", name, params)

    for group in ("train", "validation"):
        for name, params in scenes[group].items():
            result = assess(expert, "gate_" + group, name, params, "rl")
            if result["successes"] < 40:
                raise RuntimeError(f"Expert below threshold: {group}/{name}")

    augmented = gather(
        expert, "augmented_train", 100, 20000, list(scenes["train"].values())
    )
    val = gather(
        expert, "augmented_val", 20, 30000, list(scenes["validation"].values())
    )

    models["robust"] = fit("robust", augmented, val)
    assess(models["robust"], "selection")

    for name, params in scenes["validation"].items():
        assess(models["robust"], "selection", name, params)

    assess(expert, "final", kind="rl")

    for name, model in models.items():
        assess(model, "final")

        if name in ("proprio", "robust"):
            for scene, params in scenes["held_out"].items():
                assess(model, "final", scene, params)

    submission = read(Path("submission.example.json"))
    submission["models"][0].update(
        robot=PAIR[0],
        task=PAIR[1],
        rl=str(expert),
        **{"bc_" + key: str(models[key]) for key in ("baseline", "proprio", "robust")},
    )

    with Path("submission.json").open("x") as file:
        json.dump(submission, file, indent=2)


if __name__ == "__main__":
    run()
