"""Extend the second PPO candidate to ordinary resets and check admission."""

import json
from copy import deepcopy
from shutil import copy2

from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.train_curriculum import dependency_order, run_recipe
from scripts.compare_ppo import PAIR, ROOT, TARGET


# Phase, probability of a normal reset, requested transitions.
SCHEDULE = [
    (25, 0.05, 60_000),
    (20, 0.10, 60_000),
    (15, 0.15, 60_000),
    (10, 0.25, 60_000),
    (5, 0.50, 60_000),
    (0, 1.00, 100_000),
]


def extend(spec):
    stages = deepcopy(dependency_order(spec, TARGET))
    parent = stages[-1]

    if parent["id"] != "stage_027" or parent["train"]["learning_rate"] != 0.0001:
        raise ValueError("Expected the second candidate from compare_ppo")

    for number, (phase, fraction, steps) in enumerate(SCHEDULE, start=28):
        settings = dict(
            parent["train"],
            curriculum_phase=phase,
            normal_fraction=fraction,
            total_steps=steps,
        )

        parent = dict(
            id=f"stage_{number:03d}",
            robot=PAIR[0],
            task=PAIR[1],
            resume_from=parent["id"],
            train=settings,
        )
        stages.append(parent)

    return dict(schema=1, stages=stages, outputs={TARGET: parent["id"]})


def main():
    name = "extended"
    out = ROOT / name
    spec = json.loads((ROOT / "ppo_variant.json").read_text())
    recipe = extend(spec)

    # Reuse the original stage records so run_recipe can validate their hashes.
    for stage in dependency_order(spec, TARGET):
        source = ROOT / "variant" / stage["id"]
        destination = out / stage["id"]
        destination.mkdir(parents=True, exist_ok=True)

        for filename in ("recipe_node.json", "last.zip", "last.json"):
            if not (destination / filename).exists():
                copy2(source / filename, destination / filename)

    path = out / "recipe.json"
    path.write_text(json.dumps(recipe, indent=2))
    checkpoint = run_recipe(path, TARGET, out)

    policy, obs, meta = checkpoint_policy(checkpoint, "rl", *PAIR)
    result = evaluate(*PAIR, policy, obs, range(50000, 50050))
    result.update(kind="rl", checkpoint=str(checkpoint), checkpoint_sha256=meta["sha256"])
    save_result(result, out / "selection.json")

    successes = result["successes"]
    print(f"Extended PPO: {successes}/50", flush=True)

    if successes < 40:
        raise SystemExit("Expert below threshold. Collection remains blocked.")

    choice = dict(
        winner=name,
        scores={name: successes},
        checkpoint=str(checkpoint),
        sha256=meta["sha256"],
    )

    with (ROOT / "expert.json").open("x") as file:
        json.dump(choice, file, indent=2)


if __name__ == "__main__":
    main()
