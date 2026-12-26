"""Run the controlled PPO comparison from the repository root."""

import json
from pathlib import Path
from shutil import copy2
from time import monotonic

from physical_ai.evaluate import checkpoint_policy, evaluate, save_result
from physical_ai.train_curriculum import dependency_order, run_recipe

TARGET = "ur5e/cup_plate"
PAIR = TARGET.split("/")
ROOT = Path("runs/experiment")


def select_expert(scores):
    winner = max(scores, key=scores.get)

    if scores[winner] < 40:
        raise RuntimeError(f"No expert reached 40/50: {scores}")

    return winner


def compare():
    recipe = Path("configs/ppo_calibrated.json")
    spec = json.loads(recipe.read_text())
    stages = dependency_order(spec, TARGET)
    final = stages[-1]

    if final["id"] != "stage_027" or final["train"]["learning_rate"] != 0.0002:
        raise ValueError("Recipe differs from the experiment plan")

    final["train"]["learning_rate"] = 0.0001

    ROOT.mkdir(parents=True, exist_ok=True)
    variant = ROOT / "ppo_variant.json"
    variant.write_text(json.dumps(spec, indent=2))

    scores = {}
    models = {}

    for name, config in [("original", recipe), ("variant", variant)]:
        out = ROOT / name

        if name == "variant":
            # The recipe runner validates the parent hashes and stage fingerprints.
            for stage in stages[:-1]:
                src = ROOT / "original" / stage["id"]
                dest = out / stage["id"]
                dest.mkdir(parents=True, exist_ok=True)

                for file in ("recipe_node.json", "last.json", "last.zip"):
                    if not (dest / file).exists():
                        copy2(src / file, dest / file)

        start = monotonic()
        checkpoint = run_recipe(config, TARGET, out)
        print(
            name, "training including reuse, seconds:", monotonic() - start, flush=True
        )

        policy, obs, meta = checkpoint_policy(checkpoint, "rl", *PAIR)
        result = evaluate(*PAIR, policy, obs, range(50000, 50050))
        result.update(
            checkpoint=str(checkpoint), checkpoint_sha256=meta["sha256"], kind="rl"
        )
        save_result(result, out / "selection.json")

        scores[name] = result["successes"]
        models[name] = dict(checkpoint=str(checkpoint), sha256=meta["sha256"])
        print(name, scores[name], "/ 50", flush=True)

    winner = select_expert(scores)
    selected = dict(winner=winner, scores=scores, **models[winner])
    (ROOT / "expert.json").write_text(json.dumps(selected, indent=2))
    return selected


if __name__ == "__main__":
    print(compare())
