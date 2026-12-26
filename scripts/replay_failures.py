"""Inspect failed camera trials without changing policy inputs or model selection."""

import csv
import json
from pathlib import Path

from physical_ai.env import ManipulationEnv
from physical_ai.evaluate import checkpoint_policy

ROOT = Path("runs/experiment")


def replay(name, seed):
    folder = ROOT / "final" / name
    params = json.loads((folder / "camera.json").read_text())["parameters"]
    model = ROOT / name / "best.ts"
    policy, _, _ = checkpoint_policy(model, "bc", "ur5e", "cup_plate")

    with ManipulationEnv("ur5e", "cup_plate", parameters=params) as env:
        env.reset(seed=seed)

        with (folder / f"trace_{seed}.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "cup_x", "cup_y", "cup_z", "grasp_x", "grasp_y",
                             "grasp_z", "jaw_l", "jaw_r", "goal_x", "goal_y", "goal_z"])

            for step in range(101):
                writer.writerow([step, *env.data.body("cup0").xpos, *env.data.site("grasp").xpos,
                                 *env.data.qpos[env.jaw_q], *env.goals[0]])

                if step == 100:
                    break

                action = policy(env.bc_observation())
                _, _, done, truncated, _ = env.step(action)

                if done or truncated:
                    break


if __name__ == "__main__":
    replay("proprio", 60000)
    replay("robust", 60002)
