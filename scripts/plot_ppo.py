"""Plot the training measurements from the controlled PPO comparison."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path("runs/experiment")


def curve(folder, stage):
    path = ROOT / folder / f"stage_{stage:03d}" / "progress.csv"

    with path.open() as file:
        rows = list(csv.DictReader(file))

    start = int(rows[0]["time/total_timesteps"]) - 3072
    steps = [(int(row["time/total_timesteps"]) - start) / 1000 for row in rows]
    rates = [float(row["rollout/success_rate"]) for row in rows]

    return steps, rates


def plot():
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")

    for name, rate, color in [
        ("original", "0,0002", "#a64a1e"),
        ("variant", "0,0001", "#17668a"),
    ]:
        steps, rates = curve(name, 27)
        axes[0].plot(steps, rates, label=f"Шаг обучения {rate}", color=color)

    axes[0].legend(loc="lower right", frameon=False)
    axes[0].set_title("Стадия 027. Сравнение двух шагов обучения", loc="left")

    offset = 0
    for stage, phase in enumerate([25, 20, 15, 10, 5, 0], start=28):
        steps, rates = curve("extended", stage)
        ax = axes[1]

        if offset:
            ax.axvline(offset, color="#abb5bc", linewidth=0.8, linestyle="--")

        ax.plot([offset + x for x in steps], rates, color="#17668a")
        ax.text(offset + steps[-1] / 2, 0.08, f"Фаза {phase}", ha="center")
        offset += steps[-1]

    axes[1].set_title("Стадии 028–033. Переход к обычному старту", loc="left")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(left=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel("Успехи при обучении")
        ax.set_xlabel("Выполнено шагов, тыс.")

    fig.savefig("docs/img/ppo_training.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
