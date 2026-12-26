"""Rebuild report figures from BC histories, evaluation records and videos."""

import json
from pathlib import Path

import av
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("runs/experiment")
IMAGES = Path("docs/img")
MODELS = {
    "baseline": ("RGB", "#b45020"),
    "proprio": ("RGB + состояние", "#14658a"),
    "quarter": ("25 эпизодов", "#79549e"),
    "robust": ("С аугментациями", "#127966"),
}


def read(path):
    return json.loads(path.read_text())


def training():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    for name, (label, color) in MODELS.items():
        history = read(ROOT / name / "history.json")

        for ax, key in zip(axes, ("train_mse", "val_mse")):
            values = [row[key] for row in history]
            ax.plot(range(1, len(values) + 1), values, color=color, label=label)

            if key == "val_mse":
                best = values.index(min(values))
                ax.scatter(best + 1, values[best], color=color, s=28)

    for ax, title in zip(axes, ("Обучение", "Проверка")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Эпоха")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("MSE, логарифмическая шкала")
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(IMAGES / "bc_training.png", dpi=140)
    plt.close(fig)


def robustness():
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")

    for name, shift in (("proprio", 0.18), ("robust", -0.18)):
        label, color = MODELS[name]
        folder = ROOT / "final" / name
        scenes = ["camera", "light", "table", "base"]
        counts = [read(folder / f"{scene}.json")["successes"] for scene in scenes]

        bars = ax.barh([n + shift for n in range(4)], counts, height=0.31,
                       label=label, color=color)
        ax.bar_label(bars, labels=[f"{n}/50" for n in counts], padding=5)

    ax.set_yticks(range(4), ["Камера 52°", "Освещение", "Цвет стола", "Исходная сцена"])
    ax.set_xlim(0, 56)
    ax.set_xlabel("Успешные эпизоды")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    fig.savefig(IMAGES / "bc_scenes.png", dpi=140)
    plt.close(fig)


def failures():
    fig, axes = plt.subplots(2, 6, figsize=(11, 4), layout="constrained")
    samples = [0, 14, 24, 39, 99, 999]

    for row, name in zip(axes, ("proprio", "robust")):
        video, = (ROOT / "final" / name / "camera").glob("*.mp4")
        seed = video.stem.split("_")[-1]

        with av.open(str(video)) as stream:
            for index, frame in enumerate(stream.decode(video=0)):
                if index not in samples:
                    continue

                ax = row[samples.index(index)]
                ax.imshow(frame.to_ndarray(format="rgb24"), interpolation="nearest")
                ax.set_title(f"Шаг {index + 1}", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])

        if index != 999:
            raise ValueError(f"Unexpected video length: {video}")

        row[0].set_ylabel(f"{name}\n{seed}")

    fig.savefig(IMAGES / "bc_failures.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    training()
    robustness()
    failures()
