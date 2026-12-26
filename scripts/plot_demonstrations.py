"""Inspect RGB observations for the first three recorded train episodes."""

import json
from pathlib import Path

import av
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DATA = Path("data/ur5e/cup_plate/train")


def main():
    provenance = DATA / "meta/provenance.jsonl"
    episodes = [json.loads(line) for line in provenance.read_text().splitlines()[:3]]

    if len(episodes) != 3:
        raise ValueError("Expected three recorded episodes")

    video = DATA / "videos/observation.images.front/chunk-000/file-000.mp4"
    fig, axes = plt.subplots(3, 5, figsize=(10, 6), layout="constrained")

    with av.open(str(video)) as stream:
        frames = stream.decode(video=0)

        for row, episode in zip(axes, episodes):
            count = episode["length"]
            samples = [round(i * (count - 1) / 4) for i in range(5)]

            for index in range(count):
                frame = next(frames)

                if index in samples:
                    ax = row[samples.index(index)]
                    ax.imshow(frame.to_ndarray(format="rgb24"), interpolation="nearest")
                    ax.set_title(f"Шаг {index + 1}", fontsize=10)
                    ax.set_xticks([])
                    ax.set_yticks([])

            row[0].set_ylabel(f"Seed {episode['seed']}")

    fig.savefig("docs/img/demonstrations.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
