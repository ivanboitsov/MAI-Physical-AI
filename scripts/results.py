"""Summarise actual measurements only, including partial runs."""

import csv
import json
from pathlib import Path

ROOT = Path("runs/experiment")


def read(path):
    return json.loads(path.read_text())


def summary(root=ROOT, data=Path("data/ur5e/cup_plate")):
    lines = [
        "# UR5e / cup_plate",
        "",
        "## Оценка в симуляторе",
        "",
        "| Прогон | Первый seed | Успехи | Доля | 95% интервал Уилсона |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    paths = [*root.glob("*/selection.json"), *root.glob("*/*/*.json")]

    for path in sorted(paths):
        if path.parent.name.startswith("stage_"):
            continue

        record = read(path)
        if "success_rate" not in record:
            continue

        low, high = record["wilson_95"]
        lines.append(
            f"| {path.relative_to(root).with_suffix('')} | "
            f"{record['episodes'][0]['seed']} | {record['successes']}/{record['n']} | "
            f"{record['success_rate']:.0%} | {low:.1%} – {high:.1%} |"
        )

    lines += [
        "",
        "## Демонстрации",
        "",
        "| Выборка | Собрано / план | Попытки | Кадры | SHA-256 эксперта |",
        "| --- | ---: | ---: | ---: | --- |",
    ]

    for path in sorted(data.glob("*/manifest.json")):
        manifest = read(path)
        accepted = manifest["accepted"]
        rows = []

        if accepted:
            provenance = path.parent / "meta/provenance.jsonl"
            rows = [
                json.loads(line)
                for line in provenance.read_text().splitlines()[:accepted]
            ]

        digest = rows[0]["expert_sha256"] if rows else "-"

        lines.append(
            f"| {path.parent.name} | {len(rows)}/{manifest['requested']} | "
            f"{len(manifest['attempts'])} | {sum(r['length'] for r in rows)} | {digest} |"
        )

    lines += [
        "",
        "## BC",
        "",
        "| Модель | Пройдено эпох | Лучшая эпоха | MSE train | MSE val |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for path in sorted(root.glob("*/history.json")):
        history = read(path)
        row = min(history, key=lambda item: item["val_mse"])
        lines.append(
            f"| {path.parent.name} | {len(history)} | {row['epoch']} | "
            f"{row['train_mse']:.6f} | {row['val_mse']:.6f} |"
        )

    lines += [
        "",
        "## Ход обучения PPO",
        "",
        "| Стадия | Шаги в логе | Шагов/с | Секунды |",
        "| --- | ---: | ---: | ---: |",
    ]

    for path in sorted(root.glob("*/stage_*/progress.csv")):
        with path.open() as file:
            rows = list(csv.DictReader(file))

        if rows:
            row = rows[-1]
            lines.append(
                f"| {path.parent.relative_to(root)} | {row['time/total_timesteps']} | "
                f"{row['time/fps']} | {row['time/time_elapsed']} |"
            )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    output = ROOT / "results.md"
    output.write_text(summary())
    print(output)
