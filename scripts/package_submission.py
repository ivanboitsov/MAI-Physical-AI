"""Create a portable local archive and test an extracted copy in isolation."""

import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


OUTPUT = Path("dist/UR5e-cup-plate.zip")
EXPERIMENT = Path("runs/experiment")


def files():
    for pattern in ("*.md", "requirements*.txt", ".dockerignore", ".gitattributes",
                    ".gitignore", "Dockerfile", "LICENSE", "pyproject.toml",
                    "submission*.json", "runs/diagnose.log", "runs/scene.png"):
        yield from Path(".").glob(pattern)

    for folder in ("assets", "configs", "docs", "physical_ai", "scripts", "tests",
                   "scenes", "data/ur5e/cup_plate", EXPERIMENT):
        for path in Path(folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.is_symlink():
                continue

            if path.is_relative_to(EXPERIMENT):
                if path.parent.name.startswith("stage_"):
                    if path.name not in ("progress.csv", "config.json", "recipe_node.json"):
                        continue

                if path.suffix == ".pt" or path.name == "last.ts":
                    continue

                if path.name == "last.json" and "experts" not in path.parts:
                    continue

                if path.name.startswith("events.out."):
                    continue

            yield path


def build(target):
    sums = []

    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for path in sorted(files()):
            content = path.read_bytes()
            name = path.as_posix()
            sums.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            archive.writestr(name, content)

        archive.writestr("SHA256SUMS", "".join(sums))


def main():
    OUTPUT.parent.mkdir(exist_ok=True)
    pending = OUTPUT.with_suffix(".pending.zip")
    build(pending)

    with TemporaryDirectory(prefix="physical-ai-check-") as directory:
        with ZipFile(pending) as archive:
            archive.extractall(directory)

        for args in (["scripts.verify_submission"], ["pytest", "-q"]):
            subprocess.run([sys.executable, "-m", *args], cwd=directory, check=True)

    pending.replace(OUTPUT)
    checksum = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    OUTPUT.with_suffix(".zip.sha256").write_text(f"{checksum}  {OUTPUT.name}\n")
    print(OUTPUT, checksum)


if __name__ == "__main__":
    main()
