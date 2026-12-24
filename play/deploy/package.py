"""Build a private Linux source + model archive locally, without uploading it."""
import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import tarfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lemma", type=Path, required=True)
    parser.add_argument("--theorem", type=Path, required=True)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "cpp", "python", "train", "eval", "infra"], cwd=root
    ).decode().split("\0")
    names = {name for name in files if name.endswith((".cpp", ".h", ".py", "CMakeLists.txt"))}
    names.update(("CMakeLists.txt", "LICENSE", "play/public.py", "play/inference.py", "play/server.py", "play/trial.py",
                  "play/ttigd_predictions.py", "play/ttigd_win_calibration.json",
                  "play/calibration/u36000.json", "play/web/index.html", "play/web/app.js",
                  "play/web/borel.svg", "play/web/style.css", "play/deploy/Caddyfile",
                  "play/deploy/capacity.py", "play/deploy/borel.service", "play/deploy/build.sh", "play/deploy/README.md"))
    paths = {name: root / name for name in sorted(names)}
    if any(p.is_symlink() or not p.is_file() for p in paths.values()):
        raise ValueError("Expected regular source files")
    paths.update({"models/lemma.pt": args.lemma.resolve(), "models/theorem.pt": args.theorem.resolve()})
    with args.archive.open("xb") as stream:
        args.archive.chmod(0o600)
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, path in paths.items():
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                info.mode = 0o640 if name.startswith("models/") else 0o644
                with path.open("rb") as source:
                    archive.addfile(info, source)
    with args.archive.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.archive.name, sep="  ")


if __name__ == "__main__":
    main()
