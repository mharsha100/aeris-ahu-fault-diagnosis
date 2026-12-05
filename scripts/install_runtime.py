"""Install the trusted release payload without overwriting a user's training data."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def install():
    archive = ROOT / "artifacts/runtime.zip"
    expected = archive.with_suffix(".sha256").read_text().split()[0]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit("Runtime checksum mismatch. Restore artifacts/ from the trusted release.")
    target = ROOT / "data"
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch, zipfile.ZipFile(archive) as z:
        stage = Path(scratch)
        for item in z.infolist():
            if not (stage / item.filename).resolve().is_relative_to(stage):
                raise SystemExit("Unsafe archive path")
        z.extractall(stage)
        if target.exists():
            for source in stage.rglob("*"):
                if source.is_file():
                    dst = target / source.relative_to(stage)
                    if not dst.is_file() or dst.read_bytes() != source.read_bytes():
                        raise SystemExit("Existing data differs. Use a fresh checkout to preserve your files.")
        else:
            shutil.move(str(stage), str(target))
    print("Verified the runtime archive and installed files in data/.")


if __name__ == "__main__":
    install()
