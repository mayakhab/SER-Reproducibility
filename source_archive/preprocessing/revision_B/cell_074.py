
# ============================================================
# R2-3 — MELD EXTERNAL EVALUATION
# STEP 3: EXTRACT TEST AUDIO ONLY
# ============================================================

import os
import tarfile
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
# Historical Colab import omitted.

MOUNT = "./workspace"

if not os.path.ismount(MOUNT):
    pass  # Historical Drive mount omitted.

BASE = Path("./workspace/revision")
ROOT = BASE / "third_dataset_MELD"

ARCHIVE = ROOT / "MELD.Raw.tar.gz"
MANIFEST = ROOT / "meld_six_emotions_manifest.csv"

AUDIO_DIR = ROOT / "audio_16k_4sec" / "test"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

assert ARCHIVE.is_file()
assert MANIFEST.is_file()
assert shutil.which("ffmpeg"), "FFmpeg not found."

df = pd.read_csv(MANIFEST)
test = df[df["split"] == "test"].copy()

assert len(test) == 2329
assert test["clip_name"].is_unique

wanted = set(test["clip_name"])

print("Eligible test clips:", len(wanted))
print("Output folder:", AUDIO_DIR)

# ------------------------------------------------------------
# 1. Extract compressed TEST subarchive to local Colab disk.
#    It is temporary and will be deleted after conversion.
# ------------------------------------------------------------

LOCAL_ARCHIVE = Path("./workspace/meld_test_inner.tar.gz")

if not LOCAL_ARCHIVE.is_file():
    print("\nExtracting TEST subarchive...")

    found = False

    with tarfile.open(ARCHIVE, "r|gz") as outer:
        for member in outer:
            if Path(member.name).name == "test.tar.gz":
                source = outer.extractfile(member)
                assert source is not None

                with open(LOCAL_ARCHIVE, "wb") as out:
                    shutil.copyfileobj(
                        source, out,
                        length=1024 * 1024
                    )

                found = True
                break

    assert found, "test.tar.gz not found."

print(
    "Test subarchive size (GB):",
    round(LOCAL_ARCHIVE.stat().st_size / 1024**3, 2)
)

# ------------------------------------------------------------
# 2. Convert eligible MP4 clips to mono 16kHz WAV.
#    Keep up to 4s; shorter clips remain shorter.
#    Padding will be applied during SER preprocessing.
# ------------------------------------------------------------

converted = 0
skipped = 0
errors = []
seen = set()

with tarfile.open(LOCAL_ARCHIVE, "r|gz") as inner:

    for member in inner:
        if not member.isfile():
            continue

        filename = Path(member.name).name

        if filename not in wanted:
            continue

        seen.add(filename)
        output = AUDIO_DIR / (Path(filename).stem + ".wav")

        if output.is_file() and output.stat().st_size > 44:
            skipped += 1
            continue

        source = inner.extractfile(member)

        if source is None:
            errors.append((filename, "Unreadable archive member"))
            continue

        # FFmpeg works reliably with a seekable temporary MP4.
        tmp_path = None
        part_path = output.with_suffix(".wav.part")

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".mp4",
                dir="./workspace",
                delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                shutil.copyfileobj(source, tmp)

            result = subprocess.run(
                [
                    "ffmpeg", "-nostdin",
                    "-hide_banner", "-loglevel", "error",
                    "-y",
                    "-i", str(tmp_path),
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    "-t", "4",
                    "-c:a", "pcm_s16le",
                    "-f", "wav",
                    str(part_path)
                ],
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                raise RuntimeError(result.stderr[-500:])

            audio, sr = sf.read(part_path)

            if sr != 16000 or len(audio) == 0:
                raise ValueError("Invalid converted audio")

            part_path.replace(output)
            converted += 1

        except Exception as exc:
            errors.append((filename, str(exc)[:250]))

            if part_path.exists():
                part_path.unlink()

        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink()

        processed = converted + skipped + len(errors)

        if processed % 200 == 0:
            print(
                f"Processed {processed}/{len(wanted)} | "
                f"Converted {converted} | "
                f"Existing {skipped} | "
                f"Errors {len(errors)}",
                flush=True
            )

# ------------------------------------------------------------
# 3. Save complete status manifest.
# ------------------------------------------------------------

test["wav_path"] = test["clip_name"].map(
    lambda name: str(
        AUDIO_DIR / (Path(name).stem + ".wav")
    )
)

test["audio_exists"] = test["wav_path"].map(
    lambda p: Path(p).is_file()
)

test["extraction_status"] = np.where(
    test["audio_exists"], "OK", "MISSING"
)

status_path = ROOT / "meld_test_audio_status.csv"
test.to_csv(status_path, index=False)

errors_path = ROOT / "meld_test_audio_errors.csv"
pd.DataFrame(
    errors,
    columns=["clip_name", "error"]
).to_csv(errors_path, index=False)

# Remove only the temporary local archive.
if LOCAL_ARCHIVE.exists():
    LOCAL_ARCHIVE.unlink()

print("\n" + "=" * 60)
print("MELD TEST AUDIO EXTRACTION SUMMARY")
print("=" * 60)

print("Eligible clips:", len(test))
print("Accessible WAV files:", int(test["audio_exists"].sum()))
print("Missing WAV files:", int((~test["audio_exists"]).sum()))
print("Conversion errors:", len(errors))
print("Status saved:", status_path)
print("Errors saved:", errors_path)

print("\nMELD TEST AUDIO EXTRACTION COMPLETED")
