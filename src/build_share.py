"""Package a finished Qwen2.5-3B export for Windows and Linux under build/<run>."""
import argparse
import shlex
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import config
from dataset_artifacts import artifact_lock
from run_artifacts import EXPORT_VERSION, read_json

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LICENSE_URL = (
    f"https://huggingface.co/{BASE_MODEL}/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE"
)
NOTICE = """Built with Qwen
Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

The merged.gguf file was changed from the original Qwen2.5-3B-Instruct weights by
fine-tuning and quantizing it for Ollama. See LICENSE.txt for the license terms.

Install and start Ollama. On Windows, double-click run-chat.bat. On Linux, run
sh run-chat.sh from the bundle folder. Keep the launcher, Modelfile, and
merged.gguf together.
"""


def linux_launcher(name: str) -> str:
    model = shlex.quote(name)
    return f"""#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")"
ollama create {model} -f Modelfile
exec ollama run {model}
"""


def build_share(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{destination} already exists. Move it before rebuilding this run.")
    if not config.EXPORT_RECEIPT.is_file():
        raise ValueError("Export the selected run to Ollama before building a share folder.")
    receipt = read_json(config.EXPORT_RECEIPT)
    if receipt.get("version") != EXPORT_VERSION or receipt.get("status") != "complete":
        raise ValueError("A completed Ollama export is required.")
    if receipt.get("base_model") != BASE_MODEL:
        raise ValueError(f"This bundle builder includes the redistribution terms for {BASE_MODEL}.")

    modelfile = config.MODELFILE.read_bytes()
    if modelfile.splitlines()[:1] != [b"FROM ./merged.gguf"]:
        raise ValueError("Expected the exported Modelfile to reference ./merged.gguf.")
    with config.GGUF_FILE.open("rb") as model:
        if model.read(4) != b"GGUF":
            raise ValueError("The exported model file is missing its GGUF header.")
    with urlopen(LICENSE_URL, timeout=30) as response:
        license_bytes = response.read()
    if not license_bytes.startswith(b"Qwen RESEARCH LICENSE AGREEMENT"):
        raise ValueError("The license download did not contain the expected Qwen license.")

    name = config.OLLAMA_FINETUNED_MODEL
    windows_launcher = f"""@echo off
setlocal
pushd "%~dp0" || exit /b 1
ollama create "{name}" -f "Modelfile"
if errorlevel 1 goto failed
ollama run "{name}"
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Make sure Ollama for Windows is installed and running.
popd
pause
exit /b 1
"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination.parent) as directory:
        stage = Path(directory) / "build"
        stage.mkdir(mode=0o700)
        print(f"Copying {config.GGUF_FILE.name} into {destination}", flush=True)
        shutil.copyfile(config.GGUF_FILE, stage / "merged.gguf")
        (stage / "Modelfile").write_bytes(modelfile)
        (stage / "run-chat.bat").write_text(windows_launcher, encoding="ascii", newline="\r\n")
        linux_script = stage / "run-chat.sh"
        linux_script.write_text(linux_launcher(name), encoding="ascii", newline="\n")
        linux_script.chmod(0o700)
        (stage / "LICENSE.txt").write_bytes(license_bytes)
        (stage / "NOTICE.txt").write_text(NOTICE, encoding="ascii", newline="\r\n")
        stage.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    destination = config.RUN_BUILD_DIR
    try:
        with artifact_lock(config.RUN_OUTPUT_DIR / ".lock"):
            build_share(destination)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Built {destination}")


if __name__ == "__main__":
    main()
