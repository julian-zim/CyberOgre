"""Package a finished Qwen2.5-3B export for Windows and Linux under build/<run>."""
import argparse
import shlex
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import config
from dataset_artifacts import artifact_lock
from prompt_format import CONTINUATION_INSTRUCTION
from run_artifacts import EXPORT_VERSION, read_json

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LICENSE_URL = (
    f"https://huggingface.co/{BASE_MODEL}/resolve/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE"
)
BUNDLE_SYSTEM = (
    "You are simulating a group chat between friends. Use the speaker names in the transcript. "
    + CONTINUATION_INSTRUCTION
)
BUNDLE_TEMPLATE = (
    '{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}'
    '<|im_start|>user\n{{ $separator := "" }}'
    '{{ range .Messages }}{{ if or (eq .Role "user") (eq .Role "assistant") }}'
    '{{ $separator }}{{ .Content }}{{ $separator = "\\n" }}{{ end }}{{ end }}'
    '<|im_end|>\n<|im_start|>assistant\n'
)
NOTICE = """Built with Qwen
Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

The merged.gguf file was changed from the original Qwen2.5-3B-Instruct weights by
fine-tuning and quantizing it for Ollama. See LICENSE.txt for the license terms.

Install and start Ollama. On Windows, double-click run-chat.bat. On Linux, run
sh run-chat.sh from the bundle folder. Keep the launcher, Modelfile, and
merged.gguf together.

Type each message as Name: message, using your name from the original chat.
Use Ollama's multiline input to paste several speaker lines at once.
"""


def linux_launcher(name: str) -> str:
    model = shlex.quote(name)
    return f"""#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")"
export OLLAMA_HOST=127.0.0.1:11434
ollama create {model} -f Modelfile
printf '%s\\n' 'Type each message as Name: message, using your name from the original chat.'
exec ollama run {model}
"""


def write_bundle_chat_files(directory: Path) -> None:
    name = f"cyberogre-share-{config.RUN_NAME or config.DEFAULT_NAME}"
    modelfile = (
        'FROM ./merged.gguf\n'
        f'TEMPLATE """{BUNDLE_TEMPLATE}"""\n'
        f'SYSTEM """{BUNDLE_SYSTEM}"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        f'PARAMETER temperature {config.TEMPERATURE}\n'
        f'PARAMETER top_p {config.TOP_P}\n'
        f'PARAMETER num_ctx {config.NUM_CTX}\n'
    )
    windows_launcher = f"""@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "OLLAMA_HOST=127.0.0.1:11434"
ollama create "{name}" -f "Modelfile"
if errorlevel 1 goto failed
echo Type each message as Name: message, using your name from the original chat.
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
    (directory / "Modelfile").write_text(modelfile, encoding="ascii", newline="\n")
    (directory / "run-chat.bat").write_text(windows_launcher, encoding="ascii", newline="\r\n")
    linux_script = directory / "run-chat.sh"
    linux_script.write_text(linux_launcher(name), encoding="ascii", newline="\n")
    linux_script.chmod(0o700)
    (directory / "NOTICE.txt").write_text(NOTICE, encoding="ascii", newline="\r\n")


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

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination.parent) as directory:
        stage = Path(directory) / "build"
        stage.mkdir(mode=0o700)
        print(f"Copying {config.GGUF_FILE.name} into {destination}", flush=True)
        shutil.copyfile(config.GGUF_FILE, stage / "merged.gguf")
        write_bundle_chat_files(stage)
        (stage / "LICENSE.txt").write_bytes(license_bytes)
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
