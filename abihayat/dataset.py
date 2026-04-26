# -*- coding: utf-8 -*-
"""
abihayat.dataset
────────────────
Temizlenmiş WhatsApp .txt dosyasından WAC2J aracılığıyla
fine-tune için JSONL dataset üretir.
"""

import os
import subprocess
from pathlib import Path


WAC2J_REPO = "https://github.com/jaylann/WAC2J.git"
WAC2J_DIR  = Path("/content/WAC2J")

# WAC2J processing.py'daki regex ve tarih formatı yamaları
_NEW_PATTERN     = r'^(\d{2}\.\d{2}\.\d{4}\s\d{2}:\d{2})\s-\s([^:]+):\s(.*)$'
_NEW_DATE_FORMAT = '%d.%m.%Y %H:%M'


def _clone_wac2j() -> None:
    """WAC2J reposunu klonlar (yoksa)."""
    if not WAC2J_DIR.exists():
        subprocess.run(["git", "clone", WAC2J_REPO, str(WAC2J_DIR)], check=True)
    else:
        print("WAC2J zaten mevcut, klonlama atlandı.")


def _install_wac2j_deps() -> None:
    """WAC2J bağımlılıklarını yükler."""
    req = WAC2J_DIR / "requirements.txt"
    subprocess.run(["pip", "install", "-r", str(req)], check=True)


def _patch_processing_py() -> None:
    """
    WAC2J/src/processing.py içindeki regex ve tarih formatını
    Türkçe WhatsApp export formatına göre günceller.
    """
    target = WAC2J_DIR / "src" / "processing.py"
    lines  = target.read_text(encoding='utf-8').splitlines(keepends=True)

    with target.open('w', encoding='utf-8') as f:
        for line in lines:
            if 'pattern = r' in line:
                f.write(f"    pattern = r'{_NEW_PATTERN}'\n")
            elif 'strptime(timestamp_str,' in line:
                f.write(
                    f"                        timestamp = datetime.strptime("
                    f"timestamp_str, '{_NEW_DATE_FORMAT}')\n"
                )
            else:
                f.write(line)

    print("✅ processing.py güncellendi.")


def build_dataset(
    clean_txt: str | Path,
    output_jsonl: str | Path,
    your_name: str,
    sys_prompt: str = "Sen samimi bir arkadaşsın.",
) -> None:
    """
    Temizlenmiş WhatsApp .txt dosyasından JSONL dataset üretir.

    Args:
        clean_txt:    Temizlenmiş mesaj dosyasının yolu.
        output_jsonl: Çıktı JSONL dosyasının yolu.
        your_name:    Modelin taklit edeceği kişinin WhatsApp'taki ismi.
        sys_prompt:   Modele verilecek sistem komutu.
    """
    clean_txt    = Path(clean_txt)
    output_jsonl = Path(output_jsonl)

    _clone_wac2j()
    _install_wac2j_deps()
    _patch_processing_py()

    prev_dir = Path.cwd()
    os.chdir(WAC2J_DIR)

    try:
        subprocess.run(
            [
                "python3", "-m", "src",
                str(clean_txt),
                "--name",       your_name,
                "--sys-prompt", sys_prompt,
                "--output",     str(output_jsonl),
                "--no-mod",
            ],
            check=True,
        )
    finally:
        os.chdir(prev_dir)

    print(f"✅ Dataset oluşturuldu → {output_jsonl}")
