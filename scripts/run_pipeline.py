#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/run_pipeline.py
───────────────────────
Uçtan uca pipeline:
  WhatsApp .txt → temizleme → dataset → fine-tune → test

Kullanım (Colab / terminal):
    python scripts/run_pipeline.py \
        --input  /content/mes.txt \
        --name   "ömer" \
        --prompt "Sen samimi bir arkadaşsın." \
        --steps  150
"""

import argparse
import sys
from pathlib import Path

# Repo kökünü path'e ekle (scripts/ klasöründen çalıştırılırsa)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from abihayat.cleaner import clean_export
from abihayat.dataset import build_dataset
from abihayat.train   import TrainConfig, train
from abihayat.chat    import get_response


def parse_args():
    p = argparse.ArgumentParser(description="abihayat — tam pipeline")
    p.add_argument("--input",  required=True, help="Ham WhatsApp export .txt yolu")
    p.add_argument("--name",   required=True, help="Taklit edilecek kişinin WhatsApp'taki ismi")
    p.add_argument("--prompt", default="Sen samimi bir arkadaşsın.", help="Sistem komutu")
    p.add_argument("--steps",  type=int, default=150, help="Eğitim adımı sayısı")
    p.add_argument("--clean",  default=None, help="Temizlenmiş .txt çıktı yolu (opsiyonel)")
    p.add_argument("--output", default="/content/dataset.jsonl", help="JSONL dataset çıktı yolu")
    p.add_argument("--skip-train", action="store_true", help="Eğitimi atla (sadece dataset üret)")
    return p.parse_args()


def main():
    args = parse_args()

    input_path   = Path(args.input)
    clean_path   = Path(args.clean) if args.clean else input_path.with_stem(input_path.stem + "_clean")
    dataset_path = Path(args.output)

    # ── 1. Temizleme ──────────────────────────────────────────────
    print("\n[1/4] WhatsApp export temizleniyor...")
    n = clean_export(input_path, clean_path)
    print(f"      {n} mesaj kaldı → {clean_path}")

    # ── 2. Dataset ────────────────────────────────────────────────
    print("\n[2/4] JSONL dataset üretiliyor...")
    build_dataset(
        clean_txt    = clean_path,
        output_jsonl = dataset_path,
        your_name    = args.name,
        sys_prompt   = args.prompt,
    )

    if args.skip_train:
        print("\n--skip-train aktif, eğitim atlandı.")
        return

    # ── 3. Fine-tune ──────────────────────────────────────────────
    print("\n[3/4] Model fine-tune ediliyor...")
    cfg = TrainConfig(
        max_steps  = args.steps,
        sys_prompt = args.prompt,
    )
    model, tokenizer = train(dataset_path, cfg)

    # ── 4. Hızlı test ─────────────────────────────────────────────
    print("\n[4/4] Hızlı test...\n")
    test_prompts = [
        "Selam, akşam ne yapıyoruz?",
        "naber nasıl geçti toplantı",
        "ne düşünüyorsun bu iş hakkında?",
    ]
    for prompt in test_prompts:
        print(f"👤 {prompt}")
        print(f"🤖 {get_response(model, tokenizer, prompt, args.prompt)}\n")


if __name__ == "__main__":
    main()
