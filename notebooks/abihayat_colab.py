# -*- coding: utf-8 -*-
"""
notebooks/abihayat_colab.py
────────────────────────────
Google Colab'da hücre hücre çalıştırmak için.
Her # %%  bir hücre başlangıcıdır.
Colab'a .ipynb olarak yüklemek istersen:
    jupytext --to notebook abihayat_colab.py
"""

# %% [markdown]
# # 🤖 abihayat — WhatsApp'tan Kişisel AI Fine-Tune
# **Ne yapar?**
# WhatsApp sohbet geçmişinle Llama-3 70B'yi fine-tune ederek
# istediğin kişiyi taklit eden bir model üretir.
#
# **Gereksinimler:** Google Colab Pro (A100 GPU önerilir)

# %% [markdown]
# ## 1 — Repo Kurulumu

# %%
!git clone https://github.com/KULLANICI_ADIN/abihayat.git   # ← kendi repo adresin
# %cd abihayat

# %%
!pip install --upgrade pip
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes

# %% [markdown]
# ## 2 — Ayarlar
# Burası senin değiştireceğin tek yer ✏️

# %%
INPUT_FILE  = "/content/mes.txt"          # WhatsApp'tan export ettiğin .txt
YOUR_NAME   = "ömer"                      # WhatsApp'taki ismin (tam eşleşmeli)
SYS_PROMPT  = "Sen samimi bir arkadaşsın."
MAX_STEPS   = 150                          # Daha uzun = daha iyi, daha yavaş

# %% [markdown]
# ## 3 — Pipeline'ı Çalıştır

# %%
import sys
sys.path.insert(0, "/content/abihayat")

from abihayat.cleaner import clean_export
from abihayat.dataset import build_dataset
from abihayat.train   import TrainConfig, train
from abihayat.chat    import get_response, interactive_chat

# %%
# 3a. Temizleme
CLEAN_FILE   = "/content/mes_clean.txt"
DATASET_FILE = "/content/dataset.jsonl"

n = clean_export(INPUT_FILE, CLEAN_FILE)
print(f"✅ {n} mesaj temizlendi → {CLEAN_FILE}")

# %%
# 3b. Dataset üretimi
build_dataset(
    clean_txt    = CLEAN_FILE,
    output_jsonl = DATASET_FILE,
    your_name    = YOUR_NAME,
    sys_prompt   = SYS_PROMPT,
)

# %%
# 3c. Fine-tune
cfg = TrainConfig(max_steps=MAX_STEPS, sys_prompt=SYS_PROMPT)
model, tokenizer = train(DATASET_FILE, cfg)

# %% [markdown]
# ## 4 — Test Et

# %%
test_prompts = [
    "Selam, akşam ne yapıyoruz?",
    "naber nasıl geçti toplantı",
    "ne düşünüyorsun bu iş hakkında?",
]
for prompt in test_prompts:
    print(f"👤 {prompt}")
    print(f"🤖 {get_response(model, tokenizer, prompt, SYS_PROMPT)}\n")

# %%
# İnteraktif sohbet (isteğe bağlı)
# interactive_chat(model, tokenizer, SYS_PROMPT)
