# 🤖 abihayat

> WhatsApp sohbet geçmişinden kişiselleştirilmiş bir dil modeli fine-tune et.

abihayat, bir kişinin WhatsApp mesajlarını kullanarak Llama-3 70B modelini o kişinin konuşma tarzına göre fine-tune etmeni sağlayan uçtan uca bir pipeline'dır.

---

## ✨ Ne Yapar?

1. WhatsApp export `.txt` dosyasını temizler (sistem mesajları, medya bildirimleri, linkler, silinmiş mesajlar)
2. [WAC2J](https://github.com/jaylann/WAC2J) aracılığıyla fine-tune için JSONL dataset üretir
3. [Unsloth](https://github.com/unslothai/unsloth) + LoRA ile Llama-3 70B'yi eğitir
4. Sonucu test edebilmen için interaktif bir sohbet arayüzü sunar

---

## 🚀 Hızlı Başlangıç (Google Colab)

**Gereksinim:** Google Colab Pro — A100 GPU önerilir (70B model için)

### 1. WhatsApp'tan mesajları export et

WhatsApp → Sohbet → Sağ üst menü → **Sohbeti Dışa Aktar** → **Medyasız**

### 2. Colab'da çalıştır

```python
!git clone https://github.com/KULLANICI_ADIN/abihayat.git
%cd abihayat

!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes

import sys
sys.path.insert(0, "/content/abihayat")

from abihayat.cleaner import clean_export
from abihayat.dataset import build_dataset
from abihayat.train   import TrainConfig, train
from abihayat.chat    import get_response

# Ayarlar
INPUT_FILE = "/content/mes.txt"   # export ettiğin dosya
YOUR_NAME  = "isim"               # WhatsApp'taki ismin
SYS_PROMPT = "Sen samimi bir arkadaşsın."

# Pipeline
n = clean_export(INPUT_FILE, "/content/mes_clean.txt")
print(f"{n} mesaj temizlendi")

build_dataset("/content/mes_clean.txt", "/content/dataset.jsonl", YOUR_NAME, SYS_PROMPT)

model, tokenizer = train("/content/dataset.jsonl", TrainConfig(max_steps=150))

# Test
print(get_response(model, tokenizer, "Selam naber?", SYS_PROMPT))
```

Ya da hazır Colab dosyasını kullan: [`notebooks/abihayat_colab.py`](notebooks/abihayat_colab.py)

---

## 🗂️ Proje Yapısı

```
abihayat/
├── abihayat/
│   ├── __init__.py      # Paket giriş noktası
│   ├── cleaner.py       # WhatsApp .txt temizleme
│   ├── dataset.py       # WAC2J ile JSONL üretimi
│   ├── train.py         # Unsloth / LoRA fine-tune
│   └── chat.py          # Inference ve interaktif sohbet
├── scripts/
│   └── run_pipeline.py  # Komut satırı arayüzü
├── notebooks/
│   └── abihayat_colab.py
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Komut Satırı Kullanımı

```bash
python scripts/run_pipeline.py \
    --input  /content/mes.txt \
    --name   "isim" \
    --prompt "Sen samimi bir arkadaşsın." \
    --steps  150
```

| Parametre | Açıklama | Varsayılan |
|-----------|----------|------------|
| `--input`  | Ham WhatsApp export `.txt` yolu | zorunlu |
| `--name`   | Taklit edilecek kişinin WhatsApp'taki ismi | zorunlu |
| `--prompt` | Sistem komutu | `"Sen samimi bir arkadaşsın."` |
| `--steps`  | Eğitim adımı sayısı | `150` |
| `--output` | JSONL dataset çıktı yolu | `/content/dataset.jsonl` |
| `--skip-train` | Sadece dataset üret, eğitimi atla | `False` |

---

## 🧹 Temizleme Mantığı

`cleaner.py` şunları kaldırır:

| Kaldırılan | Örnek |
|-----------|-------|
| Sistem satırları (isimsiz) | `Mesajlar uçtan uca şifrelidir...` |
| Medya bildirimleri | `<Medya dahil edilmedi>` |
| Silinmiş mesajlar | `<Bu mesaj silindi>` / `Bu mesaj silindi` |
| Düzenleme etiketleri | `<Bu mesaj düzenlendi>` |
| Tüm URL'ler | `https://...`, `www....` |
| Genel etiketler | `<image omitted>` vb. |

---

## 📋 Gereksinimler

- Python 3.10+
- CUDA uyumlu GPU (A100 önerilir — 70B model için en az 40GB VRAM)
- Google Colab Pro veya eşdeğer bir ortam

---

## ⚠️ Gizlilik Uyarısı

WhatsApp mesajları kişisel verilerdir. `.gitignore` dosyası `.txt` ve `.jsonl` dosyalarını repoya yüklememeni sağlayacak şekilde ayarlanmıştır. Mesaj dosyalarını kesinlikle herkese açık bir repoya yükleme.

---

## 🙏 Teşekkürler

- [WAC2J](https://github.com/jaylann/WAC2J) — WhatsApp → JSONL dönüşümü
- [Unsloth](https://github.com/unslothai/unsloth) — Hızlı LoRA fine-tuning
- [Meta Llama-3](https://llama.meta.com/) — Temel model
