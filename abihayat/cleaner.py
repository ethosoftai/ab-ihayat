# -*- coding: utf-8 -*-
"""
abihayat.cleaner
────────────────
WhatsApp export .txt dosyasını fine-tune için temizler.
"""

import re
from pathlib import Path


# Geçerli mesaj satırı: GG.AA.YYYY SS:DD - isim: metin
_MSG_RE = re.compile(
    r'^(\d{2}\.\d{2}\.\d{4}\s\d{2}:\d{2})\s-\s([^:]+):\s(.*)$'
)

# Satır gövdesinden kaldırılacak kalıplar
_REMOVE_PATTERNS = [
    re.compile(r'<Medya dahil edilmedi>', re.IGNORECASE),
    re.compile(r'<Bu mesaj düzenlendi>', re.IGNORECASE),
    re.compile(r'<Bu mesaj silindi>', re.IGNORECASE),
    re.compile(r'Bu mesaj silindi', re.IGNORECASE),
    re.compile(r'<[^>]+>', re.IGNORECASE),       # genel <...> etiketleri
    re.compile(r'https?://\S+', re.IGNORECASE),  # http/https URL'leri
    re.compile(r'www\.\S+', re.IGNORECASE),      # www. URL'leri
]


def clean_export(input_path: str | Path, output_path: str | Path) -> int:
    """
    Ham WhatsApp export dosyasını temizleyip output_path'e yazar.

    Temizlenen şeyler:
      - İsim içermeyen sistem satırları (şifreleme bildirimleri, grup olayları vb.)
      - <Medya dahil edilmedi> içeren satırlar
      - <Bu mesaj düzenlendi> / <Bu mesaj silindi> etiketleri
      - Tüm URL'ler (http, https, www)
      - Genel köşeli-parantez etiketleri (<...>)
      - Gövdesi boşalan satırlar

    Returns:
        Temizleme sonrası kalan satır sayısı.
    """
    input_path  = Path(input_path)
    output_path = Path(output_path)

    kept: list[str] = []

    with input_path.open('r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            m = _MSG_RE.match(line)
            if not m:
                # Sistem satırı (isim yok) → atla
                continue

            timestamp = m.group(1)
            sender    = m.group(2)
            body      = m.group(3)

            for pat in _REMOVE_PATTERNS:
                body = pat.sub('', body).strip()

            if not body:
                continue

            kept.append(f"{timestamp} - {sender}: {body}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(kept) + '\n', encoding='utf-8')

    return len(kept)
