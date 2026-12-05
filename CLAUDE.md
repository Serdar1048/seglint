# seglint
Modelsiz segmentasyon veri seti linter'ı. Spec: notes/SEGLINT_SPEC.md (yerel, repoda değil; önce bölüm 0'ı oku, sonra yalnızca çalıştığın fazı).
- Her faz/ajan sonrası Türkçe, ≤12 satır açıklama: Ne yaptım / Neden / Nasıl / Nasıl doğruladım / Sapma / Sıradaki.
- En fazla 3 alt ajan (.claude/agents/), sırayla çalıştır. Tüm spec'i ajana yapıştırma.
- Hedefli test: `pytest -x -q <dosya>`. Faz sonunda tüm suite + `ruff check`.
- "Hata" değil "şüpheli" de. README'deki her sayı ölçülmüş olmalı.
- Yeni bağımlılık ekleme (spec bölüm 2 dışında). Conventional Commits.
- Kapsam (2026-12-02): görüntüden bağımsız maske sağlık kontrolü (mutlak + veri setine göre göreli). M001 / görüntü–maske uyumu KAPSAM DIŞI (v0.1). L001–L004 ikincil "veri seti hijyeni" modülü.
- Python komutlarını her zaman `.venv\Scripts\python` ile çalıştır (`.venv/Scripts/python -m pytest`, `.venv/Scripts/ruff`, `.venv/Scripts/seglint`); sistem Python'unu asla kullanma, tek satırlık bir düzenleme ya da `python -` için bile. Arka planda süreç başlatırsan işin bittiğinde kapat.
- Kontrol veya rapor değişirse `docs/sample_report.html`'i yeniden üret: `.venv/Scripts/python scripts/make_sample_report.py` (yalnızca `seglint demo` sentetik verisi).
