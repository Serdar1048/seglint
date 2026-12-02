# seglint
Modelsiz segmentasyon veri seti linter'ı. Spec: SEGLINT_SPEC.md (önce bölüm 0'ı oku, sonra yalnızca çalıştığın fazı).
- Her faz/ajan sonrası Türkçe, ≤12 satır açıklama: Ne yaptım / Neden / Nasıl / Nasıl doğruladım / Sapma / Sıradaki.
- En fazla 3 alt ajan (.claude/agents/), sırayla çalıştır. Tüm spec'i ajana yapıştırma.
- Hedefli test: `pytest -x -q <dosya>`. Faz sonunda tüm suite + `ruff check`.
- "Hata" değil "şüpheli" de. README'deki her sayı ölçülmüş olmalı.
- Yeni bağımlılık ekleme (spec bölüm 2 dışında). Conventional Commits.
