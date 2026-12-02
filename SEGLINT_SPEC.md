# SEGLINT — Proje Spesifikasyonu

> Bu dosya Claude Code için **tek doğruluk kaynağıdır**. Önce "0. Çalışma Kuralları" bölümünü oku, sonra yalnızca üzerinde çalıştığın fazın bölümünü oku. Tüm dosyayı her seferinde yeniden okuma (token tasarrufu).

---

## 0. Çalışma Kuralları (ZORUNLU)

### 0.1 Açıklama protokolü
Her faz bittiğinde ve her alt ajan (subagent) döndüğünde, sohbette **Türkçe** ve **en fazla ~12 satırlık** şu formatta açıklama yap:

- **Ne yaptım:** (hangi dosyalar/modüller)
- **Neden:** (spec'teki hangi hedefe hizmet ediyor)
- **Nasıl:** (kullanılan yaklaşım/algoritma, 2-3 cümle)
- **Nasıl doğruladım:** (hangi testler, sonuçlar)
- **Spec'ten sapma var mı:** (varsa neden)
- **Sıradaki adım**

Kullanıcı (Serdar) bu projeyi CV'sine yazacak ve mülakatta anlatacak. Bu yüzden her modül için "bunu mülakatta 3 cümleyle nasıl anlatırım" sorusunun cevabı açıklamada yer almalı. Anlaşılmayan şeyi karmaşık bırakma, sadeleştir.

### 0.2 Token ekonomisi
- **En fazla 3 alt ajan** kullan (bkz. Ek A). Ajanları **sırayla** çalıştır, paralel çalıştırma.
- Ajana yalnızca ilgili spec bölüm numarasını ve gereken dosya yollarını ver. Tüm spec'i yapıştırma.
- Büyük dosyaları baştan sona okuma. İhtiyacın olan kısmı oku.
- Testleri hedefli çalıştır: `pytest -x -q tests/test_xxx.py`. Tüm suite'i yalnızca faz sonunda çalıştır.
- Ajan çıktıları ≤ 15 satır özet olsun. Ham log taşıma.
- Her fazın sonunda `git commit` at (Conventional Commits: `feat:`, `test:`, `docs:`, `ci:`).
- Kararsız kaldığın bir şey varsa (isim, lisans gibi "Açık Kararlar" 12. bölümde) varsayılanı kullan ve açıklamada belirt. Kullanıcıya gereksiz soru sorma.

### 0.3 Dürüstlük kuralı
- Araç "etiket hatası" demez, **"şüpheli"** der. Kesin hüküm vermez, kanıt gösterir.
- README ve LinkedIn metinlerindeki her sayı **ölçülmüş** olmalı. Ölçmediğin rakamı yazma.
- Rakip araçlarla karşılaştırmayı bildiğin ve doğruladığın kadarıyla, adil yap. Doğrulayamadığını yazma.
- Gerçek veri setlerinde bulunan bulguları yayımlamadan önce kullanıcıya elle doğrulatılacak örnek listesi hazırla.

---

## 1. Amaç

**Tek cümle:** Bir segmentasyon veri setini eğitime sokmadan önce tarayıp etiket ve veri hatalarını bulan, şüpheli örnekleri kanıtlı bir raporla sıralayan, **model gerektirmeyen** bir komut satırı aracı.

### 1.1 Problem
Segmentasyon modeli kötü çıktığında çoğu kişi önce mimariyi değiştirir. Sorun sık sık veridedir: hizasız maske, boş maske, tanımsız sınıf değeri, train'deki görüntünün test'te de bulunması (sızıntı), parçalanmış veya gürültülü etiketler. Bunlar eğitimden sonra fark edilir ve saatlerce GPU zamanı gider.

### 1.2 Konumlandırma ve rakipler
- Mevcut araçların bir kısmı etiket kalitesini **eğitilmiş bir modelin tahminlerine** dayanarak ölçer (örn. cleanlab'ın segmentasyon modülü `pred_probs` ister). Bu güçlü ama önce model eğitmeyi gerektirir.
- Seglint **modelsiz, eğitimden önce** çalışır: yapısal, istatistiksel, geometrik ve sızıntı kontrolleri. İkisi birbirinin alternatifi değil, tamamlayıcısıdır. README'de bu farkı adil biçimde anlat.
- Başlamadan önce (Faz 0) GitHub ve PyPI'da benzer araç taraması yap (`seglint`, `segmentation dataset validator`, `mask checker`). Bulduklarını README "Related work" bölümüne yaz. Doğrulayamadığın bir iddia yazma.

### 1.3 Hedef kullanıcı
Kendi segmentasyon veri setini hazırlayan veya indiren ML mühendisleri, araştırmacılar, öğrenciler. Özellikle tıbbi görüntüleme ve küçük/orta ölçekli veri setleri.

### 1.4 Hedefler (v0.1)
1. Tek komutla veri seti taraması: `seglint check ./data`
2. PNG indeksli maske ve COCO (polygon, opsiyonel RLE) formatı desteği
3. Kontrol kataloğu (bölüm 5): yapısal, istatistiksel, geometrik, sızıntı
4. Tek dosyalık, filtrelenebilir HTML rapor + makine okunur JSON
5. CI'da kullanılabilir exit code, GitHub Action ve pre-commit desteği
6. `pip install seglint` ile kurulum, ağır bağımlılık yok (PyTorch gerekmez)

### 1.5 Hedef olmayanlar (v0.1 kapsamı dışı)
- Model eğitimi veya model tahminine dayalı etiket hatası tespiti
- 3D hacim formatları (NIfTI/DICOM), instance segmentation'a özel kontroller
- Otomatik düzeltme (araç yalnızca raporlar, dosyalara dokunmaz)
- Web arayüzü, bulut servisi
- YOLO-seg formatı (v0.2 adayı)

### 1.6 Başarı kriterleri
- Sentetik veri setinde enjekte edilen yapısal hataların **%100'ü**, geometrik/istatistiksel hataların **≥ %90'ı** bulunur (ölçülmüş, testle kanıtlı).
- 10.000 görüntü-maske çiftlik veri seti, 8 çekirdekte makul sürede taranır (hedef: < 5 dk, ölçüp raporla).
- En az 2 gerçek halka açık veri setinde çalıştırılmış, bulgular README'de örneklerle yer alır.
- Test kapsamı ≥ %80, CI yeşil, `ruff` temiz.

---

## 2. Teknik Kararlar

| Konu | Karar | Gerekçe |
|---|---|---|
| Dil | Python ≥ 3.10 | Geniş uyumluluk |
| Çekirdek bağımlılıklar | `numpy`, `opencv-python-headless`, `Pillow`, `typer`, `rich`, `jinja2`, `tomli` (py<3.11) | Hafif, PyTorch yok |
| Opsiyonel extra | `seglint[coco]` → `pycocotools` (yalnızca RLE için) | Windows'ta kurulum sorunlarını çekirdekten uzak tut |
| Hash | pHash/dHash'i **kendimiz** `cv2.dct` ile yaz (~15 satır) | `imagehash` scipy ve PyWavelets çeker, gereksiz ağır |
| Bileşen analizi | `cv2.connectedComponentsWithStats`, `cv2.findContours` (RETR_CCOMP) | Alan, bbox, delik, çevre tek kütüphanede |
| Paralellik | `concurrent.futures.ProcessPoolExecutor` | Basit, bağımlılıksız |
| Lisans | MIT | Varsayılan, benimsemesi kolay |
| Paketleme | `pyproject.toml`, `src/` layout, `hatchling` | Modern standart |
| Lint/format | `ruff` | Tek araç |
| Test | `pytest`, `pytest-cov` | Standart |
| CLI | `typer` (komutlar: `check`, `stats`, `version`) | Okunaklı yardım çıktısı |

---

## 3. Depo Yapısı

```
seglint/
├── CLAUDE.md                  # Ek B'deki kısa içerik
├── SEGLINT_SPEC.md            # bu dosya
├── README.md
├── LICENSE
├── pyproject.toml
├── action.yml                 # GitHub Action (composite), Faz 4
├── .pre-commit-hooks.yaml     # Faz 4
├── .github/workflows/ci.yml
├── .claude/agents/            # Ek A'daki 3 ajan
├── src/seglint/
│   ├── __init__.py
│   ├── cli.py                 # typer uygulaması
│   ├── config.py              # seglint.toml / pyproject [tool.seglint]
│   ├── models.py              # Sample, Issue, SampleRecord, Severity
│   ├── pipeline.py            # iki geçişli çalıştırıcı
│   ├── loaders/
│   │   ├── base.py            # Loader arayüzü
│   │   ├── png_masks.py
│   │   └── coco.py
│   ├── checks/
│   │   ├── base.py            # Check arayüzü + registry
│   │   ├── structural.py      # S***
│   │   ├── statistical.py     # T***
│   │   ├── geometric.py       # G***
│   │   ├── leakage.py         # L***
│   │   └── alignment.py       # M*** (deneysel) — KAPSAM DIŞI (v0.1), yazılmayacak
│   ├── hashing.py             # dhash/phash, banded index
│   └── report/
│       ├── html.py
│       ├── json_out.py
│       └── templates/report.html.j2
├── tests/
│   ├── fixtures/make_dataset.py   # sentetik veri üreteci (kesin gerçek etiketli)
│   ├── test_loaders.py
│   ├── test_structural.py
│   ├── test_statistical.py
│   ├── test_geometric.py
│   ├── test_leakage.py
│   ├── test_cli.py
│   └── test_report.py
└── docs/
    └── checks.md              # her kontrolün açıklaması (README'den bağlantılı)
```

---

## 4. Çekirdek Tasarım

### 4.1 Veri modeli (`models.py`)
```python
class Severity(IntEnum): INFO = 0; WARNING = 1; ERROR = 2

@dataclass(frozen=True)
class Sample:
    id: str                 # eşsiz, genelde göreli dosya adı (uzantısız)
    split: str | None       # "train" | "val" | "test" | None
    image_path: Path | None
    mask_path: Path | None  # PNG loader için
    ann_ref: object | None  # COCO için annotation referansı

@dataclass
class Issue:
    check_id: str           # "S003"
    severity: Severity
    sample_id: str
    split: str | None
    message: str            # kısa, insan okunur
    score: float            # 0..1, "şüphe" derecesi; sıralama için
    data: dict              # ölçülen değerler (alan, oran, vs.)

@dataclass
class SampleRecord:         # 1. geçişte çıkarılan özellikler (tekrar okumayı önler)
    sample_id: str; split: str | None
    height: int; width: int
    class_pixel_counts: dict[int, int]
    components: dict[int, list[ComponentStat]]   # sınıf -> bileşenler (alan, bbox, çevre)
    sha256: str; phash: int; dhash: int
```

### 4.2 İki geçişli pipeline (`pipeline.py`)
Aynı dosyayı tekrar tekrar okumamak için:
1. **1. geçiş (örnek bazlı, process pool):** görüntü + maske bir kez yüklenir, ortak özellikler (`SampleRecord`) çıkarılır, örnek bazlı kontroller (`run_sample`) çalışır. Dönüş: `(SampleRecord, list[Issue])`.
2. **2. geçiş (veri seti bazlı, tek süreç):** yalnızca `SampleRecord` listesi üzerinde `run_dataset` kontrolleri çalışır (sızıntı, sınıf dengesizliği, çözünürlük aykırılıkları). Disk okuması yok.

Bozuk bir dosya tüm taramayı **durdurmamalı**: `S004` issue'su üretilir ve tarama devam eder.

### 4.3 Check arayüzü (`checks/base.py`)
```python
class Check(Protocol):
    id: str
    default_severity: Severity
    scope: Literal["sample", "dataset"]
    experimental: bool
    def run_sample(self, ctx, sample, image, mask) -> list[Issue]: ...      # scope == "sample"
    def run_dataset(self, ctx, records) -> list[Issue]: ...                 # scope == "dataset"
```
Kontroller bir **registry**'ye dekoratörle kaydolur; CLI `--select S001,G002` / `--ignore G004` ile seçilebilir.

### 4.4 Maske ve etiket kuralları
- PNG maske: tercihen indeksli (mod `P`) veya tek kanallı (`L`/`I;16`) PNG. Piksel değeri = sınıf kimliği. `Image.open` → `np.array` ile indeks değerleri doğrudan alınır; **JPEG maske uyarısı** ver (sıkıştırma etiketleri bozar), kontrol kimliği `S008`.
- `ignore_index` varsayılan `255`, yapılandırılabilir (sınıf sayımlarına ve bileşen analizine dahil edilmez).
- İkili maske (0/255) için `--binary` bayrağı: 255 → 1 normalize edilir.
- RGB renk maskeleri için `--palette palette.json` ile renk→sınıf eşlemesi (v0.1'de basit sürüm; yoksa `S006` uyarısı).
- Dosya eşleştirme: görüntü ve maske **kök adı (stem) ile** eşlenir; maske tarafında opsiyonel sonek (`_mask`, `_segmentation`, `_gt`) `mask_suffix` ile yapılandırılır.
- Dizin düzenleri (otomatik algılanır, `--layout` ile zorlanabilir):
  - `A`: `data/{split}/images/*`, `data/{split}/masks/*`
  - `B`: `data/images/{split}/*`, `data/masks/{split}/*`
  - `C`: `--images DIR --masks DIR` (split yok, düz)
- Büyük/küçük harf ve uzantı farkı (`.jpg` vs `.png`) eşleştirmeyi bozmamalı.

### 4.5 Yapılandırma (`config.py`)
`seglint.toml` veya `pyproject.toml` içinde `[tool.seglint]`. CLI bayrakları dosyayı ezer. Örnek:
```toml
[tool.seglint]
ignore_index = 255
mask_suffix = "_mask"
classes = { 0 = "background", 1 = "wheal", 2 = "control" }

[tool.seglint.thresholds]
speckle_max_area_frac = 0.0001   # + mutlak taban 4 piksel
max_components_per_class = 10    # sınıf bazlı override: [tool.seglint.thresholds.per_class.1]
near_dup_hamming = 4
jagged_mad_z = 3.5
```

### 4.6 Exit code
- `0`: `--fail-on` seviyesinde (varsayılan `error`) sorun yok
- `1`: en az bir issue `--fail-on` seviyesinde veya üstünde
- `2`: kullanım/IO hatası (veri yolu yok, geçersiz config)

---

## 5. Kontrol Kataloğu

Her kontrolün: kimliği, ne yakaladığı, varsayılan şiddeti, eşiği ve **sahte pozitif riski** `docs/checks.md`'de belgelenir. `score` 0..1 şüphe derecesidir ve raporda sıralamayı belirler.

### 5.1 Yapısal (S) — scope: sample
| ID | Ne yakalar | Şiddet |
|---|---|---|
| S001 | Görüntünün maskesi yok | ERROR |
| S002 | Maskenin görüntüsü yok (yetim maske) | ERROR |
| S003 | Görüntü ve maske boyutu uyuşmuyor | ERROR |
| S004 | Dosya okunamıyor/bozuk | ERROR |
| S005 | Maskede tanımlı sınıf listesi dışında değer var (`ignore_index` hariç) | ERROR |
| S006 | Beklenmeyen maske modu (örn. RGB ama palet verilmemiş, çok kanallı) | WARNING |
| S007 | EXIF yönelim sorunu: görüntüde boyut değiştiren EXIF yönelimi (5–8) var ve maske yalnızca ham boyutla uyuşuyor | WARNING |
| S008 | Maske kayıplı formatta (JPEG) | WARNING |

### 5.2 İstatistiksel (T)
| ID | Ne yakalar | Scope | Şiddet |
|---|---|---|---|
| T001 | Boş maske (yalnız arka plan). Kimi veri setinde meşrudur; `allow_empty_masks` ile kapatılır | sample | WARNING |
| T002 | Bir split'te hiç görünmeyen veya çok nadir sınıf; sınıf piksel dağılımı özeti | dataset | WARNING |
| T003 | Çözünürlük aykırıları (medyan ± MAD tabanlı) — **v0.1: profil kontrolü, varsayılan kapalı** (bilgi olarak veri seti profilinde; `--include-profile-checks`) | dataset | INFO |
| T004 | Split'ler arası sınıf dağılımı sapması (örn. test'te sınıf oranı train'den çok farklı) | dataset | INFO |

### 5.3 Geometrik (G) — scope: sample
Hepsi `SampleRecord.components` üzerinden hesaplanır (ek disk okuması yok).
| ID | Ne yakalar | Not |
|---|---|---|
| G001 | Sınıf başına aşırı parçalanma: bileşen sayısı `max_components_per_class` üstünde | Sınıf bazlı eşik override edilebilir |
| G002 | Tek piksel/küçük gürültü (speckle): alan ≤ `max(4, speckle_max_area_frac * H*W)` | |
| G003 | Bir sınıfın içindeki küçük delikler (`findContours` hiyerarşisi) | INFO |
| G004 | Maske görüntü kenarına yapışıyor — **v0.1: profil kontrolü, varsayılan kapalı** (Pet'te %69.6; bkz. docs/checks.md) | INFO, kırpılmış nesne olabilir |
| G005 | Aşırı pürüzlü sınır: `çevre / sqrt(alan)` oranı, aynı sınıfın veri seti medyanına göre robust z-skoru (MAD) `jagged_mad_z` üstünde — **v0.1: deneysel, varsayılan kapalı** (`--experimental`; bozma testinde AUROC 0.49–0.53) | Veri setine göreli, mutlak eşik yok |

### 5.4 Sızıntı ve tekrar (L) — scope: dataset
| ID | Ne yakalar | Şiddet |
|---|---|---|
| L001 | Birebir aynı görüntü (sha256) | ERROR (split'ler arası), WARNING (aynı split) |
| L002 | Yakın tekrar (pHash Hamming ≤ `near_dup_hamming`) aynı split içinde | WARNING |
| L003 | **Split'ler arası** yakın tekrar (train↔val/test) | ERROR |

**Verimli arama:** 64 bitlik hash'i `k+1` banda böl (k = Hamming eşiği). Güvercin yuvası ilkesi gereği Hamming ≤ k olan iki hash en az bir bantta birebir aynıdır. Aynı banttaki adaylar kovada toplanır, yalnızca adaylar için tam Hamming hesaplanır. O(n²) kaba kuvvet **kullanma**.

### 5.5 Hizalama (M) — DENEYSEL, varsayılan kapalı (`--experimental`)

> **KAPSAM DIŞI (v0.1).** Kapsam kararı (2026-12-02): seglint görüntüden bağımsız bir maske sağlık
> kontrolüdür; görüntü–maske uyumu (M001; kayma, kaba çokgen, yanlış maske tespiti) bu sürümde yok.
> Gerekçe: kör test ve kontrollü bozma testi (docs/benchmarks.md). Aşağıdaki metin kayıt için korunuyor.
| ID | Ne yakalar |
|---|---|
| M001 | Maske sınırının görüntüdeki kenarlarla uyumu. Maske sınırında ortalama gradyan büyüklüğü (Sobel), maskenin ±d piksel (d ≈ min(H,W)'nin %5'i) 4 yönde kaydırılmış sınırlarındaki ortalamadan düşükse maske hizasız olabilir |

M001 düşük kontrastlı tıbbi görüntülerde gürültülüdür. Eşik uygulama, yalnızca **sıralama skoru** üret ve raporda "deneysel" etiketle göster. Sahte pozitif oranını gerçek veri setinde ölç ve `docs/checks.md`'ye yaz.

---

## 6. CLI Tasarımı

```
seglint check PATH [--format png|coco] [--images DIR --masks DIR] [--layout A|B|C]
                   [--coco-json FILE] [--mask-suffix _mask] [--classes classes.json]
                   [--ignore-index 255] [--binary] [--palette palette.json]
                   [--select IDS] [--ignore IDS] [--experimental]
                   [--workers N] [--fail-on error|warning|info]
                   [--report report.html] [--json out.json] [--max-examples 50]
seglint stats PATH [...]      # yalnızca özet: örnek sayısı, split dağılımı, sınıf histogramı
seglint version
```

Terminal çıktısı (`rich`): özet tablo (kontrol kimliği × sayı × şiddet), en şüpheli 10 örnek, rapor yolu. Sessiz mod `-q`.

---

## 7. Rapor

### 7.1 HTML (`report/html.py`, tek dosya)
- Başlık: veri seti yolu, tarih, seglint sürümü, özet sayaçları (ERROR/WARNING/INFO).
- Kontrol başına bölüm; her bölümde `--max-examples` kadar **en yüksek `score`'lu** örnek.
- Her örnek: küçük resim (256 px JPEG, **base64 gömülü**) + maske **yarı saydam üst üste bindirme**, mesaj, ölçülen değerler.
- Vanilla JS ile filtre (kontrol kimliği, şiddet, split) ve arama. Harici CDN/internet bağımlılığı **olmasın**.
- Dosya boyutu sınırı: örnek sayısı ve küçük resim boyutuyla kontrol altında (hedef: tipik raporda < 20 MB).

### 7.2 JSON (`report/json_out.py`)
Şema sürümlü (`"schema_version": 1`): `summary`, `config`, `issues[]` (Issue alanları), `class_stats`, `splits`. CI ve diğer araçlar tüketebilsin.

---

## 8. Test Stratejisi

### 8.1 Sentetik veri üreteci (`tests/fixtures/make_dataset.py`)
Küçük bir veri seti üretir (örn. 60 görüntü, 3 sınıf) ve **bilinen hataları enjekte eder**, her enjeksiyonun kimliğini `ground_truth.json`'a yazar:
- eksik maske, yetim maske, boyut uyuşmazlığı, bozuk PNG, tanımsız sınıf değeri, JPEG maske
- boş maske, bir split'ten tamamen eksik sınıf
- speckle gürültüsü, parçalanmış maske, kenara yapışık maske, pürüzlü sınır
- train'den test'e kopyalanmış birebir ve hafif değiştirilmiş (parlaklık, hafif ölçek) görüntüler

### 8.2 Test türleri
- **Doğruluk testi:** her kontrol için enjekte edilen hataların bulunma oranı (recall) ve temiz örneklerde yanlış alarm oranı (precision) **test içinde assert edilir**. Bu sayılar README'ye girer.
- **Birim testler:** hash fonksiyonları (bilinen çiftler), banded index (kaba kuvvetle aynı sonucu verdiğini rastgele veriyle karşılaştır), dosya eşleştirme, config birleştirme.
- **CLI testleri:** `typer.testing.CliRunner` ile exit code (0/1/2), `--select/--ignore`, JSON çıktısı şeması.
- **Dayanıklılık:** bozuk dosya taramayı durdurmaz; boş klasör anlamlı hata verir (exit 2).
- Windows ve Linux'ta CI.

---

## 9. CI/CD

`.github/workflows/ci.yml`: `ubuntu-latest` ve `windows-latest`, Python 3.10/3.11/3.12 matrisi; adımlar: `pip install -e .[dev]`, `ruff check`, `ruff format --check`, `pytest --cov`. Kapsam eşiği: %80.

`action.yml` (composite): `seglint` kurar, `seglint check` çalıştırır, HTML raporu artifact olarak yükler, exit code ile job'ı kırar. `.pre-commit-hooks.yaml`: aynı komutu hook olarak sunar.

PyPI yayını: GitHub Actions + **Trusted Publishing** (token saklamadan). `v0.1.0` etiketiyle tetiklenir. Yayından önce TestPyPI'da dene.

---

## 10. Fazlar ve Kabul Kriterleri

Her faz = bir veya birkaç `git commit`. Faz sonu: açıklama protokolü (0.1).

### Faz 0 — İskelet (≈ yarım gün) · Ajan: core-engineer
- [ ] `pyproject.toml`, `src/` yapısı, `ruff`, `pytest`, `CLAUDE.md` (Ek B), CI iskeleti
- [ ] Benzer araç taraması (1.2), sonuçlar `docs/related-work.md`
- [ ] **Kabul:** `pip install -e .[dev]`, `seglint version`, `pytest` (boş testle) ve CI yeşil.

### Faz 1 — Çekirdek + yapısal kontroller (≈ 4-5 gün) · Ajanlar: core-engineer → checks-engineer
- [ ] `models.py`, `config.py`, `loaders/png_masks.py`, dosya eşleştirme, dizin düzeni algılama
- [ ] `tests/fixtures/make_dataset.py` (yapısal hatalar için)
- [ ] `checks/base.py` + registry, `checks/structural.py` (S001–S008), `pipeline.py` (1. geçiş)
- [ ] `cli.py` (`check`, `stats`), JSON çıktı, exit code
- [ ] **Kabul:** sentetik veri setinde S001–S008 recall = %100, yanlış alarm = 0; CLI testleri geçer.

### Faz 2 — İstatistiksel + geometrik + paralellik (≈ 4-5 gün) · Ajan: checks-engineer
- [ ] `SampleRecord` özellik çıkarımı, `checks/statistical.py` (T001–T004), `checks/geometric.py` (G001–G005)
- [ ] 2. geçiş (dataset scope), `ProcessPoolExecutor` ile `--workers`
- [ ] Sentetik üreteçte geometrik/istatistiksel hatalar
- [ ] **Kabul:** T/G recall ≥ %90, temiz örneklerde yanlış alarm oranı raporlanmış; 10k örnekte süre ölçülmüş.

### Faz 3 — Sızıntı + COCO + HTML rapor (≈ 5-6 gün) · Ajanlar: checks-engineer → report-release
- [ ] `hashing.py` (dhash/phash, banded index, kaba kuvvet eşdeğerlik testi), `checks/leakage.py` (L001–L003)
- [ ] `loaders/coco.py` (polygon `cv2.fillPoly`, RLE `pycocotools` extra'sı, `iscrowd`, kategori→ardışık sınıf eşlemesi)
- [ ] `report/html.py` + şablon (7.1), `--max-examples`
- [ ] **Kabul:** sızıntı recall ≥ %95 (birebir ve hafif değiştirilmiş kopyalar), COCO ile PNG aynı sentetik veride aynı sonucu verir, rapor tarayıcıda internetsiz açılır.

### Faz 4 — Cila ve yayın (≈ 3-4 gün) · Ajan: report-release
- [ ] ~~`checks/alignment.py` (M001, deneysel) ve gerçek veride sahte pozitif ölçümü~~ — KAPSAM DIŞI (v0.1), bkz. 5.5
- [ ] **Gerçek veri seti çalıştırmaları (en az 2):** halka açık bir tıbbi (örn. ISIC/Kvasir-SEG) ve genel bir veri seti (örn. Pascal VOC). Veriyi **repoya koyma**, indirme komutlarını README'de ver. Lisansları kontrol et.
- [ ] Bulunan şüpheli örneklerden kullanıcının **elle doğrulayacağı** liste (8-10 görsel)
- [ ] `README.md` (11. bölüm), `docs/checks.md`, demo GIF için senaryo scripti
- [ ] `action.yml`, `.pre-commit-hooks.yaml`, TestPyPI → PyPI, `v0.1.0` etiketi
- [ ] **Kabul:** `pip install seglint` temiz sanal ortamda çalışır, README'deki her komut denendi, rakamlar ölçülmüş.

---

## 11. README Gereksinimleri
1. En üstte **10 saniyelik demo GIF** (terminal çıktısı + rapor), tek cümlelik değer önerisi
2. 3 satırda kurulum ve ilk kullanım
3. "Neden?" bölümü: problem + modelsiz yaklaşımın cleanlab gibi model tabanlı araçlardan farkı (adil, tamamlayıcı)
4. Kontrol tablosu (ID, ne yakalar, şiddet) + `docs/checks.md` bağlantısı
5. Örnek rapor ekran görüntüsü
6. Gerçek veri setinde bulgular (sayılar **ölçülmüş**, örnekler "şüpheli" diye etiketli)
7. CI/GitHub Action/pre-commit kullanımı
8. Yapılandırma örneği, desteklenen formatlar, bilinen sınırlar
9. Yol haritası (YOLO-seg, model destekli mod, NIfTI)
10. Katkı rehberi (kısa), lisans (MIT)

---

## 12. Açık Kararlar (varsayılanlarla ilerle)
- **İsim:** `seglint` (PyPI'da boş görünüyor; yayından önce GitHub'da çakışmayı da kontrol et). Alternatif: `maskdoctor`.
- **Lisans:** MIT.
- **Minimum Python:** 3.10.
- **GitHub sahibi:** kullanıcının kişisel hesabı (COMMONCODEBASE organizasyonu altına taşıma sonradan düşünülebilir).

---

## Ek A — Alt Ajanlar (en fazla 3)

`.claude/agents/` altına şu dosyaları oluştur. Her biri **dar bir sorumluluğa** ve **sınırlı araca** sahip olsun. Ajanlar sırayla çalışır; ana oturum orkestratördür ve açıklamayı (0.1) o yapar.

**`.claude/agents/core-engineer.md`**
```markdown
---
name: core-engineer
description: Seglint iskeleti, veri modeli, config, loader'lar, pipeline ve CLI. Faz 0-1'de ve çekirdek değişikliklerinde kullan.
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---
Sen seglint'in çekirdek mühendisisin. SEGLINT_SPEC.md'nin yalnızca sana verilen bölümlerini oku (genelde 2, 3, 4, 6).
Kurallar: spec'teki arayüzlere uy, yeni bağımlılık ekleme (2. bölümdeki tablo dışında), küçük adımlarla ilerle,
hedefli test çalıştır (`pytest -x -q <dosya>`). Bittiğinde en fazla 15 satır özet dön: ne yaptın, neden,
hangi testler geçti, spec'ten sapma var mı. Ham log döndürme.
```

**`.claude/agents/checks-engineer.md`**
```markdown
---
name: checks-engineer
description: Kontrol kataloğu (S/T/G/L/M), sentetik veri üreteci ve doğruluk testleri. Faz 1-3'te kullan.
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---
Sen seglint'in kontrol mühendisisin. Yalnızca SEGLINT_SPEC.md bölüm 5 ve 8'i (ve gerekirse 4.3-4.4) oku.
Her kontrol için: (1) sentetik üreteçte enjekte edilen hata, (2) recall/precision assert eden test,
(3) docs/checks.md girişi (ne yakalar, eşik, sahte pozitif riski). Eşikleri uydurma, ölçerek ayarla ve ölçümü not et.
Bittiğinde en fazla 15 satır özet dön. Ham log döndürme.
```

**`.claude/agents/report-release.md`**
```markdown
---
name: report-release
description: HTML/JSON rapor, paketleme, CI, GitHub Action, README ve yayın hazırlığı. Faz 3-4'te kullan.
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---
Sen seglint'in rapor ve yayın mühendisisin. SEGLINT_SPEC.md bölüm 7, 9, 11'i oku.
Rapor tek dosya, internetsiz açılmalı. README'deki her komutu çalıştırıp doğrula, her sayı ölçülmüş olmalı.
Yayından önce TestPyPI'da dene. Bittiğinde en fazla 15 satır özet dön. Ham log döndürme.
```

Not: Ajan sayısı **3'ü geçmeyecek**. Yeni iş çıkarsa mevcut üç ajandan birine ver, yeni ajan oluşturma.

---

## Ek B — `CLAUDE.md` (depo köküne, kısa tut)
```markdown
# seglint
Modelsiz segmentasyon veri seti linter'ı. Spec: SEGLINT_SPEC.md (önce bölüm 0'ı oku, sonra yalnızca çalıştığın fazı).
- Her faz/ajan sonrası Türkçe, ≤12 satır açıklama: Ne yaptım / Neden / Nasıl / Nasıl doğruladım / Sapma / Sıradaki.
- En fazla 3 alt ajan (.claude/agents/), sırayla çalıştır. Tüm spec'i ajana yapıştırma.
- Hedefli test: `pytest -x -q <dosya>`. Faz sonunda tüm suite + `ruff check`.
- "Hata" değil "şüpheli" de. README'deki her sayı ölçülmüş olmalı.
- Yeni bağımlılık ekleme (spec bölüm 2 dışında). Conventional Commits.
```
