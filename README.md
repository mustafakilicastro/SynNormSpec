# SynNormSpec — Synthetic-Guided Interactive Continuum Normalization & Template Matching Tool

![Status](https://img.shields.io/badge/Status-Experimental%20%2F%20Testing-orange)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![GUI](https://img.shields.io/badge/GUI-PyQt5%20%2B%20Matplotlib-2c6e49)
![Compatible](https://img.shields.io/badge/Workflow-iSpec%20Compatible-1d6f72)

**SynNormSpec**, yıldız tayflarının etkileşimli süreklilik (continuum) normalizasyonu, dikine hız ($RV_1$) ölçümü ve sentetik tayf ızgaralarıyla en iyi model eşleştirmesi için geliştirilen **PyQt5 + Matplotlib** tabanlı bir bilimsel analiz aracıdır.

Özellikle çift çizgili tayfsal çift yıldızlar (SB2) ve yoğun soğurma çizgisi içeren tayflarda; kullanıcı onaylı yerel tepe/süreklilik noktaları, bireysel çizgi kanat omuzları (wing shoulders) ve şekil-korumalı **PCHIP** (*Piecewise Cubic Hermite Interpolating Polynomial*) spline interpolasyonu kullanarak ikinci bileşen çizgilerini bozmadan güvenilir normalizasyon sağlar.

> [!WARNING]
> **Geliştirme ve Test Aşaması Bildirimi (Alpha / Testing Phase):**
> Bu yazılım şu anda aktif geliştirme ve bilimsel doğrulama aşamasındadır. 3 parametreli optimizasyon skorlama ağırlıkları, kanat omuzu hizalama toleransları ve arayüz bileşenleri farklı dalga boyu bölgeleri ile tayf türleri üzerinde test edilmektedir. Dosya yapısı ve parametre varsayılanları güncellenebilir.

---

## `iSpec` Entegrasyonu ve Bilimsel Atıf

**SynNormSpec**, **iSpec** (*Integrated Spectroscopic Framework*) tayf analiz iş akışıyla doğrudan uyumlu çalışacak şekilde tasarlanmıştır:
* Girdi olarak `iSpec` formatındaki 2 veya 3 sütunlu (`waveobs`, `flux`, `err`) ASCII tayf dosyalarını ve `iSpec` ile üretilmiş sentetik tayf ızgaralarını (`grid_*.txt`) kullanır.
* Normalize edilen tayfları doğrudan `iSpec` tarafından okunabilen `*_nspec.txt` formatında (`waveobs`, `flux`, `err` sütun yapısıyla) dışa aktarır.

Bu yazılımı veya ürettiği `*_nspec.txt` çıktılarını akademik çalışmalarınızda kullanırken lütfen **iSpec** temel makalelerine atıfta bulunun:

* **Blanco-Cuaresma, S., Soubiran, C., Heiter, U., & Jofré, P. (2014).** *Determining stellar atmospheric parameters and chemical abundances of FGK stars with iSpec.* Astronomy & Astrophysics, 569, A111. [https://doi.org/10.1051/0004-6361/201423945](https://doi.org/10.1051/0004-6361/201423945)
* **Blanco-Cuaresma, S. (2019).** *Modern stellar spectroscopy with iSpec.* Monthly Notices of the Royal Astronomical Society, 486(2), 2075–2101. [https://doi.org/10.1093/mnras/stz549](https://doi.org/10.1093/mnras/stz549)

<details>
<summary><b>BibTeX Kayıtları (iSpec)</b></summary>

```bibtex
@ARTICLE{2014A&A...569A.111B,
       author = {{Blanco-Cuaresma}, S. and {Soubiran}, C. and {Heiter}, U. and {Jofr{\'e}}, P.},
        title = "{Determining stellar atmospheric parameters and chemical abundances of FGK stars with iSpec}",
      journal = {\aap},
         year = 2014,
        month = sep,
       volume = {569},
          eid = {A111},
        pages = {A111},
          doi = {10.1051/0004-6361/201423945}
}

@ARTICLE{2019MNRAS.486.2075B,
       author = {{Blanco-Cuaresma}, S.},
        title = "{Modern stellar spectroscopy with iSpec}",
      journal = {\mnras},
         year = 2019,
        month = jun,
       volume = {486},
       number = {2},
        pages = {2075-2101},
          doi = {10.1093/mnras/stz549}
}
```
</details>

---

## 7 Adımlı Etkileşimli İş Akışı

| Adım | Modül / Sekme | İşlev |
| :--- | :--- | :--- |
| **0** | **Veri Yükleme** | Ham tayf klasörü, asıl sentetik ızgara klasörü, referans/ideal sentetik dosyaları ve `.json` oturum yükleme/kaydetme. |
| **1** | **İdeal Sentetik Seçimleri** | Her ideal sentetik için ayrı ayrı continuum/tepe noktaları (Tek Tık) ve soğurma bölgeleri (`A1-A2-A3`) işaretleme (dip dibe çizgiler birleştirilmez). |
| **2** | **RV1 & Ham Tayf Seçimleri** | Gözlenen tayf üzerinde `A1-A2-A3` çizgi merkezi/bisector yöntemiyle $RV_1$ ölçümü, ham tayfa özgü soğurma bölgeleri (ör. SB2 ikincil bileşen çizgileri) ve yerel tepe noktaları seçimi. |
| **3** | **Güvenilir Katalog** | Çoklu ideal sentetikler arası 1'e 1 nokta denkleştirme, alan ortalaması alma ve Ortak / Ham-Özel / Sentetik-Özel sınıflandırması. |
| **4** | **Oto Esnek Fit / Uyum** | Nokta bazlı esnetme yarıçapı (nm), köprü esnetme gücü ve düğüm adımı (nm) parametreleriyle PCHIP spline optimizasyonu ve tüm sentetik ızgaranın taranması. |
| **5** | **Sınıflama, Log & Seçim** | Süreklilik RMS, kanat morfolojisi ve toplam uyum skoruna göre sıralama tablosu (`*_syn_ranking_log.txt` dışa aktarımı). |
| **6** | **Norm Spline & Kayıt** | Spline düğümlerinin fare ile ince ayarı ve `iSpec` uyumlu `*_nspec.txt` dosyalarının tekli veya toplu kaydı. |

---

## Kurulum ve Erişim Durumu

> [!NOTE]
> - Yazılım şu anda **test aşamasında** olduğu için erken sürüm (release) paketi ve doğrudan kurulum dağıtımı henüz paylaşıma açılmamıştır.
> - Doğrulama süreci tamamlandığında kurulum talimatları, örnek veri seti ve kullanım kılavuzu bu bölüme eklenecektir.
> - **Gereksinimler:** Python 3.9+, `numpy`, `scipy`, `PyQt5`, `matplotlib`.

---

## Etkileşimli Grafik Kısayolları

* **`n`:** Aktif tayf için süreklilik spline düğümlerini güncel parametrelerle yeniden üretir (6. Sekme).
* **`w`:** Aktif normalize tayfı `normalized_spec/*_nspec.txt` olarak kaydeder (6. Sekme).
* **`Home` / `F11`:** Aktif grafik görünümünü sıfırlar / Tam ekran modunu açıp kapatır.
* **Fare Tekerleği:** Yatay kaydırma (`Shift + Tekerlek`: dikey kaydırma, `Ctrl + Shift + Tekerlek`: Y-ekseni yakınlaştırma, `Ctrl + Alt/Win + Tekerlek`: X-ekseni yakınlaştırma).
* **Spline Düğüm Düzenleme (6. Sekme):** `Sol Tık + Sürükle` düğümü taşır (`Ctrl + Sol Tık + Sürükle` X eksenini kilitleyerek yalnızca dikey ayar yapar), `Shift + Sol Tık` yeni düğüm ekler, `Sağ Tık` düğümü siler.

---

## Geliştirme Notu

> [!IMPORTANT]
> Bu yazılımın geliştirilmesi sürecinde **kullanıcı arayüzü tasarımı (PyQt5 / Matplotlib)**, **hata ayıklama (bug fixing)** ve **algoritma/kod optimizasyonu** aşamalarında yapay zekadan destek alınmıştır. Bilimsel yöntemlerin doğrulanması ve astrofiziksel çıktılarının yorumlanması kullanıcı sorumluluğundadır.

---

## Yol Haritası (TODO)

- [ ] Farklı tayf çözünürlükleri ($R$) ve dalga boyu bölgeleri (optik ve yakın kızılötesi) için skor ağırlıklarının kalibrasyonu
- [ ] Çok çekirdekli (`multiprocessing`) toplu sentetik ızgara tarama desteği
- [ ] Örnek test veri seti ve kararlı ilk sürümün (`v1.0.0`) yayımlanması
