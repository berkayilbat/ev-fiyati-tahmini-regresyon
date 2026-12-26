# Ev Fiyatı Tahmini (Regresyon) — California Housing

**Ders:** BGP 215 Bulut Bilişim ve Yapay Zekâ  
**Konu:** 2) Python ile Veri Hazırlama ve Makine Öğrenmesi Modelleri — Fiyat Tahmini (Regresyon)

## 1. Problem Tanımı

Gayrimenkul piyasasında bir konutun adil piyasa değerini doğru tahmin etmek hem alıcılar hem de emlak danışmanları için kritik bir karar problemidir. Bu projede, Kaliforniya eyaletindeki nüfus sayım bölgelerine ait demografik ve coğrafi özellikler kullanılarak medyan ev fiyatını tahmin eden üç farklı regresyon modeli (**Linear Regression**, **Ridge Regression** ve **Random Forest Regressor**) aynı eğitim/test ayrımı altında karşılaştırılmaktadır.

Amaç yalnızca en düşük hataya sahip modeli bulmak değil, aynı zamanda **MAE**, **RMSE** ve **R²** metriklerini birlikte değerlendirerek hangi modelin *neden* daha başarılı olduğunu açıklamak ve ev fiyatını en çok etkileyen **ilk 5 özelliği** ortaya koymaktır.

---

## 2. Veri Kaynağı ve Özellikler

* **Veri Seti:** California Housing Dataset (`scikit-learn`)
* **Resmi Kaynak Bağlantısı:** [scikit-learn California Housing Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
* **Orijinal Akademik Kaynak:** Pace, R. Kelley ve Ronald Barry (1997), *"Sparse Spatial Autoregressions"*, Statistics and Probability Letters — StatLib Arşivi
* **Erişim Tarihi:** 25 Aralık 2026
* **Veri Boyutu:** 20.640 gözlem (bölge), 8 sayısal özellik, 0 eksik değer.
* **Hedef Değişken (`MedHouseVal`):** Bölgedeki medyan ev fiyatı (**100.000 ABD Doları** biriminde; örneğin `2.07` değeri `$207.000` anlamına gelir).

> **Gizlilik ve Lisans Notu:** Veri seti kamuya açık, anonim bölge istatistiklerinden oluşur; gerçek kişi verisi veya API anahtarı içermez.

---

## 3. Proje Akış Şeması

![Proje Akış Şeması](docs/akis_semasi.png)

---

## 4. Kurulum ve Çalıştırma Adımları

### Yerel Bilgisayarda Çalıştırma (`.py`)

1. Depoyu bilgisayarınıza indirin ve proje klasörüne girin:
   ```bash
   git clone https://github.com/berkayilbat/ev-fiyati-tahmini-regresyon.git
   cd ev-fiyati-tahmini-regresyon
   ```
2. Gerekli kütüphaneleri kurun:
   ```bash
   pip install -r requirements.txt
   ```
3. Ana Python betiğini çalıştırın:
   ```bash
   python fiyat_tahmini.py
   ```
4. Tüm tablo ve grafik çıktıları otomatik olarak `outputs/` klasörüne kaydedilir.

### Google Colab / Jupyter Notebook Üzerinde Çalıştırma (`.ipynb`)

1. `fiyat_tahmini.ipynb` dosyasını Google Colab veya Jupyter Notebook ile açın.
2. Menüden **Tümünü Çalıştır (Run All)** seçeneğini çalıştırın. Gerekli kütüphaneler (`numpy`, `pandas`, `scikit-learn`, `matplotlib`) Colab ortamında hazır olarak kurulu gelir.

---

## 5. Model Karşılaştırma Sonuçları

Tüm modeller aynı **%80 eğitim (16.512 kayıt) / %20 test (4.128 kayıt)** ayrımı (`random_state=42`) ile eğitilmiş ve değerlendirilmiştir.

| Model | MAE (100K $) | RMSE (100K $) | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.3277** | **0.5060** | **$32,773** | **$50,599** | **0.8046** |
| Ridge Regression | 0.5332 | 0.7456 | $53,319 | $74,556 | 0.5758 |
| Linear Regression | 0.5332 | 0.7456 | $53,320 | $74,558 | 0.5758 |

![Model Performans Karşılaştırması](outputs/model_metrik_karsilastirma.png)

### Hangi Model Neden Daha İyi?

* **Random Forest Regressor** açık ara en iyi performansı göstermiştir (**R² = 0.8046**, **MAE = $32.773**, **RMSE = $50.599**). Ev fiyatlarındaki değişkenliğin **%80,46**'sını açıklayabilmektedir.
* **Linear Regression** ve **Ridge Regression** yaklaşık **R² = 0.5758** ve **MAE ≈ $53.320** ile çok daha yüksek hata üretmiştir. Bunun temel sebebi; ev fiyatları ile konum (`Latitude`, `Longitude`), hane yoğunluğu (`AveOccup`) ve gelir (`MedInc`) arasındaki ilişkilerin **doğrusal olmamasıdır**. Örneğin kıyıya yakın bölgelerde fiyatlar ani sıçramalar yapar; doğrusal modeller tek bir düzlem uydurmaya çalıştığı için bu bölgesel etkileşimleri yakalayamaz.
* **Random Forest**, çok sayıda karar ağacının (`n_estimators=100`) ortalamasını alarak hem doğrusal olmayan sınırları hem de özellikler arası etkileşimleri (örneğin *enlem + boylam birlikte* değerlendirildiğinde ortaya çıkan şehir/sahil etkisi) öğrenebildiği için ortalama hatayı yaklaşık **$20.500** düşürmüştür.
* Ridge ile Linear Regression sonuçlarının birbirine çok yakın olması, 16.512 eğitim örneğine karşılık yalnızca 8 özellik bulunmasından dolayı doğrusal modelde yüksek bir aşırı öğrenme (overfitting) yaşanmamasından kaynaklanır; dolayısıyla `alpha=1.0` L2 cezası katsayıları yalnızca çok hafif yumuşatmıştır.

---

## 6. Gerçek vs. Tahmin Dağılım Grafiği

![Gerçek vs Tahmin Grafiği](outputs/gercek_tahmin_grafigi.png)

Noktaların büyük çoğunluğu kırmızı kesikli `y = x` mükemmel tahmin doğrusu etrafında yoğunlaşmaktadır. Ancak sağ kenarda `$500.000` hizasında belirgin bir dikey yığılma görülmektedir; bunun nedeni veri setindeki `$500.001` tavan fiyat kırpılmasıdır.

---

## 7. En Etkili 5 Özellik

En iyi performansı veren **Random Forest** modelinin özellik önem skorlarına (`feature_importances_`) göre ev fiyatını en çok etkileyen 5 değişken şunlardır:

| Sıra | Özellik | Açıklama | Önem Skoru | Etki Payı (%) |
|---:|---|---|---:|---:|
| 1 | `MedInc` | Medyan Gelir | 0.5250 | %52.50 |
| 2 | `AveOccup` | Hane Başına Kişi Sayısı | 0.1384 | %13.84 |
| 3 | `Latitude` | Enlem (Kuzey-Güney Konumu) | 0.0890 | %8.90 |
| 4 | `Longitude` | Boylam (Doğu-Batı Konumu) | 0.0885 | %8.85 |
| 5 | `HouseAge` | Bina Yaşı | 0.0546 | %5.46 |

![En Etkili 5 Özellik](outputs/en_etkili_5_ozellik.png)

Bu beş özellik tek başına modelin karar gücünün **%89,55**'ini oluşturmaktadır. Özellikle bölgenin **medyan gelir düzeyi (`MedInc`)**, ev fiyatını belirleyen baskın faktördür (%52,50). Enlem ve boylamın toplam payı ise (%17,75) emlak sektöründeki *"konum, konum, konum"* ilkesini sayısal olarak doğrulamaktadır.

---

## 8. Bu Tahmin Bir Emlak Şirketinde Nasıl Kullanılırdı?

Bir emlak şirketi bu regresyon modelini **otomatik ön değerleme (Automated Valuation Model - AVM)** destek aracı olarak iş süreçlerine entegre edebilir. Portföye yeni bir mülk eklendiğinde veya bir müşteri evini satmak istediğinde danışmanlar; bölgenin gelir düzeyi, coğrafi konumu (enlem-boylam), bina yaşı ve hane yoğunluğu gibi bilgileri sisteme girerek saniyeler içinde objektif bir referans fiyat aralığı elde edebilir. Bu yaklaşım; piyasanın gerçekçi olmayan şekilde üzerinde fiyatlanmış ve uzun süre satılamayacak ilanları önceden fark etmeyi, değerinin altında listelenmiş yatırım fırsatlarını hızla tespit etmeyi ve müşterilere kişisel tahmine değil veriye dayalı şeffaf fiyat raporları sunmayı sağlar. Model resmi ekspertiz raporunun yerini tutmaz; ancak ortalama `$32.773` hata payıyla (`R² = 0.8046`) ön fiyatlama aşamasında hız, tutarlılık ve müşteri güveni kazandırır.

---

## 9. Sınırlılıklar

1. **Verinin Tarihsel Eskiliği (1990 Sayımı):** California Housing veri seti 1990 ABD Nüfus Sayımı verilerine dayanmaktadır. Günümüz enflasyonu, kredi faiz oranları ve güncel konut piyasası dinamikleri modelde yer almadığı için bugünkü gerçek fiyatlar için doğrudan kullanılamaz; güncel verilerle yeniden eğitilmesi gerekir.
2. **Üst Fiyat Kırpılması (Tavan Sınırı / Censoring):** Veri setinde `$500.001` üzerindeki tüm ev değerleri `5.00001` (`$500.001`) değerinde sınırlandırılmıştır. `gercek_tahmin_grafigi.png` grafiğinin sağ kenarındaki dikey yığılma bu durumu açıkça göstermekte ve lüks konut segmentinde tahmin doğruluğunu düşürmektedir.
3. **Bölge Ortalaması Olması (Mikro Konut Özelliklerinin Eksikliği):** Veri bireysel dairelere değil nüfus sayım bloklarına ait ortalamalara dayanmaktadır. Metrekare, cephe, kat durumu, otopark, asansör, yenilenme durumu veya manzara gibi tekil bir evin fiyatını doğrudan değiştiren özellikler veri setinde bulunmamaktadır.
4. **Tek Train/Test Ayrımı ve Varsayılan Hiperparametreler:** Modeller tek bir `%80/%20` ayrımı ve temel hiperparametrelerle değerlendirilmiştir. K-Katlı Çapraz Doğrulama (Cross-Validation) ve hiperparametre optimizasyonu (`GridSearchCV`) uygulanarak daha da kararlı genelleme performansı elde edilebilir.

---

## 10. Klasör Yapısı

```text
├── fiyat_tahmini.py                  # Çalışan ana Python betiği (LMS teslimi için)
├── fiyat_tahmini.ipynb               # Google Colab / Jupyter Notebook sürümü
├── requirements.txt                  # Gerekli Python paketleri
├── README.md                         # Proje dokümantasyonu ve analiz sonuçları
├── NOTLAR.md                         # Geliştirme günlüğü (ne denedim, ne yanlış gitti, nasıl düzelttim)
├── .gitignore                        # Git hariç tutma kuralları
├── docs/
│   ├── akis_semasi.png               # Proje akış şeması görseli
│   └── Proje_Raporu.pdf              # Bilgisayarda hazırlanmış proje raporu
└── outputs/
    ├── model_karsilastirma.csv       # Model metrikleri (CSV)
    ├── model_karsilastirma.md        # Model metrikleri ve özellikler (Markdown)
    ├── model_karsilastirma.json      # Yapılandırılmış proje özeti (JSON)
    ├── en_etkili_5_ozellik.csv       # En etkili 5 özellik tablosu (CSV)
    ├── gercek_tahmin_grafigi.png     # Gerçek vs. Tahmin dağılım grafiği
    ├── en_etkili_5_ozellik.png       # En etkili 5 özellik grafiği
    └── model_metrik_karsilastirma.png # Modellerin MAE, RMSE ve R² karşılaştırması
```
