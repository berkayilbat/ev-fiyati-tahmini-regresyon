# Geliştirme Notları (NOTLAR.md)

Bu dosya; proje geliştirme sürecinde denenen yaklaşımları, karşılaşılan sorunları ve uygulanan çözümleri özetlemektedir.

1. **Doğrusal Modellerde Ölçekleme İhtiyacı:** İlk aşamada `LinearRegression` ve `Ridge` modellerini ham verilerle doğrudan eğitmeyi denedim; ancak `Population` (binlerle ifade edilen nüfus) ile `MedInc` (tek haneli medyan gelir) sütunlarının çok farklı sayısal aralıklarda olması Ridge'in L2 ceza terimini özellikler arasında dengesiz etkiliyordu. Bu sorunu çözmek için doğrusal modelleri `scikit-learn` `Pipeline` içinde `StandardScaler` ile birleştirerek veri sızıntısı (data leakage) olmadan yalnızca eğitim setine göre ölçekledim.

2. **Hedef Değişken Biriminin Yorumlanması:** İlk çalıştırmada `MAE = 0.3277` gibi küçük sayılar çıktı ve bu değerin gerçek hayatta kaç dolara karşılık geldiği tablodan ilk bakışta anlaşılmıyordu. Veri setinin belgesini inceleyince hedef değişkenin (`MedHouseVal`) 100.000 ABD Doları biriminde tutulduğunu doğruladım ve karşılaştırma tablosuna hem orijinal `100K $` hem de anlaşılır `$` (ör. `$32.773`) sütunlarını ekleyerek raporun okunabilirliğini artırdım.

3. **Ridge ve Linear Regression Sonuçlarının Eşit Görünmesi:** İki doğrusal modelin R² değeri 4 ondalık basamakta aynı (`0.5758`) çıktığı için ilk tablo sıralamasında yalnızca `R2` sütununa göre sıralama yapmak tutarsız bir görünüm oluşturdu. Sıralama ölçütünü `["R2", "RMSE ($)"]` şeklinde iki kademeli hâle getirdim ve iki modelin neden bu kadar yakın sonuç verdiğini (örnek sayısının özellik sayısına göre çok yüksek olması nedeniyle düşük aşırı öğrenme) dokümantasyona ekledim.

4. **Grafik Başlık ve Etiket Taşmalarının Düzeltilmesi:** İlk ürettiğim `en_etkili_5_ozellik.png` grafiğinde başlığın sağ ucu çerçeveye çok yaklaştı, `model_metrik_karsilastirma.png` grafiğinde ise `74.6K` çubuk etiketi üst sınıra değiyordu. Figür boyutlarını genişletip `ylim` üst boşluğunu artırdım ve tüm kayıt komutlarına `bbox_inches="tight"` ekleyerek görselleri temiz hâle getirdim.

5. **Gerçek vs. Tahmin Grafiğindeki Dikey Yığılmanın İncelenmesi:** `gercek_tahmin_grafigi.png` çıktısını kontrol ettiğimde gerçek fiyat ekseninde tam `$500.000` noktasında dikey bir nokta birikmesi fark ettim. İlk başta kodda bir kırpma hatası yaptığımı düşündüm; ancak hedef değişkenin maksimum değerini (`5.00001`) kontrol edince bunun California Housing veri setinin kendisindeki üst fiyat kırpılmasından (censoring) kaynaklandığını anladım ve bu bulguyu projenin önemli sınırlılıklarından biri olarak rapora dahil ettim.

6. **Tekrarlanabilirlik ve Çalışma Hızı:** `RandomForestRegressor` modelini ilk başta `random_state` ve `n_jobs` vermeden çalıştırdığımda her seferinde metrikler hafifçe değişiyor ve eğitim birkaç saniye daha uzun sürüyordu. Tüm rastgelelik içeren adımlara `RANDOM_STATE = 42` sabiti ve Random Forest modeline `n_jobs=-1` parametresi ekleyerek hem hızlı hem de her çalıştırmada birebir aynı sonuçları üreten kararlı bir yapı kurdum.
