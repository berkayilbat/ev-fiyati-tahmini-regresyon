# Model Karşılaştırma Sonuçları

            Model  MAE (100K $)  RMSE (100K $)  MAE ($)  RMSE ($)     R2
    Random Forest        0.3277         0.5060 32773.11  50598.60 0.8046
 Ridge Regression        0.5332         0.7456 53319.31  74555.67 0.5758
Linear Regression        0.5332         0.7456 53320.01  74558.14 0.5758

## En Etkili 5 Özellik (Random Forest)

 Sira   Ozellik                              Aciklama  Onem_Skoru  Yuzde (%)
    1    MedInc                 Medyan Gelir (MedInc)      0.5250      52.50
    2  AveOccup    Hane Başına Kişi Sayısı (AveOccup)      0.1384      13.84
    3  Latitude Enlem / Kuzey-Güney Konumu (Latitude)      0.0890       8.90
    4 Longitude Boylam / Doğu-Batı Konumu (Longitude)      0.0885       8.85
    5  HouseAge                  Bina Yaşı (HouseAge)      0.0546       5.46
