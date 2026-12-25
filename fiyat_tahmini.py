"""
Ev Fiyatı Tahmini (Regresyon) - California Housing Veri Seti
============================================================
Ders: BGP 215 Bulut Bilişim ve Yapay Zeka

Bu program; California Housing veri seti üzerinde Linear Regression,
Ridge Regression ve Random Forest Regressor modellerini aynı eğitim/test
ayrımıyla karşılaştırır, MAE / RMSE / R² metriklerini hesaplar,
en etkili 5 özelliği belirler ve tüm sonuçları `outputs/` klasörüne kaydeder.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Ekransız ortamda da grafikleri sorunsuz kaydetmek için
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Proje Parametreleri (Sunumda canlı değişiklik yapmak için tek merkezde)
# ---------------------------------------------------------------------------
TEST_ORANI = 0.20          # Verinin %20'si test, %80'i eğitim için ayrılır
RANDOM_STATE = 42          # Her çalıştırmada aynı bölünmeyi garantiler
RIDGE_ALPHA = 1.0          # Ridge L2 düzenlileştirme (ceza) katsayısı
RF_AGAC_SAYISI = 100       # Random Forest içindeki karar ağacı sayısı
RF_MAX_DERINLIK = None     # Ağaç derinliği sınırı (None = sınırsız)
CIKTI_KLASORU = Path("outputs")

# Özellik adlarının Türkçe açıklamaları (grafik ve tablolarda okunabilirlik için)
OZELLIK_ACIKLAMALARI = {
    "MedInc": "Medyan Gelir (MedInc)",
    "HouseAge": "Bina Yaşı (HouseAge)",
    "AveRooms": "Ortalama Oda Sayısı (AveRooms)",
    "AveBedrms": "Ortalama Yatak Odası (AveBedrms)",
    "Population": "Bölge Nüfusu (Population)",
    "AveOccup": "Hane Başına Kişi Sayısı (AveOccup)",
    "Latitude": "Enlem / Kuzey-Güney Konumu (Latitude)",
    "Longitude": "Boylam / Doğu-Batı Konumu (Longitude)",
}


def veriyi_yukle_ve_ayir(test_orani=TEST_ORANI, random_state=RANDOM_STATE):
    """
    California Housing veri setini yükler, temel veri özetini çıkarır
    ve tüm modellerin kullanacağı ortak eğitim/test ayrımını döndürür.
    """
    veri = fetch_california_housing(as_frame=True)
    X = veri.data
    y = veri.target  # Hedef değişken: Medyan ev değeri (100.000 ABD doları biriminde)

    veri_ozeti = {
        "toplam_ornek": int(X.shape[0]),
        "ozellik_sayisi": int(X.shape[1]),
        "eksik_deger_sayisi": int(X.isna().sum().sum() + y.isna().sum()),
        "ozellik_adlari": list(X.columns),
        "hedef_ortalama_100k": round(float(y.mean()), 4),
        "hedef_min_100k": round(float(y.min()), 4),
        "hedef_max_100k": round(float(y.max()), 4),
    }

    # Aynı train/test ayrımını sabitlemek için random_state kullanılır
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_orani, random_state=random_state
    )

    veri_ozeti["egitim_ornek"] = int(X_train.shape[0])
    veri_ozeti["test_ornek"] = int(X_test.shape[0])
    veri_ozeti["test_orani"] = float(test_orani)

    return X_train, X_test, y_train, y_test, veri_ozeti


def modelleri_olustur(
    ridge_alpha=RIDGE_ALPHA,
    rf_agac_sayisi=RF_AGAC_SAYISI,
    rf_max_derinlik=RF_MAX_DERINLIK,
    random_state=RANDOM_STATE,
):
    """
    Karşılaştırılacak 3 regresyon modelini sözlük yapısında oluşturur.
    Doğrusal modeller (Linear, Ridge) ölçek duyarlı olduğu için StandardScaler
    ile Pipeline içinde kurulur; Random Forest ağaç tabanlı olduğu için ölçekleme gerekmez.
    """
    modeller = {
        "Linear Regression": Pipeline([
            ("olcekleme", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("olcekleme", StandardScaler()),
            ("model", Ridge(alpha=ridge_alpha)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=rf_agac_sayisi,
            max_depth=rf_max_derinlik,
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    return modeller


def modelleri_egit_ve_degerlendir(modeller, X_train, X_test, y_train, y_test):
    """
    Tüm modelleri aynı eğitim setiyle eğitir, aynı test setinde değerlendirir.
    Her model için MAE, RMSE ve R² metriklerini hesaplayıp tablo olarak döndürür.
    """
    sonuclar = []
    tahminler = {}
    egitilmis_modeller = {}

    for model_adi, model in modeller.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        sonuclar.append({
            "Model": model_adi,
            "MAE (100K $)": round(float(mae), 4),
            "RMSE (100K $)": round(float(rmse), 4),
            "MAE ($)": round(float(mae * 100_000), 2),
            "RMSE ($)": round(float(rmse * 100_000), 2),
            "R2": round(float(r2), 4),
        })
        tahminler[model_adi] = y_pred
        egitilmis_modeller[model_adi] = model

    sonuc_df = (
        pd.DataFrame(sonuclar)
        .sort_values(by=["R2", "RMSE ($)"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return sonuc_df, tahminler, egitilmis_modeller


def en_etkili_ozellikleri_bul(model, ozellik_adlari, ilk_n=5):
    """
    Modelin özellik önem skorlarını (feature_importances_ veya doğrusal katsayı)
    çıkararak fiyatı en çok etkileyen ilk N özelliği sıralı tablo olarak döndürür.
    """
    if hasattr(model, "feature_importances_"):
        onem_degerleri = model.feature_importances_
    elif hasattr(model, "named_steps") and hasattr(model.named_steps["model"], "coef_"):
        mutlak_katsayilar = np.abs(model.named_steps["model"].coef_)
        onem_degerleri = mutlak_katsayilar / mutlak_katsayilar.sum()
    else:
        raise ValueError("Model özellik önem skorlarını desteklemiyor.")

    ozellik_df = pd.DataFrame({
        "Ozellik": ozellik_adlari,
        "Aciklama": [OZELLIK_ACIKLAMALARI.get(ad, ad) for ad in ozellik_adlari],
        "Onem_Skoru": [round(float(deger), 4) for deger in onem_degerleri],
        "Yuzde (%)": [round(float(deger * 100), 2) for deger in onem_degerleri],
    })

    en_etkili_df = (
        ozellik_df.sort_values(by="Onem_Skoru", ascending=False)
        .head(ilk_n)
        .reset_index(drop=True)
    )
    en_etkili_df.insert(0, "Sira", range(1, len(en_etkili_df) + 1))
    return en_etkili_df


def grafikleri_ve_ciktilari_kaydet(
    sonuc_df,
    en_etkili_df,
    y_test,
    en_iyi_model_adi,
    en_iyi_tahmin,
    veri_ozeti,
    cikti_klasoru=CIKTI_KLASORU,
):
    """
    Metrik tablolarını (CSV, Markdown, JSON) ve görsel grafikleri (PNG)
    belirtilen çıktı klasörüne kaydeder.
    """
    cikti_klasoru.mkdir(parents=True, exist_ok=True)

    # 1) Karşılaştırma tablosunu CSV olarak kaydet
    sonuc_df.to_csv(cikti_klasoru / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")

    # 2) En etkili 5 özelliği CSV olarak kaydet
    en_etkili_df.to_csv(cikti_klasoru / "en_etkili_5_ozellik.csv", index=False, encoding="utf-8-sig")

    # 3) Markdown özet tablosu kaydet
    md_satirlari = [
        "# Model Karşılaştırma ve Özellik Önemi Sonuçları",
        "",
        "## Model Performans Tablosu",
        "",
        "| Model | MAE (100K $) | RMSE (100K $) | MAE ($) | RMSE ($) | R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, satir in sonuc_df.iterrows():
        md_satirlari.append(
            f"| {satir['Model']} | {satir['MAE (100K $)']:.4f} | {satir['RMSE (100K $)']:.4f} | "
            f"${satir['MAE ($)']:,.0f} | ${satir['RMSE ($)']:,.0f} | {satir['R2']:.4f} |"
        )
    md_satirlari.extend([
        "",
        f"## En Etkili 5 Özellik ({en_iyi_model_adi})",
        "",
        "| Sıra | Özellik | Açıklama | Önem Skoru | Pay (%) |",
        "|---:|---|---|---:|---:|",
    ])
    for _, satir in en_etkili_df.iterrows():
        md_satirlari.append(
            f"| {satir['Sira']} | `{satir['Ozellik']}` | {satir['Aciklama']} | "
            f"{satir['Onem_Skoru']:.4f} | %{satir['Yuzde (%)']:.2f} |"
        )
    (cikti_klasoru / "model_karsilastirma.md").write_text(
        "\n".join(md_satirlari) + "\n", encoding="utf-8"
    )

    # 4) JSON formatında yapılandırılmış özet kaydet
    ozet_json = {
        "veri_seti": "California Housing (scikit-learn)",
        "parametreler": {
            "test_orani": TEST_ORANI,
            "random_state": RANDOM_STATE,
            "ridge_alpha": RIDGE_ALPHA,
            "rf_agac_sayisi": RF_AGAC_SAYISI,
            "rf_max_derinlik": RF_MAX_DERINLIK,
        },
        "veri_ozeti": veri_ozeti,
        "en_iyi_model": en_iyi_model_adi,
        "model_sonuclari": sonuc_df.to_dict(orient="records"),
        "en_etkili_5_ozellik": en_etkili_df.to_dict(orient="records"),
    }
    (cikti_klasoru / "model_karsilastirma.json").write_text(
        json.dumps(ozet_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 5) Grafik 1: Gerçek vs. Tahmin Dağılım Grafiği (En İyi Model)
    en_iyi_satir = sonuc_df.iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
    ax.scatter(
        y_test * 100,
        en_iyi_tahmin * 100,
        alpha=0.35,
        s=18,
        color="#2563EB",
        edgecolors="none",
        label="Test Örnekleri",
    )
    min_val = min(float(y_test.min()), float(en_iyi_tahmin.min())) * 100
    max_val = max(float(y_test.max()), float(en_iyi_tahmin.max())) * 100
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="#DC2626",
        linestyle="--",
        linewidth=2,
        label="Mükemmel Tahmin Çizgisi (y = x)",
    )
    ax.set_title(
        f"Gerçek vs. Tahmin Edilen Ev Fiyatları ({en_iyi_model_adi})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Gerçek Fiyat (Bin ABD Doları)", fontsize=11)
    ax.set_ylabel("Tahmin Edilen Fiyat (Bin ABD Doları)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True)

    bilgi_kutusu = (
        f"R² = {en_iyi_satir['R2']:.4f}\n"
        f"MAE = ${en_iyi_satir['MAE ($)']:,.0f}\n"
        f"RMSE = ${en_iyi_satir['RMSE ($)']:,.0f}"
    )
    ax.text(
        0.97,
        0.05,
        bilgi_kutusu,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    plt.tight_layout()
    fig.savefig(cikti_klasoru / "gercek_tahmin_grafigi.png", dpi=150)
    plt.close(fig)

    # 6) Grafik 2: En Etkili 5 Özellik Çubuk Grafiği
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    sirali = en_etkili_df.iloc[::-1]  # En önemli özellik en üstte görünsün
    renkler = ["#93C5FD", "#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8"]
    cubuklar = ax.barh(sirali["Aciklama"], sirali["Yuzde (%)"], color=renkler, height=0.6)
    ax.set_title(
        f"Ev Fiyatını Etkileyen En Önemli 5 Özellik ({en_iyi_model_adi})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Modeldeki Etki Payı (%)", fontsize=11)
    ax.set_xlim(0, max(sirali["Yuzde (%)"]) * 1.18)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    for cubuk in cubuklar:
        genislik = cubuk.get_width()
        ax.text(
            genislik + 0.8,
            cubuk.get_y() + cubuk.get_height() / 2,
            f"%{genislik:.2f}",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#1E293B",
        )
    plt.tight_layout()
    fig.savefig(cikti_klasoru / "en_etkili_5_ozellik.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7) Grafik 3: Modellerin MAE, RMSE ve R² Karşılaştırması
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=150)

    # Sol panel: MAE ve RMSE (Bin Dolar cinsinden)
    x = np.arange(len(sonuc_df))
    genislik = 0.35
    axes[0].bar(x - genislik / 2, sonuc_df["MAE ($)"] / 1000, genislik, label="MAE", color="#3B82F6")
    axes[0].bar(x + genislik / 2, sonuc_df["RMSE ($)"] / 1000, genislik, label="RMSE", color="#F59E0B")
    axes[0].set_title("Hata Metrikleri (Düşük Daha İyi)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Hata (Bin ABD Doları)", fontsize=10.5)
    axes[0].set_ylim(0, max(sonuc_df["RMSE ($)"] / 1000) * 1.18)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sonuc_df["Model"], rotation=12, ha="right")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.6)
    axes[0].legend()
    for i, satir in sonuc_df.iterrows():
        axes[0].text(i - genislik / 2, satir["MAE ($)"] / 1000 + 1.5, f"{satir['MAE ($)'] / 1000:.1f}K", ha="center", fontsize=8.5)
        axes[0].text(i + genislik / 2, satir["RMSE ($)"] / 1000 + 1.5, f"{satir['RMSE ($)'] / 1000:.1f}K", ha="center", fontsize=8.5)

    # Sağ panel: R² Skoru
    r2_renkleri = ["#10B981" if i == 0 else "#64748B" for i in range(len(sonuc_df))]
    axes[1].bar(sonuc_df["Model"], sonuc_df["R2"], color=r2_renkleri, width=0.5)
    axes[1].set_title("R² Belirlilik Katsayısı (Yüksek Daha İyi)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("R² Skoru", fontsize=10.5)
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)
    for i, satir in sonuc_df.iterrows():
        axes[1].text(i, satir["R2"] + 0.02, f"{satir['R2']:.4f}", ha="center", fontsize=9.5, fontweight="bold")

    plt.suptitle("Regresyon Modellerinin Performans Karşılaştırması", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(cikti_klasoru / "model_metrik_karsilastirma.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 68)
    print("EV FİYATI TAHMİNİ (REGRESYON) - CALIFORNIA HOUSING")
    print("=" * 68)

    # 1. Veriyi yükle ve ortak train/test ayrımını yap
    X_train, X_test, y_train, y_test, veri_ozeti = veriyi_yukle_ve_ayir()
    print(
        f"Veri Seti Yüklendi: {veri_ozeti['toplam_ornek']:,} örnek, "
        f"{veri_ozeti['ozellik_sayisi']} özellik | Eksik değer: {veri_ozeti['eksik_deger_sayisi']}"
    )
    print(
        f"Eğitim/Test Ayrımı: {veri_ozeti['egitim_ornek']:,} eğitim (%{(1 - TEST_ORANI) * 100:.0f}) / "
        f"{veri_ozeti['test_ornek']:,} test (%{TEST_ORANI * 100:.0f})"
    )

    # 2. Modelleri oluştur, eğit ve değerlendir
    modeller = modelleri_olustur()
    sonuc_df, tahminler, egitilmis_modeller = modelleri_egit_ve_degerlendir(
        modeller, X_train, X_test, y_train, y_test
    )

    print("\n--- MODEL KARŞILAŞTIRMA TABLOSU ---")
    print(sonuc_df.to_string(index=False))

    # 3. En iyi modeli seç ve en etkili 5 özelliği çıkar
    en_iyi_model_adi = sonuc_df.iloc[0]["Model"]
    en_iyi_model = egitilmis_modeller[en_iyi_model_adi]
    en_etkili_df = en_etkili_ozellikleri_bul(en_iyi_model, veri_ozeti["ozellik_adlari"], ilk_n=5)

    print(f"\nEn İyi Model: {en_iyi_model_adi} (R² = {sonuc_df.iloc[0]['R2']:.4f})")
    print("\n--- EN ETKİLİ 5 ÖZELLİK ---")
    print(en_etkili_df.to_string(index=False))

    # 4. Çıktı dosyalarını ve grafikleri kaydet
    grafikleri_ve_ciktilari_kaydet(
        sonuc_df=sonuc_df,
        en_etkili_df=en_etkili_df,
        y_test=y_test,
        en_iyi_model_adi=en_iyi_model_adi,
        en_iyi_tahmin=tahminler[en_iyi_model_adi],
        veri_ozeti=veri_ozeti,
    )
    print(f"\nTüm tablolar ve grafikler '{CIKTI_KLASORU}/' klasörüne başarıyla kaydedildi.")


if __name__ == "__main__":
    main()
