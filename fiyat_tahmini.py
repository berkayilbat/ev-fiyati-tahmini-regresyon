"""
Ev Fiyatı Tahmini (Regresyon) - California Housing
Ders: BGP 215 Bulut Bilişim ve Yapay Zeka
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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

# Sunumda canlı değişiklik yapılabilecek temel parametreler
TEST_ORANI = 0.20
RANDOM_STATE = 42
RIDGE_ALPHA = 1.0
RF_AGAC_SAYISI = 100
RF_MAX_DERINLIK = None
CIKTI_KLASORU = Path("outputs")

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


def veriyi_hazirla():
    """Veri setini yükler ve ortak eğitim/test ayrımını yapar."""
    veri = fetch_california_housing(as_frame=True)
    X, y = veri.data, veri.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_ORANI, random_state=RANDOM_STATE
    )
    return X, X_train, X_test, y_train, y_test


def modelleri_egit_ve_karsilastir(X_train, X_test, y_train, y_test):
    """3 regresyon modelini aynı veriyle eğitir ve MAE, RMSE, R² hesaplar."""
    modeller = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=RIDGE_ALPHA))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=RF_AGAC_SAYISI, max_depth=RF_MAX_DERINLIK, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    sonuclar, tahminler = [], {}
    for ad, model in modeller.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        sonuclar.append({
            "Model": ad,
            "MAE (100K $)": round(float(mae), 4),
            "RMSE (100K $)": round(float(rmse), 4),
            "MAE ($)": round(float(mae * 100_000), 2),
            "RMSE ($)": round(float(rmse * 100_000), 2),
            "R2": round(float(r2), 4),
        })
        tahminler[ad] = y_pred

    sonuc_df = pd.DataFrame(sonuclar).sort_values(["R2", "RMSE ($)"], ascending=[False, True]).reset_index(drop=True)
    return sonuc_df, modeller, tahminler


def ciktilari_kaydet(sonuc_df, en_etkili_df, y_test, en_iyi_tahmin, en_iyi_ad):
    """Tabloları (CSV/MD/JSON) ve grafikleri (PNG) outputs/ klasörüne kaydeder."""
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)

    # 1. CSV, JSON ve Markdown tabloları
    sonuc_df.to_csv(CIKTI_KLASORU / "model_karsilastirma.csv", index=False, encoding="utf-8-sig")
    en_etkili_df.to_csv(CIKTI_KLASORU / "en_etkili_5_ozellik.csv", index=False, encoding="utf-8-sig")

    ozet = {
        "en_iyi_model": en_iyi_ad,
        "model_sonuclari": sonuc_df.to_dict(orient="records"),
        "en_etkili_5_ozellik": en_etkili_df.to_dict(orient="records"),
    }
    (CIKTI_KLASORU / "model_karsilastirma.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_metni = (
        "# Model Karşılaştırma Sonuçları\n\n"
        + sonuc_df.to_string(index=False)
        + f"\n\n## En Etkili 5 Özellik ({en_iyi_ad})\n\n"
        + en_etkili_df.to_string(index=False)
        + "\n"
    )
    (CIKTI_KLASORU / "model_karsilastirma.md").write_text(md_metni, encoding="utf-8")

    # 2. Grafik 1: Gerçek vs. Tahmin Dağılım Grafiği
    plt.figure(figsize=(8, 6), dpi=150)
    plt.scatter(y_test * 100, en_iyi_tahmin * 100, alpha=0.35, s=18, color="#2563EB", label="Test Örnekleri")
    sinir = [float(y_test.min() * 100), float(y_test.max() * 100)]
    plt.plot(sinir, sinir, "r--", linewidth=2, label="Mükemmel Tahmin (y = x)")
    plt.title(f"Gerçek vs. Tahmin Edilen Ev Fiyatları ({en_iyi_ad})", fontweight="bold")
    plt.xlabel("Gerçek Fiyat (Bin ABD Doları)")
    plt.ylabel("Tahmin Edilen Fiyat (Bin ABD Doları)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CIKTI_KLASORU / "gercek_tahmin_grafigi.png", dpi=150)
    plt.close()

    # 3. Grafik 2: En Etkili 5 Özellik
    sirali = en_etkili_df.iloc[::-1]
    plt.figure(figsize=(9, 5), dpi=150)
    plt.barh(sirali["Aciklama"], sirali["Yuzde (%)"], color="#2563EB", height=0.6)
    plt.title(f"Ev Fiyatını Etkileyen En Önemli 5 Özellik ({en_iyi_ad})", fontweight="bold")
    plt.xlabel("Modeldeki Etki Payı (%)")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(CIKTI_KLASORU / "en_etkili_5_ozellik.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Grafik 3: Modellerin Metrik Karşılaştırması
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    x = np.arange(len(sonuc_df))
    axes[0].bar(x - 0.18, sonuc_df["MAE ($)"] / 1000, 0.35, label="MAE", color="#3B82F6")
    axes[0].bar(x + 0.18, sonuc_df["RMSE ($)"] / 1000, 0.35, label="RMSE", color="#F59E0B")
    axes[0].set_title("Hata Metrikleri - Bin $ (Düşük Daha İyi)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sonuc_df["Model"], rotation=12)
    axes[0].legend()
    axes[1].bar(sonuc_df["Model"], sonuc_df["R2"], color=["#10B981", "#64748B", "#64748B"], width=0.5)
    axes[1].set_title("R² Skoru (Yüksek Daha İyi)", fontweight="bold")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=12)
    plt.tight_layout()
    fig.savefig(CIKTI_KLASORU / "model_metrik_karsilastirma.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    X, X_train, X_test, y_train, y_test = veriyi_hazirla()
    print(f"Veri: {len(X):,} kayıt, {X.shape[1]} özellik | Eğitim: {len(X_train):,} | Test: {len(X_test):,}")

    sonuc_df, modeller, tahminler = modelleri_egit_ve_karsilastir(X_train, X_test, y_train, y_test)
    print("\n--- MODEL KARŞILAŞTIRMA TABLOSU ---")
    print(sonuc_df.to_string(index=False))

    en_iyi_ad = sonuc_df.iloc[0]["Model"]
    en_iyi_model = modeller[en_iyi_ad]
    onem = (
        en_iyi_model.feature_importances_
        if hasattr(en_iyi_model, "feature_importances_")
        else np.abs(en_iyi_model.named_steps["model"].coef_)
    )
    onem = onem / onem.sum()

    en_etkili_df = pd.DataFrame({
        "Ozellik": X.columns,
        "Aciklama": [OZELLIK_ACIKLAMALARI[c] for c in X.columns],
        "Onem_Skoru": np.round(onem, 4),
        "Yuzde (%)": np.round(onem * 100, 2),
    }).sort_values("Onem_Skoru", ascending=False).head(5).reset_index(drop=True)
    en_etkili_df.insert(0, "Sira", range(1, 6))

    print(f"\n--- EN ETKİLİ 5 ÖZELLİK ({en_iyi_ad}) ---")
    print(en_etkili_df.to_string(index=False))

    ciktilari_kaydet(sonuc_df, en_etkili_df, y_test, tahminler[en_iyi_ad], en_iyi_ad)
    print(f"\nÇıktılar '{CIKTI_KLASORU}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
