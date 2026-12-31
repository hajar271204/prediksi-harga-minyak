"""
Training dan evaluasi 4 model Linear Regression untuk proyek UAS
Analisis & Prediksi Harga Minyak Mentah 2026 (ICP & Dated Brent).

Model (split 80:20 kronologis, tanpa shuffle):
  a. ICP ~ Dated_Brent (bulanan)
  b. ICP ~ EIA_Brent_Avg + EIA_WTI_Avg (bulanan)
  c. Dated_Brent ~ EIA_Brent_Avg (bulanan)
  d. Brent_t ~ Brent_t-1 + WTI_t (harian)

Output:
  - data_minyak.csv
  - model_minyak_lr.joblib
"""

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
EXCEL_FILE = BASE_DIR / "Ringkasan_Bulanan_Minyak_2026.xlsx"
CSV_OUTPUT = BASE_DIR / "data_minyak.csv"
MODEL_OUTPUT = BASE_DIR / "model_minyak_lr.joblib"

TRAIN_RATIO = 0.80


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Hitung MAE, RMSE, R², dan MAPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
    }


def load_monthly_data(excel_path: Path) -> pd.DataFrame:
    """Baca sheet Ringkasan_2026 (baris 8 ke bawah, kolom B:J) dan bersihkan."""
    df = pd.read_excel(
        excel_path,
        sheet_name="Ringkasan_2026",
        header=7,
        usecols="B:J",
        engine="openpyxl",
    )
    df.columns = [
        "No",
        "Bulan",
        "No_Kepmen",
        "Dated_Brent",
        "ICP",
        "Selisih",
        "EIA_Brent_Avg",
        "EIA_WTI_Avg",
        "Hari_Data_EIA",
    ]

    # Ambil hanya baris bulan (No berupa angka 1..12), buang baris ringkasan/catatan
    df["No"] = pd.to_numeric(df["No"], errors="coerce")
    df = df.dropna(subset=["No"]).copy()
    df["No"] = df["No"].astype(int)
    df = df.sort_values("No").reset_index(drop=True)

    df["Bulan"] = df["Bulan"].astype(str).str.strip()
    df["No_Kepmen"] = df["No_Kepmen"].fillna("-").astype(str).str.strip()

    num_cols = ["Dated_Brent", "ICP", "Selisih", "EIA_Brent_Avg", "EIA_WTI_Avg"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Hitung ulang Selisih (ICP - Dated_Brent) jika cache rumus Excel kosong
    computed_selisih = (df["ICP"] - df["Dated_Brent"]).round(2)
    df["Selisih"] = df["Selisih"].fillna(computed_selisih)

    df["Hari_Data_EIA"] = pd.to_numeric(df["Hari_Data_EIA"], errors="coerce").astype("Int64")
    return df


def load_daily_data(excel_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baca sheet Data_Harian_EIA_2026 dan siapkan dataset lag untuk Model d."""
    df_raw = pd.read_excel(
        excel_path,
        sheet_name="Data_Harian_EIA_2026",
        usecols="A:C",
        engine="openpyxl",
    )
    df_raw.columns = ["Tanggal", "WTI", "Brent"]
    df_raw["Tanggal"] = pd.to_datetime(df_raw["Tanggal"], errors="coerce")
    df_raw["WTI"] = pd.to_numeric(df_raw["WTI"], errors="coerce")
    df_raw["Brent"] = pd.to_numeric(df_raw["Brent"], errors="coerce")
    df_raw = df_raw.dropna(subset=["Tanggal"]).sort_values("Tanggal").reset_index(drop=True)

    # Buat dataset lag dari hari-hari dengan observasi Brent & WTI valid
    df_valid = df_raw.dropna(subset=["WTI", "Brent"]).copy().reset_index(drop=True)
    df_valid["Brent_t_minus_1"] = df_valid["Brent"].shift(1)
    df_lag = df_valid.dropna(subset=["Brent_t_minus_1"]).copy().reset_index(drop=True)
    df_lag["Tanggal_Label"] = df_lag["Tanggal"].dt.strftime("%Y-%m-%d")

    return df_raw, df_lag


def train_chronological_lr(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    label_col: str,
    model_id: str,
    name: str,
    granularity: str,
    formula: str,
    train_ratio: float = TRAIN_RATIO,
) -> dict:
    """Latih dan evaluasi model LinearRegression dengan split 80:20 kronologis."""
    data = df.dropna(subset=features + [target]).copy().reset_index(drop=True)
    n_total = len(data)
    split_idx = int(n_total * train_ratio)

    train_df = data.iloc[:split_idx].copy()
    test_df = data.iloc[split_idx:].copy()

    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df[target].to_numpy(dtype=float)
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df[target].to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics_train = compute_metrics(y_train, y_train_pred)
    metrics_test = compute_metrics(y_test, y_test_pred)

    train_labels = train_df[label_col].tolist()
    test_labels = test_df[label_col].tolist()

    return {
        "id": model_id,
        "name": name,
        "label": f"{name} ({granularity})",
        "granularity": granularity,
        "formula": formula,
        "features": features,
        "target": target,
        "model": model,
        "intercept": float(model.intercept_),
        "coefficients": {feat: float(coef) for feat, coef in zip(features, model.coef_)},
        "n_total": int(n_total),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "split_idx": int(split_idx),
        "train_period": f"{train_labels[0]} s.d. {train_labels[-1]}",
        "test_period": f"{test_labels[0]} s.d. {test_labels[-1]}",
        "metrics_train": metrics_train,
        "metrics_test": metrics_test,
        "train_labels": train_labels,
        "test_labels": test_labels,
        "y_train_actual": y_train.tolist(),
        "y_train_pred": y_train_pred.tolist(),
        "y_test_actual": y_test.tolist(),
        "y_test_pred": y_test_pred.tolist(),
        "X_train": X_train.tolist(),
        "X_test": X_test.tolist(),
    }


def format_equation(target: str, intercept: float, coefficients: dict) -> str:
    """Format persamaan regresi linear agar mudah dibaca."""
    parts = [f"{intercept:.4f}"]
    for feat, coef in coefficients.items():
        sign = "+" if coef >= 0 else "-"
        parts.append(f"{sign} {abs(coef):.4f} * {feat}")
    return f"{target} = " + " ".join(parts)


def main() -> None:
    if not EXCEL_FILE.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {EXCEL_FILE}")

    # 1. Load & ekspor data bulanan bersih ke CSV
    monthly_df = load_monthly_data(EXCEL_FILE)
    monthly_df.to_csv(CSV_OUTPUT, index=False, encoding="utf-8")
    print(f"[OK] Data bulanan bersih diekspor ke: {CSV_OUTPUT.name} ({len(monthly_df)} baris)")

    # 2. Load data harian EIA
    daily_raw_df, daily_lag_df = load_daily_data(EXCEL_FILE)
    print(
        f"[OK] Data harian EIA dimuat: {len(daily_raw_df)} baris mentah, "
        f"{len(daily_lag_df)} baris siap latih (dengan lag Brent_t-1)."
    )

    # 3. Latih 4 model Linear Regression (80:20 kronologis)
    monthly_complete = monthly_df.dropna(
        subset=["Dated_Brent", "ICP", "EIA_Brent_Avg", "EIA_WTI_Avg"]
    ).copy()

    models = {
        "model_a": train_chronological_lr(
            df=monthly_complete,
            features=["Dated_Brent"],
            target="ICP",
            label_col="Bulan",
            model_id="model_a",
            name="Model A: ICP ~ Dated_Brent",
            granularity="Bulanan",
            formula="ICP ~ Dated_Brent",
        ),
        "model_b": train_chronological_lr(
            df=monthly_complete,
            features=["EIA_Brent_Avg", "EIA_WTI_Avg"],
            target="ICP",
            label_col="Bulan",
            model_id="model_b",
            name="Model B: ICP ~ EIA_Brent_Avg + EIA_WTI_Avg",
            granularity="Bulanan",
            formula="ICP ~ EIA_Brent_Avg + EIA_WTI_Avg",
        ),
        "model_c": train_chronological_lr(
            df=monthly_complete,
            features=["EIA_Brent_Avg"],
            target="Dated_Brent",
            label_col="Bulan",
            model_id="model_c",
            name="Model C: Dated_Brent ~ EIA_Brent_Avg",
            granularity="Bulanan",
            formula="Dated_Brent ~ EIA_Brent_Avg",
        ),
        "model_d": train_chronological_lr(
            df=daily_lag_df,
            features=["Brent_t_minus_1", "WTI"],
            target="Brent",
            label_col="Tanggal_Label",
            model_id="model_d",
            name="Model D: Brent_t ~ Brent_t-1 + WTI_t",
            granularity="Harian",
            formula="Brent_t ~ Brent_t-1 + WTI_t",
        ),
    }

    # 4. Cetak evaluasi model
    print("\n" + "=" * 78)
    print("HASIL EVALUASI MODEL LINEAR REGRESSION (SPLIT 80:20 KRONOLOGIS - DATA UJI)")
    print("=" * 78)
    for m in models.values():
        mt = m["metrics_test"]
        print(f"\n{m['name']} [{m['granularity']}]")
        print(f"  Persamaan : {format_equation(m['target'], m['intercept'], m['coefficients'])}")
        print(f"  Split     : {m['n_train']} train ({m['train_period']}) | {m['n_test']} test ({m['test_period']})")
        print(
            f"  Test Metr.: MAE = {mt['MAE']:.4f} | RMSE = {mt['RMSE']:.4f} | "
            f"R2 = {mt['R2']:.4f} | MAPE = {mt['MAPE']:.2f}%"
        )

    # 5. Prediksi Desember 2026
    dec_rows = monthly_df[monthly_df["Bulan"].str.lower() == "desember"]
    if dec_rows.empty:
        raise ValueError("Data bulan Desember 2026 tidak ditemukan di sheet Ringkasan_2026.")
    dec_row = dec_rows.iloc[0]
    dec_eia_brent = float(dec_row["EIA_Brent_Avg"])
    dec_eia_wti = float(dec_row["EIA_WTI_Avg"])
    dec_hari_eia = int(dec_row["Hari_Data_EIA"]) if pd.notna(dec_row["Hari_Data_EIA"]) else None

    pred_dated_brent_dec = float(
        models["model_c"]["model"].predict(np.array([[dec_eia_brent]]))[0]
    )
    pred_icp_dec_model_b = float(
        models["model_b"]["model"].predict(np.array([[dec_eia_brent, dec_eia_wti]]))[0]
    )
    pred_icp_dec_model_a = float(
        models["model_a"]["model"].predict(np.array([[pred_dated_brent_dec]]))[0]
    )

    # Prediksi harian terakhir (jika ada baris dengan Brent kosong tapi WTI tersedia, mis. 2026-12-28)
    last_brent_row = daily_raw_df.dropna(subset=["Brent"]).iloc[-1]
    last_row = daily_raw_df.iloc[-1]
    daily_pred_info = {
        "ref_brent_date": last_brent_row["Tanggal"].strftime("%Y-%m-%d"),
        "ref_brent_value": float(last_brent_row["Brent"]),
        "target_date": last_row["Tanggal"].strftime("%Y-%m-%d"),
        "wti_value": float(last_row["WTI"]) if pd.notna(last_row["WTI"]) else float(daily_lag_df["WTI"].iloc[-1]),
        "actual_brent": float(last_row["Brent"]) if pd.notna(last_row["Brent"]) else None,
    }
    daily_pred_info["pred_brent"] = float(
        models["model_d"]["model"].predict(
            np.array([[daily_pred_info["ref_brent_value"], daily_pred_info["wti_value"]]])
        )[0]
    )

    dec_2026_predictions = {
        "EIA_Brent_Avg": dec_eia_brent,
        "EIA_WTI_Avg": dec_eia_wti,
        "Hari_Data_EIA": dec_hari_eia,
        "Dated_Brent_pred_model_c": pred_dated_brent_dec,
        "ICP_pred_model_b": pred_icp_dec_model_b,
        "ICP_pred_model_c_to_a": pred_icp_dec_model_a,
        "Selisih_model_b": pred_icp_dec_model_b - pred_dated_brent_dec,
        "Selisih_model_c_to_a": pred_icp_dec_model_a - pred_dated_brent_dec,
        "daily_latest_prediction": daily_pred_info,
    }

    print("\n" + "=" * 78)
    print("PREDIKSI DESEMBER 2026 (USD/Barel)")
    print("=" * 78)
    print(f"  Input EIA Brent Avg (Des 2026)        : ${dec_eia_brent:.2f}")
    print(f"  Input EIA WTI Avg   (Des 2026)        : ${dec_eia_wti:.2f}")
    if dec_hari_eia is not None:
        print(f"  Jumlah Hari Data EIA (Des 2026)       : {dec_hari_eia} hari")
    print(f"  Prediksi Dated Brent (Model C)        : ${pred_dated_brent_dec:.2f}")
    print(f"  Prediksi ICP (Model B - EIA Langsung) : ${pred_icp_dec_model_b:.2f}")
    print(f"  Prediksi ICP (Model C -> A Berantai)  : ${pred_icp_dec_model_a:.2f}")
    print(
        f"  Prediksi Brent Harian {daily_pred_info['target_date']} (Model D): "
        f"${daily_pred_info['pred_brent']:.2f} "
        f"(Brent_t-1 [{daily_pred_info['ref_brent_date']}]=${daily_pred_info['ref_brent_value']:.2f}, "
        f"WTI_t=${daily_pred_info['wti_value']:.2f})"
    )

    # 6. Simpan seluruh model & artefak evaluasi ke joblib
    artifact = {
        "models": models,
        "dec_2026_predictions": dec_2026_predictions,
        "monthly_data": monthly_df,
        "daily_raw_data": daily_raw_df,
        "daily_lag_data": daily_lag_df,
        "metadata": {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_file": EXCEL_FILE.name,
            "csv_file": CSV_OUTPUT.name,
            "train_ratio": TRAIN_RATIO,
        },
    }
    joblib.dump(artifact, MODEL_OUTPUT)
    print(f"\n[OK] Model & hasil evaluasi disimpan ke: {MODEL_OUTPUT.name}")


if __name__ == "__main__":
    main()
