"""
train.py
--------
Huấn luyện & đánh giá 3 mô hình hồi quy:
    1. Linear Regression  – baseline tuyến tính
    2. Random Forest      – ensemble tốt nhất cho dữ liệu bảng nhỏ
    3. MLP Regression     – mạng nơ-ron tự xây bằng NumPy

Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI

Lưu ý về chuẩn hoá (StandardScaler):
    - Linear Regression : không bắt buộc, nhưng dùng cũng không sai
    - Random Forest     : KHÔNG cần (dùng ngưỡng chia cây, không nhạy thang đo)
    - MLP               : BẮT BUỘC chuẩn hoá (Gradient Descent rất nhạy thang đo)
    → Chỉ scale riêng cho MLP, Linear / RF dùng dữ liệu thô
"""

import os
import numpy as np
from sklearn.linear_model  import LinearRegression
from sklearn.ensemble      import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from src.model import NeuralNetRegression
from src.utils import (
    compute_metrics,
    plot_loss_curve,
    plot_prediction_comparison,
    save_metrics_report,
)


# ═══════════════════════════════════════════════════════
#  Mô hình 1 – Linear Regression
# ═══════════════════════════════════════════════════════
def train_linear(X_train, X_test, y_train, y_test, return_model: bool = False):
    """
    Hồi quy tuyến tính: y = W0 + W1*X1 + W2*X2 + ...
    Giả định quan hệ tuyến tính → thường underfitting với MPG (phi tuyến)
    Vai trò: baseline để so sánh
    """
    print("\n" + "═"*52)
    print("  MÔ HÌNH 1: LINEAR REGRESSION (Baseline)")
    print("═"*52)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred, "Linear Regression")
    if return_model:
        return metrics, y_pred, model
    return metrics, y_pred


# ═══════════════════════════════════════════════════════
#  Mô hình 2 – Random Forest
# ═══════════════════════════════════════════════════════
def train_random_forest(X_train, X_test, y_train, y_test):
    """
    Ensemble: kết hợp 100 cây quyết định độc lập.
    Mỗi cây học trên tập con ngẫu nhiên (bootstrap sampling).
    Dự đoán = trung bình 100 cây → giảm phương sai, bền với outlier.
    Không cần chuẩn hoá dữ liệu.
    """
    print("\n" + "═"*52)
    print("  MÔ HÌNH 2: RANDOM FOREST REGRESSOR")
    print("═"*52)

    # n_estimators=100 : 100 cây – cân bằng hiệu suất & tốc độ
    # random_state=42  : cố định seed → kết quả tái lập được
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train.ravel())
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred, "Random Forest")
    return metrics, y_pred, model


# ═══════════════════════════════════════════════════════
#  Mô hình 3 – MLP Regression (NumPy)
# ═══════════════════════════════════════════════════════
def train_mlp(X_train, X_test, y_train, y_test,
              n_hidden: int = 32, lr: float = 0.001,
              epochs: int = 1000, verbose: int = 200,
              save_path: str = "saved_models/nn_regression_weights",
              loss_curve_path: str = "results/loss_curve.png",
              return_details: bool = False):
    """
    Mạng nơ-ron tự xây bằng NumPy (không dùng TensorFlow / PyTorch).
    Kiến trúc: Input → Hidden (ReLU, He Init) → Output (Linear)
    Optimizer: Classical Momentum

    Chuẩn hoá StandardScaler chỉ áp dụng ở đây vì:
        - Gradient Descent hội tụ chậm khi các đặc trưng có thang đo
          chênh lệch lớn (weight: 1600–5140 vs cylinders: 3–8)
        - fit_transform trên train, chỉ transform trên test
          → tránh data leakage
    """
    print("\n" + "═"*52)
    print("  MÔ HÌNH 3: MLP REGRESSION (NumPy)")
    print("═"*52)

    # ── Chuẩn hoá chỉ cho MLP ────────────────────────────────────────
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_test_sc  = scaler.transform(X_test).astype(np.float32)

    n_input = X_train_sc.shape[1]
    print(f"\n  Kiến trúc : Input({n_input}) → Hidden({n_hidden}, ReLU) → Output(1, Linear)")
    print(f"  Epochs    : {epochs}  |  LR = {lr}  |  Momentum β = 0.9")
    print(f"  Optimizer : Classical Momentum  |  He Initialization\n")

    # ── Khởi tạo và huấn luyện ───────────────────────────────────────
    model = NeuralNetRegression(
        n_input=n_input, n_hidden=n_hidden, lr=lr, momentum=0.9
    )
    loss_history = model.fit(X_train_sc, y_train, epochs=epochs, verbose=verbose)

    # ── Lưu weights ──────────────────────────────────────────────────
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    model.save(save_path)

    # ── Dự đoán ──────────────────────────────────────────────────────
    y_pred = model.predict(X_test_sc)

    # ── Đánh giá ─────────────────────────────────────────────────────
    metrics = compute_metrics(y_test, y_pred, "MLP Regression")

    # ── Vẽ loss curve ────────────────────────────────────────────────
    plot_loss_curve(loss_history, save_path=loss_curve_path)

    if return_details:
        npz_file = save_path if save_path.endswith(".npz") else f"{save_path}.npz"
        mlp_details = {
            "loss_history": loss_history,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "npz_path": npz_file,
            "loss_curve_path": loss_curve_path,
        }
        return metrics, y_pred, mlp_details

    return metrics, y_pred


# ═══════════════════════════════════════════════════════
#  Hàm chạy toàn bộ pipeline
# ═══════════════════════════════════════════════════════
def run_all(X_train, X_test, y_train, y_test,
            mlp_n_hidden=32, mlp_lr=0.001,
            mlp_epochs=1000, mlp_verbose=200,
            return_details: bool = False):
    """Chạy cả 3 mô hình, tổng hợp và lưu kết quả"""

    base_dir         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir      = os.path.join(base_dir, "results")
    saved_models_dir = os.path.join(base_dir, "saved_models")
    npz_base         = os.path.join(saved_models_dir, "nn_regression_weights")
    loss_curve_path  = os.path.join(results_dir, "loss_curve.png")
    pred_comp_path   = os.path.join(results_dir, "prediction_comparison.png")
    metrics_txt_path = os.path.join(results_dir, "metrics_comparison.txt")

    m1, y_lr, lr_model     = train_linear(X_train, X_test, y_train, y_test, return_model=True)
    m2, y_rf, rf_model     = train_random_forest(X_train, X_test, y_train, y_test)
    m3, y_mlp, mlp_details = train_mlp(
        X_train, X_test, y_train, y_test,
        n_hidden=mlp_n_hidden, lr=mlp_lr,
        epochs=mlp_epochs, verbose=mlp_verbose,
        save_path=npz_base,
        loss_curve_path=loss_curve_path,
        return_details=True,
    )

    # ── Tổng hợp và lưu ──────────────────────────────────────────────
    print("\n" + "═"*52)
    print("  TỔNG HỢP KẾT QUẢ")
    print("═"*52)
    save_metrics_report([m1, m2, m3], save_path=metrics_txt_path)
    plot_prediction_comparison(y_test, y_lr, y_rf, y_mlp, save_path=pred_comp_path)

    # ── Kết luận ─────────────────────────────────────────────────────
    best = max([m1, m2, m3], key=lambda x: x["R2"])
    print(f"\n  ✅  Mô hình tốt nhất : {best['model']}")
    print(f"      R² = {best['R2']:.4f}  |  RMSE = {best['RMSE']:.4f}")

    if return_details:
        details = {
            **mlp_details,
            "lr_coef": lr_model.coef_,
            "lr_intercept": lr_model.intercept_,
            "rf_feature_importances": rf_model.feature_importances_,
            "pred_comp_path": pred_comp_path,
            "metrics_txt_path": metrics_txt_path,
        }
        return m1, m2, m3, y_lr, y_rf, y_mlp, details

    return m1, m2, m3, y_lr, y_rf, y_mlp
