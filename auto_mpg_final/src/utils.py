"""
utils.py
--------
Các hàm hỗ trợ: tính chỉ số đánh giá, vẽ biểu đồ, lưu báo cáo
Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════
#  Tự viết R² để thể hiện hiểu bản chất công thức
# ═══════════════════════════════════════════════════════
def calculate_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    R² = 1 − SS_res / SS_tot

    SS_res : tổng bình phương phần dư (sai số mô hình)
    SS_tot : tổng bình phương độ lệch so với trung bình
    R² = 1  → dự đoán hoàn hảo
    R² = 0  → mô hình không tốt hơn đường trung bình
    R² < 0  → mô hình tệ hơn cả đường trung bình
    """
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:   # tránh chia cho 0
        return 0.0
    return float(1 - ss_res / ss_tot)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    model_name: str) -> dict:
    """
    Tính MAE, MSE, RMSE, R² và in kết quả.

    - MAE  : sai số tuyệt đối trung bình (cùng đơn vị MPG, bền với outlier)
    - MSE  : bình phương sai số (phạt nặng lỗi lớn, dùng làm loss)
    - RMSE : căn bậc hai MSE (cùng đơn vị MPG, dễ hiểu hơn MSE)
    - R²   : tỉ lệ biến động dữ liệu được giải thích bởi mô hình
    """
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)

    mae  = float(np.mean(np.abs(y_true - y_pred)))
    mse  = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    r2   = calculate_r2_score(y_true, y_pred)

    print(f"\n{'─'*48}")
    print(f"  Mô hình : {model_name}")
    print(f"{'─'*48}")
    print(f"  MAE     = {mae:.4f}  (sai lệch TB tuyệt đối)")
    print(f"  MSE     = {mse:.4f}  (bình phương sai số TB)")
    print(f"  RMSE    = {rmse:.4f}  (căn bậc hai MSE)")
    print(f"  R²      = {r2:.4f}  (tỉ lệ giải thích biến động)")

    return {"model": model_name, "MAE": mae, "MSE": mse,
            "RMSE": rmse, "R2": r2}


# ═══════════════════════════════════════════════════════
#  Biểu đồ Loss Curve (MLP)
# ═══════════════════════════════════════════════════════
def plot_loss_curve(loss_history: list, save_path: str = "results/loss_curve.png"):
    """Vẽ đường cong hội tụ MSE Loss theo epoch"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(loss_history, color='steelblue', linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("MLP – Training Loss Curve (Đường cong hội tụ)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [INFO] Loss Curve → {save_path}")


# ═══════════════════════════════════════════════════════
#  Biểu đồ So sánh Dự đoán vs Thực tế
# ═══════════════════════════════════════════════════════
def plot_prediction_comparison(y_test, y_lr, y_rf, y_mlp,
                                save_path: str = "results/prediction_comparison.png"):
    """
    Scatter plot: trục X = MPG thực tế, trục Y = MPG dự đoán.
    Điểm càng gần đường chéo (y=x) → mô hình càng chính xác.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    preds  = [np.ravel(y_lr), np.ravel(y_rf), np.ravel(y_mlp)]
    names  = ["Linear Regression", "Random Forest", "MLP Regression"]
    colors = ["#e07b54", "#4caf50", "#5b8fcf"]

    for ax, y_pred, name, color in zip(axes, preds, names, colors):
        y_true = np.ravel(y_test)
        ax.scatter(y_true, y_pred, alpha=0.55, color=color, s=28)
        lo = min(y_true.min(), y_pred.min()) - 1
        hi = max(y_true.max(), y_pred.max()) + 1
        ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1.2, label="Lý tưởng (y=x)")
        ax.set_xlabel("MPG Thực tế")
        ax.set_ylabel("MPG Dự đoán")
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    plt.suptitle("So sánh: Dự đoán vs Thực tế – 3 mô hình", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  [INFO] Biểu đồ so sánh → {save_path}")


# ═══════════════════════════════════════════════════════
#  Lưu bảng tổng hợp kết quả
# ═══════════════════════════════════════════════════════
def save_metrics_report(results: list,
                         save_path: str = "results/metrics_comparison.txt"):
    """Lưu bảng so sánh MAE / MSE / RMSE / R² ra file .txt"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    header = f"\n{'Model':<25} {'MAE':>8} {'MSE':>10} {'RMSE':>8} {'R²':>8}\n"
    sep    = "─" * 63

    lines = [sep, header, sep]
    for r in results:
        lines.append(
            f"  {r['model']:<23} {r['MAE']:>8.4f} {r['MSE']:>10.4f} "
            f"{r['RMSE']:>8.4f} {r['R2']:>8.4f}"
        )
    lines.append(sep)
    report = "\n".join(lines)

    print("\n" + report)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("KẾT QUẢ SO SÁNH HIỆU SUẤT CÁC MÔ HÌNH – Auto MPG\n")
        f.write("Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI\n")
        f.write(report + "\n")

    print(f"  [INFO] Báo cáo → {save_path}")
