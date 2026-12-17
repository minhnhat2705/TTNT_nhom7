"""
main.py
-------
Điểm khởi chạy chính – Auto MPG Prediction
Nhóm 03 – Môn Trí Tuệ Nhân Tạo – HAUI

Cách chạy:
    python main.py

Pipeline:
    1. Tải & tiền xử lý dữ liệu  (data_loader.py)
    2. Huấn luyện 3 mô hình       (train.py)
       - Linear Regression
       - Random Forest
       - MLP Regression (NumPy)
    3. So sánh kết quả & xuất     (utils.py)
       - results/metrics_comparison.txt
       - results/loss_curve.png
       - results/prediction_comparison.png
"""

import os
import sys

# Thêm thư mục gốc vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data
from src.train       import run_all


# ═══════════════════════════════════════════════════════
#  Cấu hình siêu tham số – chỉnh tại đây
# ═══════════════════════════════════════════════════════
CONFIG = {
    # Dữ liệu
    "test_size"    : 0.2,          # 80% train, 20% test
    "random_state" : 42,           # seed cố định → kết quả tái lập

    # MLP
    "mlp_n_hidden" : 32,           # số nơ-ron lớp ẩn
    "mlp_lr"       : 0.001,        # learning rate
    "mlp_epochs"   : 1000,         # số vòng lặp huấn luyện
    "mlp_verbose"  : 200,          # in loss mỗi bao nhiêu epoch
}


def main():
    print("=" * 55)
    print("  DỰ ĐOÁN TIÊU THỤ NHIÊN LIỆU (MPG)")
    print("  Nhóm 13 – Trí Tuệ Nhân Tạo – HAUI")
    print("=" * 55)

    # ── Bước 1: Tải và tiền xử lý dữ liệu ───────────────
    print("\n▶  BƯỚC 1: TẢI VÀ TIỀN XỬ LÝ DỮ LIỆU\n")
    X_train, X_test, y_train, y_test, feature_names = load_data(
        test_size    = CONFIG["test_size"],
        random_state = CONFIG["random_state"],
    )

    # ── Bước 2: Huấn luyện và đánh giá ──────────────────
    print("\n▶  BƯỚC 2: HUẤN LUYỆN MÔ HÌNH\n")
    run_all(
        X_train, X_test, y_train, y_test,
        mlp_n_hidden = CONFIG["mlp_n_hidden"],
        mlp_lr       = CONFIG["mlp_lr"],
        mlp_epochs   = CONFIG["mlp_epochs"],
        mlp_verbose  = CONFIG["mlp_verbose"],
    )

    print("\n✅  Hoàn tất! Kết quả lưu tại thư mục: results/\n")


if __name__ == "__main__":
    main()
