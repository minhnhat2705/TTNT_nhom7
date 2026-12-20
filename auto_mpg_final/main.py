"""
main.py
-------
Điểm khởi chạy chính – Auto MPG Prediction
Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI

Cách chạy:
    python main.py
    python main.py --no-browser   (chỉ sinh dashboard.html, không tự mở trình duyệt)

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
    4. Tạo & mở màn hình kết quả  (dashboard.py)
       - results/dashboard.html
"""

import io
import os
import sys

# Thêm thư mục gốc vào path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.dashboard   import generate_dashboard_html, open_dashboard
from src.data_loader import load_data
from src.train       import run_all


class _TeeStream:
    """Vừa in trực tiếp ra terminal, vừa ghi lại để hiển thị trên màn hình kết quả."""

    def __init__(self, stream, buffer):
        self._stream = stream
        self._buffer = buffer

    def write(self, data):
        self._stream.write(data)
        self._buffer.write(data)
        return len(data)

    def flush(self):
        self._stream.flush()
        self._buffer.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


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
    no_browser = ("--no-browser" in sys.argv) or (os.environ.get("NO_BROWSER") == "1")

    # Đảm bảo terminal Windows in UTF-8 mượt mà nếu hỗ trợ
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    log_buffer = io.StringIO()
    original_stdout = sys.stdout
    sys.stdout = _TeeStream(original_stdout, log_buffer)

    try:
        print("=" * 55)
        print("  DỰ ĐOÁN TIÊU THỤ NHIÊN LIỆU (MPG)")
        print("  Nhóm 7 – Trí Tuệ Nhân Tạo – HAUI")
        print("=" * 55)

        # ── Bước 1: Tải và tiền xử lý dữ liệu ───────────────
        print("\n▶  BƯỚC 1: TẢI VÀ TIỀN XỬ LÝ DỮ LIỆU\n")
        X_train, X_test, y_train, y_test, feature_names = load_data(
            test_size    = CONFIG["test_size"],
            random_state = CONFIG["random_state"],
        )

        # ── Bước 2: Huấn luyện và đánh giá ──────────────────
        print("\n▶  BƯỚC 2: HUẤN LUYỆN MÔ HÌNH\n")
        m1, m2, m3, y_lr, y_rf, y_mlp, details = run_all(
            X_train, X_test, y_train, y_test,
            mlp_n_hidden = CONFIG["mlp_n_hidden"],
            mlp_lr       = CONFIG["mlp_lr"],
            mlp_epochs   = CONFIG["mlp_epochs"],
            mlp_verbose  = CONFIG["mlp_verbose"],
            return_details = True,
        )

        print("\n✅  Hoàn tất! Kết quả lưu tại thư mục: results/\n")

        # ── Bước 3: Tạo & mở màn hình kết quả trực quan ─────
        dashboard_path = os.path.join(BASE_DIR, "results", "dashboard.html")
        terminal_log = log_buffer.getvalue()
        saved_html = generate_dashboard_html(
            metrics_list  = [m1, m2, m3],
            config        = CONFIG,
            feature_names = feature_names,
            X_train       = X_train,
            X_test        = X_test,
            y_train       = y_train,
            y_test        = y_test,
            y_lr          = y_lr,
            y_rf          = y_rf,
            y_mlp         = y_mlp,
            details       = details,
            terminal_log  = terminal_log,
            save_path     = dashboard_path,
        )
        print(f"  [INFO] Màn hình kết quả → {saved_html}")

        if not no_browser:
            opened = open_dashboard(saved_html)
            if opened:
                print("  [INFO] Đã mở màn hình kết quả trên trình duyệt mặc định.\n")
            else:
                print("  [WARN] Không tự mở được trình duyệt — hãy mở thủ công file HTML ở trên.\n")
    finally:
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()
