"""
data_loader.py
--------------
Tải và tiền xử lý dữ liệu Auto MPG (UCI Repository)
Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI

Phiên bản này tự động nhận diện định dạng file:
    - Space-separated (format UCI gốc)
    - CSV dấu phẩy
    - Tab-separated
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = [
    'mpg', 'cylinders', 'displacement', 'horsepower',
    'weight', 'acceleration', 'model_year', 'origin', 'car_name'
]


def _detect_and_read(path: str) -> pd.DataFrame:
    """
    Thử đọc file theo nhiều định dạng khác nhau.
    Trả về DataFrame đầu tiên có đủ 9 cột.
    """
    # Danh sách các cách đọc sẽ thử lần lượt
    attempts = [
        # Format 1: UCI gốc — space-separated, không có header, có '?'
        dict(sep=r'\s+', header=None, names=COLUMNS, na_values='?'),
        # Format 2: CSV dấu phẩy, không có header
        dict(sep=',', header=None, names=COLUMNS, na_values='?'),
        # Format 3: CSV dấu phẩy, CÓ header ở dòng đầu
        dict(sep=',', header=0, na_values='?'),
        # Format 4: Tab-separated, không có header
        dict(sep='\t', header=None, names=COLUMNS, na_values='?'),
        # Format 5: CSV dấu chấm phẩy (Excel Việt Nam)
        dict(sep=';', header=None, names=COLUMNS, na_values='?'),
        # Format 6: Tự phát hiện (engine python)
        dict(sep=None, header=None, names=COLUMNS, na_values='?',
             engine='python'),
    ]

    for i, kwargs in enumerate(attempts):
        try:
            df = pd.read_csv(path, **kwargs)

            # Kiểm tra: phải đọc được ít nhất 50 dòng và cột mpg phải là số
            if len(df) < 50:
                continue

            # Nếu có header thì thêm tên cột
            if len(df.columns) == len(COLUMNS):
                df.columns = COLUMNS
            elif len(df.columns) < 9:
                continue

            # Thử chuyển cột mpg sang số — nếu thất bại thì sai format
            df['mpg'] = pd.to_numeric(df['mpg'], errors='coerce')
            if df['mpg'].isna().mean() > 0.5:
                continue

            print(f"[INFO] Đọc file thành công với format #{i+1}")
            return df

        except Exception:
            continue

    raise ValueError(
        f"\n❌ Không đọc được file: {path}\n"
        "Vui lòng tải file gốc từ UCI:\n"
        "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data\n"
        "Đổi tên thành auto_mpg.csv và đặt vào thư mục data/"
    )


def load_data(test_size: float = 0.2, random_state: int = 42):
    """
    Đọc, làm sạch và chia dữ liệu Auto MPG.

    Trả về
    ------
    X_train, X_test : np.ndarray  (float32)
    y_train, y_test : np.ndarray  (float32, shape (-1, 1))
    feature_names   : list[str]
    """

    # ── Đường dẫn file ────────────────────────────────────────────────
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "data", "auto_mpg.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\n❌ Không tìm thấy file: {path}\n"
            "Tạo thư mục data/ và đặt file auto_mpg.csv vào đó."
        )

    # ── Bước 1: Đọc file (tự động nhận diện format) ───────────────────
    df = _detect_and_read(path)
    print(f"[1] Dữ liệu gốc      : {df.shape[0]} mẫu | {df.shape[1]} cột")

    # ── Đảm bảo đúng tên cột ─────────────────────────────────────────
    if list(df.columns) != COLUMNS:
        if len(df.columns) == 9:
            df.columns = COLUMNS
        else:
            # Lấy 9 cột đầu nếu có nhiều hơn
            df = df.iloc[:, :9]
            df.columns = COLUMNS

    # ── Chuyển kiểu dữ liệu số ───────────────────────────────────────
    for col in ['mpg', 'cylinders', 'displacement',
                'horsepower', 'weight', 'acceleration', 'model_year']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    for col in ['origin']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # ── In thống kê giá trị thiếu ─────────────────────────────────────
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print(f"    Giá trị thiếu    :\n{missing.to_string()}\n")
    else:
        print(f"    Không có giá trị thiếu\n")

    # ── Bước 2: Loại bỏ dòng có NaN ──────────────────────────────────
    before = len(df)
    df.dropna(subset=['mpg', 'cylinders', 'displacement',
                      'horsepower', 'weight', 'acceleration',
                      'model_year', 'origin'], inplace=True)
    after = len(df)
    print(f"[2] Sau khi dropna   : {after} mẫu còn lại "
          f"(đã xoá {before - after} dòng)\n")

    if after == 0:
        raise ValueError(
            "\n❌ Sau dropna còn 0 mẫu — file dữ liệu bị lỗi!\n"
            "Tải file UCI gốc tại:\n"
            "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
        )

    # ── Bước 3: One-Hot Encoding cho 'origin' ─────────────────────────
    df['origin'] = df['origin'].astype(int)
    origin_dummies = pd.get_dummies(df['origin'], prefix='origin')
    df = pd.concat([df.drop('origin', axis=1), origin_dummies], axis=1)

    # ── Bước 4: Tách X và y ───────────────────────────────────────────
    drop_cols = ['mpg', 'car_name']
    # Bỏ car_name nếu tồn tại
    drop_cols = [c for c in drop_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values.astype(np.float32)
    y = df['mpg'].values.reshape(-1, 1).astype(np.float32)

    print(f"[3] Đặc trưng ({len(feature_cols)})  : {feature_cols}")
    print(f"    X.shape = {X.shape}  |  y.shape = {y.shape}\n")

    # ── Bước 5: Chia Train / Test ─────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True
    )

    print(f"[4] Chia dữ liệu     : Train={X_train.shape[0]} | Test={X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, feature_cols
