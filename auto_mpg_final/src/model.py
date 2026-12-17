"""
model.py
--------
Mạng Nơ-ron Đa tầng (MLP) cho bài toán Hồi quy – tự xây bằng NumPy
Nhóm 03 – Môn Trí Tuệ Nhân Tạo – HAUI

Kiến trúc:
    Input → Hidden Layer (ReLU, He Init) → Output (Linear)

Tối ưu hoá:
    Classical Momentum (Gradient Descent + Momentum)
    Công thức:
        v  = β × v_prev  −  lr × gradient
        W  = W + v
    (Tương đương: W = W − lr×grad + β×v_prev, tức "tiếp tục theo hướng cũ")

Hàm mất mát:
    MSE – Mean Squared Error
"""

import numpy as np


class NeuralNetRegression:

    def __init__(self, n_input: int, n_hidden: int = 32,
                 lr: float = 0.001, momentum: float = 0.9):
        """
        Tham số
        -------
        n_input  : số đặc trưng đầu vào
        n_hidden : số nơ-ron lớp ẩn
        lr       : learning rate (tốc độ học)
        momentum : hệ số đà β – giữ lại bao nhiêu % hướng bước trước
        """
        self.lr      = lr
        self.beta    = momentum
        self.loss_history = []

        # ── He Initialization ─────────────────────────────────────────
        # W ~ N(0, sqrt(2/n_input))
        # Lý do: với ReLU, trung bình chỉ ~50% nơ-ron hoạt động
        # He Init bù lại để phương sai đầu ra ổn định qua từng lớp
        self.W1 = np.random.randn(n_input, n_hidden) * np.sqrt(2.0 / n_input)
        self.b1 = np.zeros((1, n_hidden))

        self.W2 = np.random.randn(n_hidden, 1) * np.sqrt(2.0 / n_hidden)
        self.b2 = np.zeros((1, 1))

        # ── Khởi tạo velocity cho Momentum ───────────────────────────
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

    # ─────────────────────────────────────────
    # Hàm kích hoạt ReLU
    # ─────────────────────────────────────────
    def relu(self, Z: np.ndarray) -> np.ndarray:
        """f(x) = max(0, x) – tạo phi tuyến, tránh vanishing gradient"""
        return np.maximum(0, Z)

    def relu_deriv(self, Z: np.ndarray) -> np.ndarray:
        """f'(x) = 1 nếu x > 0, ngược lại = 0"""
        return (Z > 0).astype(float)

    # ─────────────────────────────────────────
    # Forward Propagation
    # ─────────────────────────────────────────
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Lan truyền xuôi:
            Z1 = X · W1 + b1       (tổ hợp tuyến tính lớp ẩn)
            A1 = ReLU(Z1)          (kích hoạt phi tuyến)
            Z2 = A1 · W2 + b2      (đầu ra tuyến tính – hồi quy)
        """
        self.X  = X
        self.Z1 = X.dot(self.W1) + self.b1   # (m, n_hidden)
        self.A1 = self.relu(self.Z1)           # (m, n_hidden)
        self.Z2 = self.A1.dot(self.W2) + self.b2  # (m, 1)
        return self.Z2  # y_hat

    # ─────────────────────────────────────────
    # Backward Propagation
    # ─────────────────────────────────────────
    def backward(self, X: np.ndarray, y: np.ndarray, y_hat: np.ndarray):
        """
        Lan truyền ngược qua Chain Rule:
            dL/dZ2 → dW2, db2
            dL/dZ1 → dW1, db1

        Cập nhật trọng số bằng Classical Momentum:
            v  = β × v_prev − lr × gradient
            W += v
        """
        m = X.shape[0]

        # ── Gradient lớp Output ───────────────────────────────────────
        dZ2 = (2 / m) * (y_hat - y)               # đạo hàm MSE
        dW2 = self.A1.T.dot(dZ2)                   # (n_hidden, 1)
        db2 = np.sum(dZ2, axis=0, keepdims=True)   # (1, 1)

        # ── Gradient lớp Ẩn ──────────────────────────────────────────
        dA1 = dZ2.dot(self.W2.T)                   # (m, n_hidden)
        dZ1 = dA1 * self.relu_deriv(self.Z1)        # nhân từng phần tử
        dW1 = X.T.dot(dZ1)                          # (n_input, n_hidden)
        db1 = np.sum(dZ1, axis=0, keepdims=True)    # (1, n_hidden)

        # ── Classical Momentum: v = β*v − lr*grad ; W += v ───────────
        self.vW1 = self.beta * self.vW1 - self.lr * dW1
        self.vb1 = self.beta * self.vb1 - self.lr * db1
        self.W1 += self.vW1
        self.b1 += self.vb1

        self.vW2 = self.beta * self.vW2 - self.lr * dW2
        self.vb2 = self.beta * self.vb2 - self.lr * db2
        self.W2 += self.vW2
        self.b2 += self.vb2

    # ─────────────────────────────────────────
    # Vòng lặp huấn luyện
    # ─────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 1000, verbose: int = 200):
        """
        Forward → tính Loss → Backward → cập nhật W
        """
        self.loss_history = []

        for epoch in range(epochs + 1):
            y_hat = self.forward(X)
            loss  = float(np.mean((y_hat - y) ** 2))
            self.loss_history.append(loss)
            self.backward(X, y, y_hat)

            if epoch % verbose == 0:
                print(f"  Epoch {epoch:>5}/{epochs}  |  MSE Loss = {loss:.4f}")

        return self.loss_history

    # ─────────────────────────────────────────
    # Dự đoán
    # ─────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Trả về y_hat shape (m, 1)"""
        return self.forward(X)

    # ─────────────────────────────────────────
    # Lưu / Tải trọng số
    # ─────────────────────────────────────────
    def save(self, path: str):
        """Lưu W1, b1, W2, b2 vào file .npz"""
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        print(f"  [INFO] Weights đã lưu → {path}.npz")

    def load(self, path: str):
        """Tải lại trọng số từ file .npz"""
        data = np.load(path)
        self.W1, self.b1 = data['W1'], data['b1']
        self.W2, self.b2 = data['W2'], data['b2']
        print(f"  [INFO] Weights đã tải ← {path}")


import os  # noqa – đặt cuối để không làm rối phần đọc code
