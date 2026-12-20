"""
dashboard.py
------------
Tạo màn hình kết quả trực quan (HTML Dashboard tự chứa, chạy offline)
với bố cục sidebar gọn gàng, phong cách công cụ kỹ thuật (engineering workbench),
hiển thị đầy đủ kết quả huấn luyện, biểu đồ, trọng số .npz, mẫu dự đoán
và nhật ký terminal cho dự án Auto MPG Prediction.
Nhóm 07 – Môn Trí Tuệ Nhân Tạo – HAUI
"""

import base64
import html
import json
import os
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np


def _encode_image_base64(path: str) -> str:
    """Đọc ảnh PNG và mã hoá base64 để nhúng trực tiếp vào HTML (chạy offline)."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _read_text_file(path: str) -> str:
    """Đọc nội dung file văn bản (UTF-8)."""
    if not path or not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def inspect_npz_weights(npz_path: str) -> dict:
    """
    Đọc và phân tích chi tiết file trọng số .npz đã lưu.
    Trả về metadata file, thống kê từng mảng (shape, dtype, min, max, mean, std, l2)
    và toàn bộ giá trị dạng list để hiển thị trực quan trên dashboard.
    """
    if not npz_path or not os.path.exists(npz_path):
        return {
            "exists": False,
            "path": str(npz_path),
            "filename": os.path.basename(str(npz_path)),
            "size_bytes": 0,
            "total_params": 0,
            "arrays": [],
        }

    size_bytes = os.path.getsize(npz_path)
    arrays_info = []
    total_params = 0

    with np.load(npz_path) as data:
        for key in data.files:
            arr = data[key]
            count = int(arr.size)
            total_params += count
            arrays_info.append({
                "name": key,
                "shape": list(arr.shape),
                "shape_str": " × ".join(str(d) for d in arr.shape),
                "dtype": str(arr.dtype),
                "size": count,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "l2_norm": float(np.linalg.norm(arr)),
                "values": np.round(arr.astype(float), 6).tolist(),
            })

    return {
        "exists": True,
        "path": os.path.abspath(npz_path),
        "filename": os.path.basename(npz_path),
        "size_bytes": size_bytes,
        "total_params": total_params,
        "arrays": arrays_info,
    }


def _build_test_samples(X_test, y_test, y_lr, y_rf, y_mlp, feature_names) -> list:
    """Tạo danh sách toàn bộ mẫu kiểm thử kèm dự đoán và sai số của 3 mô hình."""
    y_true = np.ravel(y_test).astype(float)
    p_lr = np.ravel(y_lr).astype(float)
    p_rf = np.ravel(y_rf).astype(float)
    p_mlp = np.ravel(y_mlp).astype(float)

    origin_map = {1: "Mỹ", 2: "Châu Âu", 3: "Nhật"}
    idx_map = {name: i for i, name in enumerate(feature_names)}

    samples = []
    for i in range(len(y_true)):
        row = X_test[i]
        origin_code = 1
        if "origin_2" in idx_map and row[idx_map["origin_2"]] >= 0.5:
            origin_code = 2
        elif "origin_3" in idx_map and row[idx_map["origin_3"]] >= 0.5:
            origin_code = 3

        actual = float(y_true[i])
        lr_val = float(p_lr[i])
        rf_val = float(p_rf[i])
        mlp_val = float(p_mlp[i])

        samples.append({
            "id": i + 1,
            "cylinders": int(round(float(row[idx_map["cylinders"]]))) if "cylinders" in idx_map else 0,
            "displacement": round(float(row[idx_map["displacement"]]), 1) if "displacement" in idx_map else 0.0,
            "horsepower": round(float(row[idx_map["horsepower"]]), 1) if "horsepower" in idx_map else 0.0,
            "weight": int(round(float(row[idx_map["weight"]]))) if "weight" in idx_map else 0,
            "acceleration": round(float(row[idx_map["acceleration"]]), 1) if "acceleration" in idx_map else 0.0,
            "model_year": int(round(float(row[idx_map["model_year"]]))) if "model_year" in idx_map else 0,
            "origin": origin_map.get(origin_code, str(origin_code)),
            "actual": round(actual, 2),
            "pred_lr": round(lr_val, 2),
            "err_lr": round(abs(lr_val - actual), 2),
            "pred_rf": round(rf_val, 2),
            "err_rf": round(abs(rf_val - actual), 2),
            "pred_mlp": round(mlp_val, 2),
            "err_mlp": round(abs(mlp_val - actual), 2),
        })
    return samples


def generate_dashboard_html(
    metrics_list: list,
    config: dict,
    feature_names: list,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_lr: np.ndarray,
    y_rf: np.ndarray,
    y_mlp: np.ndarray,
    details: dict,
    terminal_log: str = "",
    save_path: str = "results/dashboard.html",
) -> str:
    """
    Tổng hợp toàn bộ kết quả, biểu đồ, thông số file .npz, bảng mẫu test,
    báo cáo metrics_comparison.txt và terminal log vào 1 file HTML tự chứa.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    npz_path = details.get("npz_path", "saved_models/nn_regression_weights.npz")
    loss_curve_path = details.get("loss_curve_path", "results/loss_curve.png")
    pred_comp_path = details.get("pred_comp_path", "results/prediction_comparison.png")
    metrics_txt_path = details.get("metrics_txt_path", "results/metrics_comparison.txt")

    npz_info = inspect_npz_weights(npz_path)
    loss_img_b64 = _encode_image_base64(loss_curve_path)
    pred_img_b64 = _encode_image_base64(pred_comp_path)
    metrics_txt = _read_text_file(metrics_txt_path)

    best_model = max(metrics_list, key=lambda x: x["R2"])
    samples = _build_test_samples(X_test, y_test, y_lr, y_rf, y_mlp, feature_names)

    # Feature importances từ Random Forest (nếu có)
    rf_importances = []
    raw_imp = details.get("rf_feature_importances")
    if raw_imp is not None and len(raw_imp) == len(feature_names):
        for name, imp in zip(feature_names, raw_imp):
            rf_importances.append({"feature": name, "importance": round(float(imp), 4)})
        rf_importances.sort(key=lambda x: x["importance"], reverse=True)

    loss_history = details.get("loss_history") or []
    loss_stats = {
        "epochs": max(len(loss_history) - 1, 0),
        "initial_loss": round(float(loss_history[0]), 4) if loss_history else 0.0,
        "final_loss": round(float(loss_history[-1]), 4) if loss_history else 0.0,
        "min_loss": round(float(min(loss_history)), 4) if loss_history else 0.0,
    }

    # Tham số để chạy thử dự đoán trực tiếp trên trình duyệt (Linear Regression & MLP)
    predictor_payload = {
        "feature_names": feature_names,
        "lr_coef": [float(v) for v in np.ravel(details.get("lr_coef", []))],
        "lr_intercept": float(np.ravel(details.get("lr_intercept", [0.0]))[0]),
        "scaler_mean": [float(v) for v in np.ravel(details.get("scaler_mean", []))],
        "scaler_scale": [float(v) for v in np.ravel(details.get("scaler_scale", []))],
        "mlp_weights": {a["name"]: a["values"] for a in npz_info.get("arrays", [])},
    }

    payload = {
        "generated_at": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "config": config,
        "dataset": {
            "total_clean": int(X_train.shape[0] + X_test.shape[0]),
            "train_count": int(X_train.shape[0]),
            "test_count": int(X_test.shape[0]),
            "n_features": int(X_train.shape[1]),
            "feature_names": feature_names,
            "y_min": round(float(min(y_train.min(), y_test.min())), 2),
            "y_max": round(float(max(y_train.max(), y_test.max())), 2),
            "y_mean": round(float(np.concatenate([y_train, y_test]).mean()), 2),
        },
        "metrics": metrics_list,
        "best_model": best_model,
        "loss_stats": loss_stats,
        "rf_importances": rf_importances,
        "npz": npz_info,
        "samples": samples,
        "files": {
            "dashboard": os.path.abspath(save_path),
            "metrics_txt": os.path.abspath(metrics_txt_path),
            "loss_curve": os.path.abspath(loss_curve_path),
            "prediction_comparison": os.path.abspath(pred_comp_path),
            "npz": os.path.abspath(npz_path),
        },
        "predictor": predictor_payload,
    }

    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    metrics_txt_escaped = html.escape(metrics_txt or "(Không tìm thấy file metrics_comparison.txt)")
    terminal_log_escaped = html.escape(terminal_log or "(Chưa có nhật ký terminal)")

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Auto MPG – Kết quả thực nghiệm | Nhóm 07 HAUI</title>
<style>
  :root {{
    --bg: #f6f7f8;
    --surface: #ffffff;
    --sidebar-bg: #eef0f3;
    --border: #d8dde3;
    --border-subtle: #e7ebef;
    --text: #182026;
    --muted: #5c6975;
    --accent: #1f5f5b;
    --accent-hover: #174a47;
    --accent-soft: #e9f2f1;
    --rf-color: #1f5f5b;
    --mlp-color: #2b6cb0;
    --lr-color: #b45309;
    --radius: 5px;
    --sidebar-w: 212px;
    --topbar-h: 44px;
  }}

  * {{ box-sizing: border-box; }}

  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
    color: var(--text);
    background: var(--bg);
    -webkit-font-smoothing: antialiased;
  }}

  /* Shell layout */
  .app-shell {{
    display: flex;
    min-height: 100vh;
  }}

  /* Left Sidebar */
  .sidebar {{
    width: var(--sidebar-w);
    flex-shrink: 0;
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    position: sticky;
    top: 0;
    height: 100vh;
    z-index: 30;
  }}

  .sidebar-head {{
    padding: 12px 14px 10px;
    border-bottom: 1px solid var(--border);
  }}

  .project-title {{
    margin: 0;
    font-size: 13.5px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
  }}

  .project-sub {{
    margin: 2px 0 0;
    font-size: 11.5px;
    color: var(--muted);
  }}

  .nav-list {{
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    flex: 1;
    overflow-y: auto;
  }}

  .nav-item {{
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    padding: 7px 9px;
    border: 1px solid transparent;
    border-radius: var(--radius);
    background: transparent;
    color: var(--muted);
    font-size: 12.5px;
    font-weight: 500;
    text-align: left;
    cursor: pointer;
    transition: background 0.12s ease, color 0.12s ease;
  }}

  .nav-item svg {{
    width: 15px;
    height: 15px;
    flex-shrink: 0;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.75;
    stroke-linecap: round;
    stroke-linejoin: round;
  }}

  .nav-item:hover {{
    background: rgba(24, 32, 38, 0.05);
    color: var(--text);
  }}

  .nav-item.active {{
    background: var(--surface);
    color: var(--accent);
    font-weight: 600;
    border-color: var(--border);
  }}

  .nav-item:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }}

  .nav-count {{
    margin-left: auto;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    color: var(--muted);
    background: rgba(24, 32, 38, 0.06);
    padding: 1px 6px;
    border-radius: 3px;
  }}

  .nav-item.active .nav-count {{
    background: var(--accent-soft);
    color: var(--accent);
  }}

  .sidebar-foot {{
    padding: 10px 14px;
    border-top: 1px solid var(--border);
    font-size: 11.5px;
    color: var(--muted);
    background: rgba(255, 255, 255, 0.45);
  }}

  .sidebar-stat {{
    display: flex;
    justify-content: space-between;
    padding: 2px 0;
    font-variant-numeric: tabular-nums;
  }}

  .sidebar-stat strong {{
    color: var(--text);
    font-weight: 600;
  }}

  /* Main area */
  .main-col {{
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
  }}

  .topbar {{
    height: var(--topbar-h);
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 0 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    position: sticky;
    top: 0;
    z-index: 20;
  }}

  .topbar-left {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}

  .menu-toggle {{
    display: none;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--surface);
    color: var(--text);
    cursor: pointer;
  }}

  .view-title {{
    margin: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  .topbar-right {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-shrink: 0;
  }}

  .meta-time {{
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}

  .btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--surface);
    color: var(--text);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.12s ease, border-color 0.12s ease;
  }}

  .btn:hover {{
    background: var(--bg);
    border-color: #bfc7d0;
  }}

  .btn-accent {{
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }}

  .btn-accent:hover {{
    background: var(--accent-hover);
    border-color: var(--accent-hover);
  }}

  .content {{
    padding: 14px 18px 28px;
    max-width: 1180px;
    width: 100%;
  }}

  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  /* Compact segmented KPI strip (no floating SaaS cards) */
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 12px;
    overflow: hidden;
  }}

  .kpi-cell {{
    padding: 10px 14px;
    border-right: 1px solid var(--border-subtle);
  }}

  .kpi-cell:last-child {{ border-right: none; }}

  .kpi-cell.is-best {{
    border-top: 2px solid var(--accent);
    background: #fbfdfd;
  }}

  .kpi-label {{
    font-size: 11.5px;
    color: var(--muted);
    font-weight: 500;
  }}

  .kpi-value {{
    font-size: 17px;
    font-weight: 700;
    color: var(--text);
    margin: 2px 0 1px;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.01em;
  }}

  .kpi-sub {{
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}

  /* Flat hairline panels */
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 12px;
  }}

  .panel-head {{
    padding: 9px 13px;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}

  .panel-head h2 {{
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
  }}

  .panel-body {{
    padding: 12px 13px;
  }}

  .panel-body.no-pad {{ padding: 0; }}

  .tag {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 3px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--muted);
  }}

  .tag-best {{
    background: var(--accent-soft);
    color: var(--accent);
    border-color: #b7d6d4;
  }}

  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
  }}

  /* Dense tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}

  th, td {{
    padding: 6px 10px;
    border-bottom: 1px solid var(--border-subtle);
    text-align: left;
  }}

  thead th {{
    background: #fafbfc;
    color: var(--muted);
    font-weight: 600;
    font-size: 11.5px;
    border-bottom: 1px solid var(--border);
  }}

  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr:hover td {{ background: #f8fafb; }}
  tr.best-row td {{ background: #f3f9f8; }}
  tr.best-row:hover td {{ background: #eaf4f3; }}

  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}

  .bar-wrap {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}

  .bar-track {{
    flex: 1;
    height: 6px;
    background: #e6eaee;
    border-radius: 2px;
    overflow: hidden;
  }}

  .bar-fill {{
    height: 100%;
    border-radius: 2px;
  }}

  .chip-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 8px;
  }}

  .chip {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 2px 7px;
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace;
    font-size: 11.5px;
    color: var(--text);
  }}

  .section-subhead {{
    margin: 12px 0 6px;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
  }}

  /* Charts */
  .chart-frame {{
    text-align: center;
    padding: 10px;
  }}

  .chart-frame img {{
    max-width: 100%;
    max-height: 410px;
    width: auto;
    height: auto;
    cursor: zoom-in;
    border: 1px solid var(--border-subtle);
    border-radius: 3px;
  }}

  .chart-note {{
    margin-top: 6px;
    font-size: 11.5px;
    color: var(--muted);
  }}

  /* NPZ Matrix */
  .npz-tabs {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }}

  .npz-btn {{
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    padding: 4px 9px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 11.5px;
    font-weight: 600;
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace;
  }}

  .npz-btn.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }}

  .matrix-wrap {{
    overflow: auto;
    max-height: 390px;
    border: 1px solid var(--border);
    border-radius: 4px;
  }}

  .matrix-table {{
    border-collapse: collapse;
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace;
    font-size: 11px;
    width: max-content;
    min-width: 100%;
  }}

  .matrix-table th, .matrix-table td {{
    padding: 4px 6px;
    border: 1px solid var(--border-subtle);
    text-align: right;
  }}

  .matrix-table thead th {{
    position: sticky;
    top: 0;
    background: #f1f3f5;
    z-index: 2;
  }}

  /* Controls & scroll tables */
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 10px;
  }}

  .toolbar input, .toolbar select {{
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 4px;
    font-size: 12px;
    background: var(--surface);
    color: var(--text);
  }}

  .table-scroll {{
    overflow: auto;
    max-height: 460px;
    border: 1px solid var(--border);
    border-radius: 4px;
  }}

  .table-scroll thead th {{
    position: sticky;
    top: 0;
    z-index: 2;
  }}

  /* Predictor form */
  .form-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }}

  .field label {{
    display: block;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 3px;
  }}

  .field input, .field select {{
    width: 100%;
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 4px;
    font-size: 12.5px;
    background: var(--surface);
    color: var(--text);
  }}

  .pred-strip {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-top: 12px;
    overflow: hidden;
  }}

  .pred-cell {{
    padding: 10px 14px;
    background: #fafbfc;
    border-right: 1px solid var(--border);
  }}

  .pred-cell:last-child {{ border-right: none; }}

  .pred-val {{
    font-size: 20px;
    font-weight: 700;
    margin: 2px 0;
    font-variant-numeric: tabular-nums;
  }}

  /* Terminal logs */
  pre.terminal {{
    background: #14191f;
    color: #d6dde6;
    padding: 12px 14px;
    border-radius: 4px;
    overflow-x: auto;
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace;
    font-size: 11.5px;
    line-height: 1.5;
    margin: 0;
    max-height: 440px;
  }}

  .path-mono {{
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace;
    font-size: 11.5px;
    color: var(--muted);
    word-break: break-all;
  }}

  /* Lightbox */
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(24, 32, 38, 0.82);
    z-index: 100;
    align-items: center;
    justify-content: center;
    padding: 20px;
    cursor: zoom-out;
  }}

  .lightbox.open {{ display: flex; }}
  .lightbox img {{
    max-width: 94vw;
    max-height: 92vh;
    background: #fff;
    padding: 8px;
    border-radius: 4px;
  }}

  .sidebar-backdrop {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(24, 32, 38, 0.35);
    z-index: 25;
  }}

  @media (max-width: 920px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi-cell:nth-child(2) {{ border-right: none; }}
    .kpi-cell:nth-child(1), .kpi-cell:nth-child(2) {{ border-bottom: 1px solid var(--border-subtle); }}
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}

  @media (max-width: 780px) {{
    .menu-toggle {{ display: inline-flex; }}
    .sidebar {{
      position: fixed;
      left: 0;
      top: 0;
      transform: translateX(-100%);
      transition: transform 0.16s ease;
    }}
    .sidebar.open {{ transform: translateX(0); }}
    .sidebar-backdrop.open {{ display: block; }}
    .pred-strip {{ grid-template-columns: 1fr; }}
    .pred-cell {{ border-right: none; border-bottom: 1px solid var(--border); }}
    .pred-cell:last-child {{ border-bottom: none; }}
  }}

  @media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; }}
  }}

  @media print {{
    .sidebar, .topbar, .sidebar-backdrop {{ display: none !important; }}
    .content {{ padding: 0; max-width: 100%; }}
    .tab-panel {{ display: block !important; page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="app-shell">
  <aside class="sidebar" id="sidebar" aria-label="Điều hướng kết quả">
    <div class="sidebar-head">
      <h1 class="project-title">Auto MPG Prediction</h1>
      <p class="project-sub">Nhóm 07 – Trí Tuệ Nhân Tạo – HAUI</p>
    </div>

    <nav class="nav-list" role="tablist">
      <button class="nav-item active" data-tab="overview" data-title="Tổng quan & Chỉ số" role="tab" aria-selected="true">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></svg>
        <span>Tổng quan</span>
      </button>
      <button class="nav-item" data-tab="charts" data-title="Biểu đồ huấn luyện & dự đoán" role="tab" aria-selected="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></svg>
        <span>Biểu đồ</span>
        <span class="nav-count">2</span>
      </button>
      <button class="nav-item" data-tab="npz" data-title="Trọng số mô hình (.npz)" role="tab" aria-selected="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.66 3.58 3 8 3s8-1.34 8-3V5"/><path d="M4 11v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"/></svg>
        <span>Trọng số .npz</span>
        <span class="nav-count" id="navNpzCount">4</span>
      </button>
      <button class="nav-item" data-tab="samples" data-title="So sánh dự đoán trên tập Test" role="tab" aria-selected="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18"/><path d="M3 12h18"/><path d="M3 18h18"/></svg>
        <span>Mẫu kiểm thử</span>
        <span class="nav-count" id="navSampleCount">79</span>
      </button>
      <button class="nav-item" data-tab="predict" data-title="Dự đoán thử nghiệm MPG" role="tab" aria-selected="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>
        <span>Dự đoán thử</span>
      </button>
      <button class="nav-item" data-tab="logs" data-title="Báo cáo & Nhật ký Terminal" role="tab" aria-selected="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
        <span>Báo cáo &amp; Log</span>
      </button>
    </nav>

    <div class="sidebar-foot" id="sidebarFoot"></div>
  </aside>

  <div class="sidebar-backdrop" id="sidebarBackdrop" onclick="toggleSidebar(false)"></div>

  <div class="main-col">
    <header class="topbar">
      <div class="topbar-left">
        <button class="menu-toggle" type="button" aria-label="Mở menu" onclick="toggleSidebar()">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
        </button>
        <h2 class="view-title" id="viewTitle">Tổng quan &amp; Chỉ số</h2>
      </div>
      <div class="topbar-right">
        <span class="meta-time" id="genTimePill">--</span>
        <button class="btn" type="button" onclick="window.print()">In / Lưu PDF</button>
      </div>
    </header>

    <main class="content">
      <!-- TAB 1: OVERVIEW -->
      <section id="tab-overview" class="tab-panel active">
        <div class="kpi-strip" id="kpiStrip"></div>

        <div class="panel">
          <div class="panel-head">
            <h2>So sánh hiệu suất 3 mô hình hồi quy</h2>
            <span class="tag tag-best" id="bestBadge">Tốt nhất</span>
          </div>
          <div class="panel-body no-pad" style="overflow-x:auto;">
            <table id="metricsTable">
              <thead>
                <tr>
                  <th>Mô hình</th>
                  <th class="num">MAE ↓</th>
                  <th class="num">MSE ↓</th>
                  <th class="num">RMSE ↓</th>
                  <th class="num">R² ↑</th>
                  <th style="min-width:160px;">Tỉ lệ giải thích R²</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>

        <div class="grid-2">
          <div class="panel">
            <div class="panel-head">
              <h2>Dữ liệu &amp; cấu hình huấn luyện</h2>
              <span class="tag">UCI Auto MPG</span>
            </div>
            <div class="panel-body">
              <table id="configTable"><tbody></tbody></table>
              <div class="section-subhead">9 đặc trưng đầu vào (X)</div>
              <div class="chip-list" id="featureChips"></div>
            </div>
          </div>

          <div class="panel">
            <div class="panel-head">
              <h2>Độ quan trọng đặc trưng (Random Forest)</h2>
              <span class="tag">Feature Importance</span>
            </div>
            <div class="panel-body">
              <div id="importanceList"></div>
              <div class="section-subhead">Tệp kết quả đã sinh</div>
              <div id="artifactPaths"></div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 2: CHARTS -->
      <section id="tab-charts" class="tab-panel">
        <div class="panel">
          <div class="panel-head">
            <h2>So sánh Dự đoán vs Thực tế (3 mô hình)</h2>
            <span class="tag">prediction_comparison.png</span>
          </div>
          <div class="panel-body chart-frame">
            <img id="predImg" src="{pred_img_b64}" alt="So sánh dự đoán vs thực tế" onclick="openLightbox(this.src)" />
            <div class="chart-note">Nhấp vào ảnh để phóng to. Điểm càng nằm gần đường chéo y = x thì sai số càng nhỏ.</div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2>Đường cong hội tụ MSE Loss – MLP Regression (NumPy)</h2>
            <span class="tag">loss_curve.png</span>
          </div>
          <div class="panel-body">
            <div class="kpi-strip" id="lossKpis"></div>
            <div class="chart-frame" style="padding:0;">
              <img id="lossImg" src="{loss_img_b64}" alt="MLP Loss Curve" onclick="openLightbox(this.src)" />
              <div class="chart-note">Nhấp vào ảnh để phóng to. Diễn biến hàm mất mát MSE qua các epoch với Classical Momentum.</div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 3: NPZ INSPECTOR -->
      <section id="tab-npz" class="tab-panel">
        <div class="panel">
          <div class="panel-head">
            <h2>Thông tin tệp trọng số MLP</h2>
            <span class="tag" id="npzFileBadge">nn_regression_weights.npz</span>
          </div>
          <div class="panel-body">
            <div class="kpi-strip" id="npzKpis"></div>
            <div class="path-mono" id="npzPathText" style="margin-bottom:10px;"></div>
            <div style="overflow-x:auto;border:1px solid var(--border);border-radius:4px;">
              <table id="npzSummaryTable">
                <thead>
                  <tr>
                    <th>Mảng</th>
                    <th>Shape</th>
                    <th>Dtype</th>
                    <th class="num">Số phần tử</th>
                    <th class="num">Min</th>
                    <th class="num">Max</th>
                    <th class="num">Mean</th>
                    <th class="num">Std</th>
                    <th class="num">L2 Norm</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2>Ma trận giá trị trọng số</h2>
            <span class="tag">Dương (xanh) / Âm (đỏ)</span>
          </div>
          <div class="panel-body">
            <div class="npz-tabs" id="npzArrayTabs"></div>
            <div class="matrix-wrap" id="npzMatrixContainer"></div>
          </div>
        </div>
      </section>

      <!-- TAB 4: TEST SAMPLES -->
      <section id="tab-samples" class="tab-panel">
        <div class="panel">
          <div class="panel-head">
            <h2>Kết quả từng mẫu trên tập kiểm thử</h2>
            <span class="tag" id="sampleCountBadge">79 mẫu</span>
          </div>
          <div class="panel-body">
            <div class="toolbar">
              <input type="text" id="sampleSearch" placeholder="Lọc theo xuất xứ, năm, xi-lanh..." aria-label="Lọc mẫu kiểm thử" />
              <select id="sampleSort" aria-label="Sắp xếp mẫu kiểm thử">
                <option value="id">Thứ tự mẫu gốc</option>
                <option value="actual_desc">MPG thực tế (cao → thấp)</option>
                <option value="err_rf_desc">Sai số Random Forest (lớn → nhỏ)</option>
                <option value="err_mlp_desc">Sai số MLP (lớn → nhỏ)</option>
                <option value="err_lr_desc">Sai số Linear Regression (lớn → nhỏ)</option>
              </select>
            </div>
            <div class="table-scroll">
              <table id="samplesTable">
                <thead>
                  <tr>
                    <th>#</th>
                    <th class="num">Cyl</th>
                    <th class="num">Disp</th>
                    <th class="num">HP</th>
                    <th class="num">Weight</th>
                    <th class="num">Year</th>
                    <th>Xuất xứ</th>
                    <th class="num">Thực tế</th>
                    <th class="num">Linear (|Err|)</th>
                    <th class="num">RF (|Err|)</th>
                    <th class="num">MLP (|Err|)</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 5: LIVE PREDICTOR -->
      <section id="tab-predict" class="tab-panel">
        <div class="panel">
          <div class="panel-head">
            <h2>Dự đoán thử mức tiêu thụ nhiên liệu</h2>
            <span class="tag">Trọng số .npz + Linear Regression</span>
          </div>
          <div class="panel-body">
            <div class="form-grid">
              <div class="field"><label for="in_cyl">Số xi-lanh (cylinders)</label><input id="in_cyl" type="number" step="1" min="3" max="12" value="4" /></div>
              <div class="field"><label for="in_disp">Dung tích (cu.in.)</label><input id="in_disp" type="number" step="1" min="50" max="500" value="140" /></div>
              <div class="field"><label for="in_hp">Mã lực (hp)</label><input id="in_hp" type="number" step="1" min="40" max="300" value="90" /></div>
              <div class="field"><label for="in_wt">Trọng lượng (lbs)</label><input id="in_wt" type="number" step="10" min="1500" max="5500" value="2400" /></div>
              <div class="field"><label for="in_acc">Tăng tốc 0–60 mph (s)</label><input id="in_acc" type="number" step="0.1" min="7" max="26" value="15.5" /></div>
              <div class="field"><label for="in_yr">Năm sản xuất (70–82)</label><input id="in_yr" type="number" step="1" min="70" max="99" value="80" /></div>
              <div class="field">
                <label for="in_org">Xuất xứ</label>
                <select id="in_org">
                  <option value="1">1 – Mỹ (USA)</option>
                  <option value="2">2 – Châu Âu (Europe)</option>
                  <option value="3" selected>3 – Nhật Bản (Japan)</option>
                </select>
              </div>
            </div>
            <button class="btn btn-accent" type="button" onclick="runLivePredict()">Tính dự đoán MPG</button>
            <div class="pred-strip" id="livePredOutput"></div>
          </div>
        </div>
      </section>

      <!-- TAB 6: LOGS & REPORT -->
      <section id="tab-logs" class="tab-panel">
        <div class="panel">
          <div class="panel-head">
            <h2>Báo cáo tổng hợp</h2>
            <span class="tag">results/metrics_comparison.txt</span>
          </div>
          <div class="panel-body">
            <pre class="terminal">{metrics_txt_escaped}</pre>
          </div>
        </div>
        <div class="panel">
          <div class="panel-head">
            <h2>Nhật ký chạy Terminal</h2>
            <span class="tag">stdout</span>
          </div>
          <div class="panel-body">
            <pre class="terminal">{terminal_log_escaped}</pre>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <img id="lightboxImg" src="" alt="Phóng to biểu đồ" />
</div>

<script>
const DATA = {payload_json};

function toggleSidebar(force) {{
  const sb = document.getElementById('sidebar');
  const bd = document.getElementById('sidebarBackdrop');
  const next = typeof force === 'boolean' ? force : !sb.classList.contains('open');
  sb.classList.toggle('open', next);
  bd.classList.toggle('open', next);
}}

document.querySelectorAll('.nav-item').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.nav-item').forEach(b => {{
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    }});
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    document.getElementById('viewTitle').textContent = btn.dataset.title || btn.textContent.trim();
    toggleSidebar(false);
  }});
}});

function openLightbox(src) {{
  if (!src) return;
  document.getElementById('lightboxImg').src = src;
  document.getElementById('lightbox').classList.add('open');
}}
function closeLightbox() {{
  document.getElementById('lightbox').classList.remove('open');
}}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeLightbox(); }});

function fmtBytes(b) {{
  if (b < 1024) return b + ' B';
  return (b / 1024).toFixed(2) + ' KB';
}}

document.getElementById('genTimePill').textContent = 'Chạy lúc ' + DATA.generated_at;
document.getElementById('navNpzCount').textContent = DATA.npz.arrays.length;
document.getElementById('navSampleCount').textContent = DATA.samples.length;

const best = DATA.best_model;
document.getElementById('bestBadge').textContent = 'Tốt nhất: ' + best.model;

// Sidebar compact status footer
document.getElementById('sidebarFoot').innerHTML = `
  <div class="sidebar-stat"><span>Dữ liệu sạch</span><strong>${{DATA.dataset.total_clean}} mẫu</strong></div>
  <div class="sidebar-stat"><span>Train / Test</span><strong>${{DATA.dataset.train_count}} / ${{DATA.dataset.test_count}}</strong></div>
  <div class="sidebar-stat"><span>R² cao nhất</span><strong>${{best.R2.toFixed(4)}}</strong></div>
  <div class="sidebar-stat"><span>Tham số .npz</span><strong>${{DATA.npz.total_params}}</strong></div>
`;

// Compact segmented KPI strip
const kpis = [
  {{ label: 'Mô hình tốt nhất', value: best.model, sub: `R² = ${{best.R2.toFixed(4)}}, RMSE = ${{best.RMSE.toFixed(4)}}`, best: true }},
  {{ label: 'Tập dữ liệu UCI', value: DATA.dataset.total_clean + ' mẫu', sub: `Train ${{DATA.dataset.train_count}} (80%) / Test ${{DATA.dataset.test_count}} (20%)` }},
  {{ label: 'Đặc trưng đầu vào', value: DATA.dataset.n_features + ' cột', sub: `MPG: ${{DATA.dataset.y_min}} – ${{DATA.dataset.y_max}} (TB ${{DATA.dataset.y_mean}})` }},
  {{ label: 'Trọng số MLP (.npz)', value: DATA.npz.total_params + ' tham số', sub: `${{DATA.npz.filename}} (${{fmtBytes(DATA.npz.size_bytes)}})` }},
];
document.getElementById('kpiStrip').innerHTML = kpis.map(k => `
  <div class="kpi-cell ${{k.best ? 'is-best' : ''}}">
    <div class="kpi-label">${{k.label}}</div>
    <div class="kpi-value">${{k.value}}</div>
    <div class="kpi-sub">${{k.sub}}</div>
  </div>
`).join('');

// Metrics table
const colors = {{
  'Linear Regression': 'var(--lr-color)',
  'Random Forest': 'var(--rf-color)',
  'MLP Regression': 'var(--mlp-color)',
}};
document.querySelector('#metricsTable tbody').innerHTML = DATA.metrics.map(m => {{
  const isBest = m.model === best.model;
  const pct = Math.max(0, Math.min(100, m.R2 * 100));
  const c = colors[m.model] || 'var(--accent)';
  return `
    <tr class="${{isBest ? 'best-row' : ''}}">
      <td><strong>${{m.model}}</strong> ${{isBest ? '<span class="tag tag-best" style="margin-left:6px;">Tốt nhất</span>' : ''}}</td>
      <td class="num">${{m.MAE.toFixed(4)}}</td>
      <td class="num">${{m.MSE.toFixed(4)}}</td>
      <td class="num">${{m.RMSE.toFixed(4)}}</td>
      <td class="num"><strong>${{m.R2.toFixed(4)}}</strong></td>
      <td>
        <div class="bar-wrap">
          <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{c}};"></div></div>
          <span style="font-size:11.5px;font-weight:600;min-width:40px;text-align:right;font-variant-numeric:tabular-nums;">${{pct.toFixed(1)}}%</span>
        </div>
      </td>
    </tr>`;
}}).join('');

// Config table
const cfgRows = [
  ['Chia tập Test / Train', `${{Math.round(DATA.config.test_size * 100)}}% / ${{Math.round((1 - DATA.config.test_size) * 100)}}% (random_state = ${{DATA.config.random_state}})`],
  ['Kiến trúc MLP', `Input(${{DATA.dataset.n_features}}) → Hidden(${{DATA.config.mlp_n_hidden}}, ReLU) → Output(1, Linear)`],
  ['Siêu tham số MLP', `Epochs = ${{DATA.config.mlp_epochs}}, LR = ${{DATA.config.mlp_lr}}, Momentum β = 0.9`],
  ['Khởi tạo & Chuẩn hoá', 'He Initialization, MSE Loss, StandardScaler (fit trên Train)'],
  ['Random Forest', '100 cây quyết định (n_estimators = 100, random_state = 42)'],
];
document.querySelector('#configTable tbody').innerHTML = cfgRows.map(r => `
  <tr><td style="font-weight:600;color:var(--muted);width:38%;">${{r[0]}}</td><td>${{r[1]}}</td></tr>
`).join('');
document.getElementById('featureChips').innerHTML = DATA.dataset.feature_names
  .map(f => `<span class="chip">${{f}}</span>`).join('');

// Feature importances
if (DATA.rf_importances.length) {{
  const maxImp = Math.max(...DATA.rf_importances.map(x => x.importance), 0.0001);
  document.getElementById('importanceList').innerHTML = DATA.rf_importances.map(item => `
    <div style="margin-bottom:6px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px;">
        <span style="font-family:Consolas,monospace;">${{item.feature}}</span>
        <span style="font-variant-numeric:tabular-nums;color:var(--muted);">${{(item.importance * 100).toFixed(2)}}%</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(item.importance / maxImp * 100).toFixed(1)}}%;background:var(--rf-color);"></div></div>
    </div>
  `).join('');
}} else {{
  document.getElementById('importanceList').innerHTML = '<p style="color:var(--muted);margin:0;">Không có dữ liệu độ quan trọng đặc trưng.</p>';
}}

document.getElementById('artifactPaths').innerHTML = Object.entries(DATA.files).map(([k, v]) => `
  <div style="margin-bottom:4px;font-size:11.5px;"><strong>${{k}}:</strong> <span class="path-mono">${{v}}</span></div>
`).join('');

// Loss KPIs
const ls = DATA.loss_stats;
document.getElementById('lossKpis').innerHTML = [
  ['Tổng số Epoch', ls.epochs],
  ['MSE Loss ban đầu', ls.initial_loss.toFixed(4)],
  ['MSE Loss cuối cùng', ls.final_loss.toFixed(4)],
  ['MSE Loss thấp nhất', ls.min_loss.toFixed(4)],
].map(x => `<div class="kpi-cell"><div class="kpi-label">${{x[0]}}</div><div class="kpi-value">${{x[1]}}</div></div>`).join('');

// NPZ section
document.getElementById('npzFileBadge').textContent = DATA.npz.filename;
document.getElementById('npzPathText').textContent = 'Đường dẫn: ' + DATA.npz.path;
document.getElementById('npzKpis').innerHTML = [
  ['Số mảng', DATA.npz.arrays.length + ' mảng'],
  ['Tổng tham số', DATA.npz.total_params],
  ['Dung lượng', fmtBytes(DATA.npz.size_bytes)],
  ['Trạng thái', DATA.npz.exists ? 'Hợp lệ (.npz)' : 'Không tìm thấy'],
].map(x => `<div class="kpi-cell"><div class="kpi-label">${{x[0]}}</div><div class="kpi-value">${{x[1]}}</div></div>`).join('');

document.querySelector('#npzSummaryTable tbody').innerHTML = DATA.npz.arrays.map(a => `
  <tr>
    <td><strong>${{a.name}}</strong></td>
    <td style="font-family:Consolas,monospace;">(${{a.shape.join(', ')}})</td>
    <td style="font-family:Consolas,monospace;">${{a.dtype}}</td>
    <td class="num">${{a.size}}</td>
    <td class="num">${{a.min.toFixed(4)}}</td>
    <td class="num">${{a.max.toFixed(4)}}</td>
    <td class="num">${{a.mean.toFixed(4)}}</td>
    <td class="num">${{a.std.toFixed(4)}}</td>
    <td class="num">${{a.l2_norm.toFixed(4)}}</td>
  </tr>
`).join('');

function cellBg(val, maxAbs) {{
  if (!maxAbs) return '';
  const ratio = Math.min(1, Math.abs(val) / maxAbs);
  const alpha = (0.06 + ratio * 0.28).toFixed(2);
  return val >= 0 ? `rgba(31, 95, 91, ${{alpha}})` : `rgba(185, 28, 28, ${{alpha}})`;
}}

function renderNpzMatrix(idx) {{
  const arr = DATA.npz.arrays[idx];
  if (!arr) return;
  document.querySelectorAll('.npz-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  const rows = Array.isArray(arr.values[0]) ? arr.values : [arr.values];
  const maxAbs = Math.max(Math.abs(arr.min), Math.abs(arr.max), 1e-6);
  const nCols = rows[0].length;
  let head = '<tr><th>Row \\ Col</th>';
  for (let c = 0; c < nCols; c++) head += `<th>c${{c}}</th>`;
  head += '</tr>';
  let body = '';
  for (let r = 0; r < rows.length; r++) {{
    const rLabel = (arr.name === 'W1' && DATA.dataset.feature_names[r]) ? `${{r}} (${{DATA.dataset.feature_names[r]}})` : `r${{r}}`;
    body += `<tr><th style="text-align:left;background:#f8fafb;">${{rLabel}}</th>`;
    for (let c = 0; c < nCols; c++) {{
      const v = rows[r][c];
      body += `<td style="background:${{cellBg(v, maxAbs)}};">${{v.toFixed(4)}}</td>`;
    }}
    body += '</tr>';
  }}
  document.getElementById('npzMatrixContainer').innerHTML = `<table class="matrix-table"><thead>${{head}}</thead><tbody>${{body}}</tbody></table>`;
}}

document.getElementById('npzArrayTabs').innerHTML = DATA.npz.arrays
  .map((a, i) => `<button class="npz-btn ${{i===0?'active':''}}" type="button" onclick="renderNpzMatrix(${{i}})">${{a.name}} [${{a.shape_str}}]</button>`)
  .join('');
if (DATA.npz.arrays.length) renderNpzMatrix(0);

// Test samples table
document.getElementById('sampleCountBadge').textContent = DATA.samples.length + ' mẫu';
function renderSamples() {{
  const q = (document.getElementById('sampleSearch').value || '').trim().toLowerCase();
  const sortBy = document.getElementById('sampleSort').value;
  let rows = DATA.samples.slice();
  if (q) {{
    rows = rows.filter(s => `${{s.id}} ${{s.cylinders}} ${{s.origin}} 19${{s.model_year}} ${{s.model_year}}`.toLowerCase().includes(q));
  }}
  if (sortBy === 'actual_desc') rows.sort((a,b) => b.actual - a.actual);
  else if (sortBy === 'err_rf_desc') rows.sort((a,b) => b.err_rf - a.err_rf);
  else if (sortBy === 'err_mlp_desc') rows.sort((a,b) => b.err_mlp - a.err_mlp);
  else if (sortBy === 'err_lr_desc') rows.sort((a,b) => b.err_lr - a.err_lr);
  else rows.sort((a,b) => a.id - b.id);

  document.querySelector('#samplesTable tbody').innerHTML = rows.map(s => `
    <tr>
      <td>${{s.id}}</td>
      <td class="num">${{s.cylinders}}</td>
      <td class="num">${{s.displacement}}</td>
      <td class="num">${{s.horsepower}}</td>
      <td class="num">${{s.weight}}</td>
      <td class="num">19${{s.model_year}}</td>
      <td>${{s.origin}}</td>
      <td class="num"><strong>${{s.actual.toFixed(2)}}</strong></td>
      <td class="num">${{s.pred_lr.toFixed(2)}} <span style="color:var(--muted);font-size:11px;">(${{s.err_lr.toFixed(2)}})</span></td>
      <td class="num">${{s.pred_rf.toFixed(2)}} <span style="color:var(--rf-color);font-size:11px;">(${{s.err_rf.toFixed(2)}})</span></td>
      <td class="num">${{s.pred_mlp.toFixed(2)}} <span style="color:var(--mlp-color);font-size:11px;">(${{s.err_mlp.toFixed(2)}})</span></td>
    </tr>
  `).join('');
}}
document.getElementById('sampleSearch').addEventListener('input', renderSamples);
document.getElementById('sampleSort').addEventListener('change', renderSamples);
renderSamples();

// Live predictor
function runLivePredict() {{
  const cyl = parseFloat(document.getElementById('in_cyl').value) || 0;
  const disp = parseFloat(document.getElementById('in_disp').value) || 0;
  const hp = parseFloat(document.getElementById('in_hp').value) || 0;
  const wt = parseFloat(document.getElementById('in_wt').value) || 0;
  const acc = parseFloat(document.getElementById('in_acc').value) || 0;
  const yr = parseFloat(document.getElementById('in_yr').value) || 0;
  const org = parseInt(document.getElementById('in_org').value, 10) || 1;

  const x = [cyl, disp, hp, wt, acc, yr, org === 1 ? 1 : 0, org === 2 ? 1 : 0, org === 3 ? 1 : 0];
  const P = DATA.predictor;

  let lrPred = P.lr_intercept;
  for (let i = 0; i < x.length && i < P.lr_coef.length; i++) lrPred += x[i] * P.lr_coef[i];

  let mlpPred = NaN;
  if (P.mlp_weights.W1 && P.mlp_weights.b1 && P.mlp_weights.W2 && P.mlp_weights.b2 && P.scaler_mean.length === x.length) {{
    const xs = x.map((v, i) => (v - P.scaler_mean[i]) / (P.scaler_scale[i] || 1));
    const W1 = P.mlp_weights.W1, b1 = P.mlp_weights.b1[0];
    const W2 = P.mlp_weights.W2, b2 = P.mlp_weights.b2[0][0];
    const hidden = new Array(b1.length).fill(0);
    for (let h = 0; h < b1.length; h++) {{
      let s = b1[h];
      for (let i = 0; i < xs.length; i++) s += xs[i] * W1[i][h];
      hidden[h] = Math.max(0, s);
    }}
    let out = b2;
    for (let h = 0; h < hidden.length; h++) out += hidden[h] * W2[h][0];
    mlpPred = out;
  }}

  const toKmL = mpg => (mpg * 0.425144).toFixed(2);
  const toL100 = mpg => mpg > 0 ? (235.215 / mpg).toFixed(2) : '--';

  document.getElementById('livePredOutput').innerHTML = `
    <div class="pred-cell">
      <div class="kpi-label">MLP Regression (từ tệp .npz)</div>
      <div class="pred-val" style="color:var(--mlp-color);">${{isNaN(mlpPred) ? 'N/A' : mlpPred.toFixed(2) + ' MPG'}}</div>
      <div class="kpi-sub">≈ ${{toKmL(mlpPred)}} km/lít, ≈ ${{toL100(mlpPred)}} lít / 100 km</div>
    </div>
    <div class="pred-cell">
      <div class="kpi-label">Linear Regression (Baseline)</div>
      <div class="pred-val" style="color:var(--lr-color);">${{lrPred.toFixed(2)}} MPG</div>
      <div class="kpi-sub">≈ ${{toKmL(lrPred)}} km/lít, ≈ ${{toL100(lrPred)}} lít / 100 km</div>
    </div>
  `;
}}
runLivePredict();
</script>
</body>
</html>
"""

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

    return os.path.abspath(save_path)


def open_dashboard(html_path: str) -> bool:
    """Mở màn hình kết quả HTML trong trình duyệt mặc định."""
    abs_path = Path(html_path).resolve()
    try:
        opened = webbrowser.open(abs_path.as_uri(), new=2)
        if not opened and os.name == "nt":
            os.startfile(str(abs_path))
            return True
        return bool(opened)
    except Exception:
        try:
            if os.name == "nt":
                os.startfile(str(abs_path))
                return True
        except Exception:
            pass
        return False
