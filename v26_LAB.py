"""YOLO26 训练/验证/导出流水线脚本。

支持 argparse 传入训练参数，可选择模型尺度（yolo26n/s/m/l/x）或直接指定
预训练权重 / 模型 YAML 路径。用法示例：

    # 用 yolo26s 预训练权重训练
    python v26_LAB.py --model s --data 29003_VI.yaml --device 1 --epochs 200

    # 指定自定义预训练权重（如上一次训练得到的 best.pt 继续微调）
    python v26_LAB.py --weights runs/detect/xxx/weights/best.pt --data 29003_VI.yaml

    # 从模型 YAML 从头训练（不加载预训练权重）
    python v26_LAB.py --model yolo26.yaml --data 29003_VI.yaml

    # 自定义图像尺寸与批次
    python v26_LAB.py --model m --imgsz 512,640 --batch 32 --device 0
"""

from __future__ import annotations

import argparse
from typing import Any

from ultralytics import YOLO

# 模型尺度 -> 默认预训练权重文件（位于工程根目录）
MODEL_SCALES = {
    "n": "yolo26n.pt",
    "s": "yolo26s.pt",
    "m": "yolo26m.pt",
    "l": "yolo26l.pt",
    "x": "yolo26x.pt",
}


def parse_imgsz(value: str) -> int | tuple[int, int]:
    """解析 imgsz 参数。

    支持 '640'（单边，正方形）或 '512,640' / '512x640'（高, 宽）。
    """
    if isinstance(value, (int, tuple, list)):
        return value
    v = str(value).strip().lower().replace("x", ",")
    parts = [p.strip() for p in v.split(",") if p.strip()]
    if len(parts) == 1:
        return int(parts[0])
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise argparse.ArgumentTypeError(f"无效 imgsz: {value!r}，应为 '640' 或 '512,640'")


def train_yolo_pipeline(
    model: str = "n",
    weights: str | None = None,
    data: str = "29003_VI.yaml",
    device: Any = 1,
    epochs: int = 200,
    imgsz: int | tuple[int, int] = (512, 640),
    batch: int = 64,
    project: str = "anti_uav_models",
    name: str = "yolo26_anti_uav",
    skip_val: bool = False,
    export_onnx: bool = True,
    simplify: bool = True,
) -> tuple[Any, str | None]:
    """训练、验证并（可选）导出模型。

    Args:
        model (str): 模型尺度 n/s/m/l/x，或直接的 .pt/.yaml 路径（当未指定 weights 时生效）。
        weights (str | None): 预训练权重路径，优先级高于 model 尺度映射。
        data (str): 数据集 YAML。
        device (Any): 训练设备，如 0、1 或 'cpu'。
        epochs (int): 训练轮数。
        imgsz (int | tuple): 输入尺寸，如 640 或 (512, 640)。
        batch (int): 批大小。
        project (str): 保存目录。
        name (str): 本次训练名称。
        skip_val (bool): 是否跳过验证集评估。
        export_onnx (bool): 训练后是否导出 ONNX。
        simplify (bool): ONNX 导出是否做 simplify。

    Returns:
        (results, export_path): 训练结果与导出路径（未导出时为 None）。
    """
    # 决定模型来源：显式预训练权重 > 尺度映射 > 直接按路径/尺度处理
    if weights:
        model_source = weights
    elif model in MODEL_SCALES:
        model_source = MODEL_SCALES[model]
    else:
        model_source = model  # 允许直接传 .pt/.yaml 路径

    m = YOLO(model_source)

    results = m.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
    )

    if not skip_val:
        results = m.val()

    export_path = None
    if export_onnx:
        export_path = m.export(format="onnx", simplify=simplify)
    return results, export_path


def export_original(model_path: str) -> str:
    """导出已有模型为 ONNX。"""
    model = YOLO(model_path)
    path = model.export(format="onnx", simplify=True)
    print(path)
    return path


def main() -> None:
    """解析命令行参数并启动训练流水线。"""
    parser = argparse.ArgumentParser(
        description="YOLO26 训练流水线：支持模型尺度选择与预训练权重载入。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        "-m",
        default="n",
        help="模型尺度 n/s/m/l/x，或 .pt/.yaml 路径（未指定 --weights 时生效）",
    )
    parser.add_argument(
        "--weights",
        "-w",
        default=None,
        help="预训练权重路径（.pt）；优先级高于 --model",
    )
    parser.add_argument("--data", default="29003_VI.yaml", help="数据集 YAML 路径")
    parser.add_argument("--device", default=1, help="训练设备，如 0、1 或 'cpu'")
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数")
    parser.add_argument(
        "--imgsz",
        type=parse_imgsz,
        default=(512, 640),
        help="输入尺寸：'640' 或 '512,640'（高, 宽）",
    )
    parser.add_argument("--batch", type=int, default=64, help="批大小")
    parser.add_argument("--project", default="anti_uav_models", help="保存根目录")
    parser.add_argument("--name", default="yolo26_anti_uav", help="本次训练名称")
    parser.add_argument("--skip-val", action="store_true", help="跳过验证集评估")
    parser.add_argument("--no-export", action="store_true", help="训练后不导出 ONNX")
    parser.add_argument("--no-simplify", action="store_true", help="ONNX 导出不做 simplify")
    args = parser.parse_args()

    results, export_path = train_yolo_pipeline(
        model=args.model,
        weights=args.weights,
        data=args.data,
        device=args.device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        skip_val=args.skip_val,
        export_onnx=not args.no_export,
        simplify=not args.no_simplify,
    )
    if export_path:
        print(f"ONNX 导出成功: {export_path}")


if __name__ == "__main__":
    main()
