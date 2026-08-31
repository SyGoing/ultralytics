# v26_LAB.py 使用说明

`v26_LAB.py` 是 YOLO26 的训练/验证/导出流水线脚本，支持通过 `argparse` 传入训练参数，
可选择模型尺度（`yolo26n/s/m/l/x`）或直接指定预训练权重 / 模型 YAML 路径。

## 运行环境

```bash
conda activate ultralytics
python v26_LAB.py --help
```

## 参数说明

| 参数 | 简写 | 默认值 | 说明 |
|---|---|---|---|
| `--model` | `-m` | `n` | 模型尺度 `n/s/m/l/x`，或 `.pt`/`.yaml` 路径（未指定 `--weights` 时生效） |
| `--weights` | `-w` | 无 | 预训练权重路径（`.pt`），优先级高于 `--model` |
| `--data` | | `29003_VI.yaml` | 数据集 YAML 路径 |
| `--device` | | `1` | 训练设备，如 `0`、`1` 或 `cpu` |
| `--epochs` | | `200` | 训练轮数 |
| `--imgsz` | | `(512, 640)` | 输入尺寸：`640` 或 `512,640`（高, 宽） |
| `--batch` | | `64` | 批大小 |
| `--project` | | `anti_uav_models` | 保存根目录 |
| `--name` | | `yolo26_anti_uav` | 本次训练名称 |
| `--skip-val` | | 关闭 | 跳过验证集评估 |
| `--no-export` | | 关闭 | 训练后不导出 ONNX |
| `--no-simplify` | | 关闭 | ONNX 导出不做 simplify |

## 模型尺度映射

| 尺度 | 权重文件 |
|---|---|
| `n` | `yolo26n.pt` |
| `s` | `yolo26s.pt` |
| `m` | `yolo26m.pt` |
| `l` | `yolo26l.pt` |
| `x` | `yolo26x.pt` |

## 使用示例

### 1. 默认（等价于原脚本调用）

```bash
python v26_LAB.py --model n --data 29003_VI.yaml --device 1 --epochs 200 --batch 64 --imgsz 512,640
```

### 2. 选择更大模型尺度

```bash
python v26_LAB.py --model x --epochs 200
```

### 3. 载入自定义预训练权重继续微调

```bash
python v26_LAB.py \
    --weights runs/detect/anti_uav_models/yolo26_anti_uav/weights/best.pt \
    --data 29003_VI.yaml
```

### 4. 从模型 YAML 从头训练（不加载预训练权重）

```bash
python v26_LAB.py --model yolo26.yaml --data 29003_VI.yaml
```

### 5. 单卡 0 + 方图输入 + 跳过导出

```bash
python v26_LAB.py --model s --device 0 --imgsz 640 --no-export
```

## 模型来源解析优先级

1. `--weights` 指定的预训练权重（最高优先级）；
2. `--model` 为尺度字母时，映射到对应 `yolo26{n}.pt`；
3. `--model` 为 `.pt`/`.yaml` 路径时，直接使用该路径。

## 输出

- 训练结果保存在 `--project/--name/`（如 `anti_uav_models/yolo26_anti_uav/`）。
- 训练完成后执行验证集评估（可用 `--skip-val` 跳过）。
- 默认导出 ONNX（可用 `--no-export` 关闭，`--no-simplify` 关闭 simplify）。
