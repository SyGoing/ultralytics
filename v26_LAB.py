from pathlib import Path
from ultralytics import YOLO

from ultralytics.nn.modules import Focus, Conv,Detect

import torch
import torch.nn as nn
import numpy as np
import json
import cv2
import os
import argparse
import yaml
import sys

def train_yolo_pipeline(train_data="k88002_data_IR.yaml",device='0',epochs=300,img_sz=(512,640),batch_size=32):
    # 加载模型
    # model = YOLO("yolov5s.yaml")  # 加载预训练模型（推荐用于训练）
    # model._load("yolov5su.pt")
    model = YOLO('yolo11n.pt')

    # train the model and export
    results = model.train(data=train_data, epochs=epochs,imgsz=img_sz,batch=batch_size,device=device)  # 训练模型
    results = model.val()  # 在验证集上评估模型性能
    path = model.export(format="onnx",simplify=True)

def export_original(model_path):
    model = YOLO(model_path)
    path = model.export(format="onnx", simplify=True)
    print(path)

if __name__ == "__main__":
    train_yolo_pipeline(train_data="coco128.yaml",device='0',epochs=10,batch_size=8,img_sz=(512,640))
    #export_original('/home/gdb/work/model_train/detection/yolov8_update/ultralytics/runs/detect/yolov5ut_v8post/weights/best.pt')
    #train_yolo_pipeline(train_data="open-images-v7.yaml", device='1', epochs=200, batch_size=16)
    #export_model(train_path='train2',export_mode="onnx")
    #export_test()
    #export_original("yolo11n.pt")
