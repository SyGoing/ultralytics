
## 1. 已完成修改介绍
	这是一个yolo26最新的工程，我希望该工程支持自定义训练图像尺寸，因此改了一下支持输入imgsz=(512,640),原来工程是仅仅支持宽高相等的训练。
	主要修改了ultralytics目录下面相关的./data  ./engine ./nn/modulse,具体修改如下：
	- data下面的augment.py base.py,对应于训练时数据入口及数据增强相关imgsz自定义宽高。
	- engine下面的trainer.py validator.py exporter.py（因为导出时我希望直接导出三个特征图，不做后处理导出）
	- nn/modulse下面的head.py，支持在导出onnx时直接导出最后三个特征图
## 2. 你的任务
    - 你可以通过git对比我改动的地方，并检查是否有遗漏。
    - 然后训练和测试的处理流程，检查潜在bug。
	- 最后给出报告，这个过程中不要修改代码，只给建议。