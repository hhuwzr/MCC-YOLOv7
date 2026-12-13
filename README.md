# MCC-YOLOv7 结构实现

## 已实现

- 改进 Bneck，一半通道直连，另一半进行特征变换，拼接后混洗。
- ECA 通道注意力。
- P2/P3/P4 三尺度输出，步长分别为 4、8、16。
- CARAFE 内容感知上采样，使用归一化重组核聚合邻域特征。
- 自上而下、自下而上的多尺度融合和 CBAM。
- 每尺度三个 anchor 槽位的预测头，输出原始 logits。

## 运行

Python 3.9 或更高版本，在项目目录执行。

```bash
python -m pip install -r requirements.txt
python demo.py --size 128
python demo.py --size 160 --classes 2
```

CARAFE 的 unfold 实现便于理解，高分辨率训练时显存开销较大。

## 后续训练接入

模型输出格式为 `[batch, anchors, height, width, 5 + classes]`，末维依次预留框参数、objectness 和类别 logits。实际训练还需配置数据集、anchor 尺寸、目标分配、边框回归损失、分类损失及 objectness 损失，推理需添加框解码与 NMS。可结合 YOLOv7 原项目的数据管线和检测损失完成这些部分，接入时须检查输出接口并遵守其许可证。


## 参考

- [YOLOv7 官方工程](https://github.com/WongKinYiu/yolov7)
- [CARAFE 论文](https://arxiv.org/abs/1905.02188)
- [CBAM 论文](https://arxiv.org/abs/1807.06521)
- [ECA-Net 论文](https://arxiv.org/abs/1910.03151)
