# 无人机拍摄秸秆等农作物焚烧检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f4838c26e1bf446a89c62ffc55e3a04c.png)

## 数据集信息表![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/df112f4eb828446098597112d087eb32.png)

|项目|参数详情|
| ---- | ---- |
|数据集名称|无人机拍摄秸秆等农作物焚烧检测数据集|
|图像总数量|4500张|
|标注格式|YOLO、VOC、COCO三种标注格式|
|图像尺寸|512×512|
|类别数量|1类|
|训练集|3150张|
|验证集|900张|
|测试集|450张|
|类别统计|fire(火焰/焚烧明火)：图像数4500，标注框总数13149|
|应用场景|农田秸秆焚烧监测、森林防火、农业火情巡检、无人机低空安防、环境监管、露天焚烧识别|
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e2f896b93d824f1a96b0dc33c203748c.png)

## 数据集关键词![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e2560c72411b42a9b971d9e3982f726b.png)

`无人机航拍`、`秸秆焚烧`、`农作物明火`、`农田火情`、`露天焚烧`、`农业火灾检测`、`YOLO数据集`、`明火检测`、`环境监测`、`低空巡检`
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a9ef54ed710c48eebce9dac22b59c5e1.png)

## labels.txt（类别标签文件，直接复制）
```
fire
```

## yolo数据集配置文件 `crop_fire.yaml`
```yaml
path: ./crop_fire_dataset
train: images/train
val: images/val
test: images/test

names:
  0: fire
```

## YOLOv11简易训练代码
```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")
    results = model.train(
        data="crop_fire.yaml",
        epochs=70,
        imgsz=512,
        batch=8,
        device="cpu", #有GPU改为device=0
        workers=2,
        project="crop_fire_exp",
        name="train_fire"
    )
```

## 推理代码
```python
from ultralytics import YOLO
model = YOLO("./crop_fire_exp/train_fire/weights/best.pt")
res = model.predict("test.jpg",conf=0.25,save=True)
```


