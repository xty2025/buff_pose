from ultralytics import YOLO
import os
def main():
    """使用预定义数据集结构的YOLO训练主函数"""
    # 配置参数 - 根据实际情况修改
    config = {
        # 数据集配置（已预先存在的结构）
        "dataset_root": "./dataset",  # 数据集根目录
        "class_names": ["person", "car", "bike"],  # 替换为你的实际类别
        "yaml_path": "./dataset.yaml",  # 数据集配置文件路径
        
        # 模型配置
        "model": "yolov8n.pt",  # 模型权重文件
        
        # 训练参数
        "epochs": 50,
        "batch": 8,
        "imgsz": 640,
        "device": "0",  # 0表示GPU，"cpu"表示使用CPU
        
        # 输出配置
        "project": "runs/train",
        "name": "predefined_dataset_exp",
        "exist_ok": False
    }
    
    # 验证数据集目录是否存在
    required_paths = [
        os.path.join(config["dataset_root"], "img", "train"),
        os.path.join(config["dataset_root"], "img", "val"),
        os.path.join(config["dataset_root"], "img", "test"),
        os.path.join(config["dataset_root"], "label", "train"),
        os.path.join(config["dataset_root"], "label", "val"),
        os.path.join(config["dataset_root"], "label", "test")
    ]
    
    # 检查所有必要路径
    all_exists = True
    for path in required_paths:
        if not os.path.exists(path):
            print(f"错误: 路径不存在 - {path}")
            all_exists = False
    
    if not all_exists:
        print("请检查数据集结构是否符合要求")
        return
    
    # 创建并写入数据集配置文件（仅基于已有结构）
    with open(config["yaml_path"], "w") as f:
        f.write(f"path: {config['dataset_root']}\n")
        f.write("train: img/train\n")
        f.write("val: img/val\n")
        f.write("test: img/test\n")
        f.write("names:\n")
        for i, name in enumerate(config["class_names"]):
            f.write(f"  {i}: {name}\n")
    
    print(f"已创建数据集配置文件: {config['yaml_path']}")
    
    # 加载模型
    print(f"加载模型: {config['model']}")
    model = YOLO(config["model"])
    
    # 启动训练
    print("开始训练...")
    results = model.train(
        data=config["yaml_path"],
        epochs=config["epochs"],
        batch=config["batch"],
        imgsz=config["imgsz"],
        device=config["device"],
        project=config["project"],
        name=config["name"],
        exist_ok=config["exist_ok"]
    )    
    # 输出训练结果
    print("训练完成!")
    print(f"训练结果保存在: {results.save_dir}")
    print(f"mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)'):.4f}")

if __name__ == '__main__':
    main()
    