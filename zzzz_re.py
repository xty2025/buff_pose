from ultralytics import YOLO
import os
import glob

def check_file_matching(dataset_root, split):
    """
    检查图像文件与标签文件是否一一对应
    

    
    参数:
        dataset_root: 数据集根目录
        split: 数据集划分 (train/val/test)
    返回:
        检查是否通过
    """
    # 获取图像和标签文件路径
    img_dir = os.path.join(dataset_root, "img", split)
    label_dir = os.path.join(dataset_root, "label", split)  # 注意这里是label还是labels
    
    # 获取所有图像文件（支持常见图像格式）
    img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
    img_files = []
    for ext in img_extensions:
        img_files.extend(glob.glob(os.path.join(img_dir, ext)))
    
    # 提取图像文件名（不含扩展名）
    img_basenames = set()
    for img_path in img_files:
        img_basename = os.path.splitext(os.path.basename(img_path))[0]
        img_basenames.add(img_basename)
    
    # 获取所有标签文件
    label_files = glob.glob(os.path.join(label_dir, '*.txt'))
    
    # 提取标签文件名（不含扩展名）
    label_basenames = set()
    for label_path in label_files:
        label_basename = os.path.splitext(os.path.basename(label_path))[0]
        label_basenames.add(label_basename)
    
    # 检查差异
    missing_labels = img_basenames - label_basenames  # 有图像但无标签
    extra_labels = label_basenames - img_basenames    # 有标签但无图像
    
    # 输出检查结果
    if not missing_labels and not extra_labels:
        print(f"✅ {split}集: 所有图像与标签文件完全匹配 ({len(img_basenames)}个文件)")
        return True
    else:
        if missing_labels:
            print(f"❌ {split}集: 发现{len(missing_labels)}个图像没有对应标签:")
            for name in list(missing_labels)[:5]:  # 只显示前5个
                print(f"  - {name}")
        if extra_labels:
            print(f"❌ {split}集: 发现{len(extra_labels)}个标签没有对应图像:")
            for name in list(extra_labels)[:5]:  # 只显示前5个
                print(f"  - {name}")
        return False

def main():
    """带文件匹配检查的YOLO训练主函数"""
    # 配置参数
    config = {
        "dataset_root": "./dataset",
        "class_names": ["person", "car", "bike"],
        "yaml_path": "./dataset.yaml",
        "model": "yolov8n.pt",
        "epochs": 50,
        "batch": 8,
        "imgsz": 640,
        "device": "0",
        "project": "runs/train",
        "name": "matching_check_exp",
        "exist_ok": False
    }
    
    # 检查所有数据集划分的文件匹配情况
    splits = ["train", "val", "test"]
    all_matched = True
    
    for split in splits:
        if not check_file_matching(config["dataset_root"], split):
            all_matched = False
    
    # 如果文件不匹配，终止训练
    if not all_matched:
        print("❌ 图像与标签文件不匹配，请先修正后再训练")
        return
    
    # 创建配置文件
    with open(config["yaml_path"], "w") as f:
        f.write(f"path: {config['dataset_root']}\n")
        f.write("train: img/train\n")
        f.write("val: img/val\n")
        f.write("test: img/test\n")
        f.write("names:\n")
        for i, name in enumerate(config["class_names"]):
            f.write(f"  {i}: {name}\n")
    
    # 启动训练
    model = YOLO(config["model"])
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
    
    # 输出结果
    print(f"训练完成! 结果保存在: {results.save_dir}")

if __name__ == '__main__':
    main()