"""
PT to ONNX 格式转换脚本
"""
from pathlib import Path
from ultralytics import YOLO
# ==================== 配置参数 ====================
# 修改这里的路径即可
model_path = "E:\\机器学习下\\ultralytics-main\\buff_training\\n_pretrain16\\weights\\best.pt"              # 输入 PT 模型路径
output_dir = 'model_path-best.pt'                    # 输出目录 (None 表示与模型同目录)
opset = 12                           # ONNX opset 版本
simplify = True                      # 是否简化模型
# ===================================================
def convert_pt_to_onnx(model_path, output_dir=None, opset=12, simplify=True):
    """
    将 PT 格式模型转换为 ONNX 格式
    参数:
        model_path (str): 输入的 PT 模型路径
        output_dir (str): 输出目录，默认为模型所在目录
        opset (int): ONNX opset 版本，默认为 12
        simplify (bool): 是否简化 ONNX 模型，默认为 True
    
    返回:
        str: 导出的 ONNX 模型路径
    """
    # 解析模型路径
    model_path = Path(model_path)   
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    if model_path.suffix != '.pt':
        raise ValueError(f"不支持的格式: {model_path.suffix}，请提供 .pt 文件")
    
    # 设置输出目录
    if output_dir is None:
        output_dir = model_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 输入模型: {model_path}")
    print(f"📂 输出目录: {output_dir}")
    print(f"⚙️  ONNX opset: {opset}")
    print(f"🔧 简化模型: {simplify}")
    print("-" * 50)
    
    # 加载模型
    print("🔄 加载模型中...")
    model = YOLO(str(model_path))
    
    # 导出为 ONNX
    print("⏳ 转换为 ONNX 格式...")
    exported_path = model.export(
        format='onnx',
        imgsz=640,
        opset=opset,
        simplify=simplify,
        device=0,
        half=False,
        dynamic=False,
        batch=1
    )
    
    # 移动到指定输出目录
    output_path = output_dir / Path(exported_path).name
    if output_path != Path(exported_path):
        Path(exported_path).rename(output_path)
    
    print("-" * 50)
    print(f"✅ 转换完成！")
    print(f"💾 ONNX 模型已保存至: {output_path}")
    
    return str(output_path)


def main():
    convert_pt_to_onnx(
        model_path=model_path,
        output_dir=output_dir,
        opset=opset,
        simplify=simplify
    )


if __name__ == '__main__':
    main()
