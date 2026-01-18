"""
ONNX to OpenVINO IR 格式转换脚本
将 ONNX 模型转换为 OpenVINO 的 .xml 和 .bin 格式
用于 Intel NUC 部署
"""
import os
import subprocess
from pathlib import Path
# ==================== 配置参数 ====================
# 修改这里的路径即可
onnx_model_path = "E:\\机器学习下\\ultralytics-main\\buff_training\\n_pretrain16\\weights\\best.onnx"          # 输入 ONNX 模型路径
output_dir = 'model_path-best.pt'          # 输出目录
precision = "FP32"                     # 精度: FP32, FP16, INT8 (默认 FP32)
input_shape = "[1,3,640,640]"          # 输入形状 (可选，通常自动推断)
# ===================================================
def convert_onnx_to_openvino(onnx_path, output_dir, precision="FP32", input_shape=None):
    """
    将 ONNX 模型转换为 OpenVINO IR 格式    
    参数:
        onnx_path (str): 输入的 ONNX 模型路径
        output_dir (str): 输出目录
        precision (str): 精度 - FP32, FP16, INT8
        input_shape (str): 输入形状 (可选)
    返回:
        tuple: (xml_path, bin_path)
    """
    onnx_path = Path(onnx_path)
    output_dir = Path(output_dir)
    # 检查输入文件
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 文件不存在: {onnx_path}")
    if onnx_path.suffix != '.onnx':
        raise ValueError(f"不支持的格式: {onnx_path.suffix}，请提供 .onnx 文件")
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    # 生成输出文件名
    model_name = onnx_path.stem
    print("=" * 60)
    print("📦 OpenVINO IR 模型转换")
    print("=" * 60)
    print(f"📁 输入 ONNX: {onnx_path}")
    print(f"📂 输出目录: {output_dir}")
    print(f"⚙️  精度: {precision}")
    print("-" * 60)
    # 构建 mo 命令
    # 注意：需要先安装 openvino-dev: pip install openvino-dev
    cmd = [
        "mo",
        f"--input_model={str(onnx_path)}",
        f"--output_dir={str(output_dir)}",
        f"--model_name={model_name}",
    ]
    
    # 添加可选参数
    if precision in ["FP16", "INT8"]:
        cmd.append(f"--compress_to_{precision.lower()}")
    
    if input_shape:
        cmd.append(f"--input_shape={input_shape}")
    
    print(f"🔄 执行命令: {' '.join(cmd)}")
    print("-" * 60)
    
    try:
        # 执行转换
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        
        # 验证输出文件
        xml_path = output_dir / f"{model_name}.xml"
        bin_path = output_dir / f"{model_name}.bin"
        
        if xml_path.exists() and bin_path.exists():
            print("-" * 60)
            print("✅ 转换成功！")
            print(f"📄 IR 模型 (XML): {xml_path}")
            print(f"💾 权重文件 (BIN): {bin_path}")
            print("=" * 60)
            return str(xml_path), str(bin_path)
        else:
            raise FileNotFoundError("转换失败，未生成输出文件")
    
    except subprocess.CalledProcessError as e:
        print(f"❌ 转换失败!")
        print(f"错误: {e.stderr}")
        raise
    except FileNotFoundError:
        print("❌ 未找到 'mo' 命令")
        print("请先安装 OpenVINO: pip install openvino-dev")
        raise


def main():
    """主函数"""
    try:
        xml_path, bin_path = convert_onnx_to_openvino(
            onnx_path=onnx_model_path,
            output_dir=output_dir,
            precision=precision,
            input_shape=input_shape if input_shape else None
        )
        
        print("\n✨ 模型已准备好用于 Intel NUC 部署")
        print(f"   使用以下文件进行推理:")
        print(f"   - XML 模型文件: {xml_path}")
        print(f"   - BIN 权重文件: {bin_path}")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        exit(1)


if __name__ == '__main__':
    main()
