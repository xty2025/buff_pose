from ultralytics import YOLO

if __name__ == '__main__':
    # 加载预训练模型
    model = YOLO('yolo11n-pose.pt')
    # 开始训练
    results = model.train(
        data='camera_calibration.yaml',
        epochs=50,
        batch=16,
        device=0,
        project='buff_training',
        name='n_pretrain',
        pretrained=True,
        verbose=True,  # 启用详细日志
        val=True  # 启用验证
    )

