# P2C CUDA 11.7 适配指南

## 环境信息

- **原始要求**: CUDA 11.6, PyTorch >= 1.12
- **适配目标**: CUDA 11.7
- **硬件**: NVIDIA A100-SXM4-80GB
- **Python**: 3.9
- **适配日期**: 2025-11-02

---

## 已安装的关键依赖版本

| 组件 | 版本 | 说明 |
|------|------|------|
| PyTorch | 1.13.1+cu117 | 官方支持CUDA 11.7的版本 |
| torchvision | 0.14.1+cu117 | 配套PyTorch 1.13.1 |
| PyTorch3D | 0.7.2 | 从源码编译，支持PyTorch 1.13 |
| Open3D | 0.17.0 | 更新版本（原0.9太旧） |
| CUDA | 11.7 | ✅ 验证通过 |
| Chamfer Distance | 2.0.0 | ✅ 从源码编译成功 |
| PointOps | - | ✅ 从源码编译成功 |

---

## 完整安装步骤

### 1. 创建Conda环境
```bash
conda create -n p2c python=3.9
conda activate p2c
```

### 2. 安装PyTorch (CUDA 11.7)
```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```

### 3. 解决依赖冲突
```bash
# 卸载不兼容的xformers
pip uninstall xformers -y

# 安装缺失依赖
pip install markdown>=2.6.8 protobuf>=3.19.6 werkzeug>=1.0.1 click>=8.0.1
```

### 4. 安装基础依赖
```bash
pip install argparse easydict h5py matplotlib opencv-python pyyaml scipy tensorboardX timm==0.4.5 tqdm transforms3d
```

### 5. 安装Open3D
```bash
pip install open3d==0.17.0
```

### 6. 安装PyTorch3D (从源码)
```bash
# 安装编译依赖
pip install fvcore iopath ninja

# 从GitHub安装
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.2"
```

### 7. 编译CUDA扩展
```bash
cd /home/user/p2c
bash install.sh --global
```

**注意**: 必须使用 `--global` 选项以避免conda环境中的模块加载问题。

---

## 验证安装

运行以下命令验证所有依赖：

```bash
python -c "
import sys
print('='*60)
print('P2C 环境验证 - CUDA 11.7 适配版')
print('='*60)

try:
    import torch
    print(f'✅ PyTorch: {torch.__version__}')
    print(f'✅ CUDA: {torch.version.cuda}')
    print(f'✅ CUDA Available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'✅ GPU Device: {torch.cuda.get_device_name(0)}')
except Exception as e:
    print(f'❌ PyTorch Error: {e}')
    sys.exit(1)

try:
    import pytorch3d
    print(f'✅ PyTorch3D: {pytorch3d.__version__}')
except Exception as e:
    print(f'❌ PyTorch3D Error: {e}')
    sys.exit(1)

try:
    import open3d
    print(f'✅ Open3D: {open3d.__version__}')
except Exception as e:
    print(f'❌ Open3D Error: {e}')
    sys.exit(1)

try:
    import chamfer
    print('✅ Chamfer Distance: 已加载')
except Exception as e:
    print(f'❌ Chamfer Distance Error: {e}')
    sys.exit(1)

try:
    import pointops_cuda
    print('✅ PointOps CUDA: 已加载')
except Exception as e:
    print(f'❌ PointOps Error: {e}')
    sys.exit(1)

print('='*60)
print('🎉 所有依赖安装成功！环境配置完成！')
print('='*60)
"
```

**预期输出**:
```
============================================================
P2C 环境验证 - CUDA 11.7 适配版
============================================================
✅ PyTorch: 1.13.1+cu117
✅ CUDA: 11.7
✅ CUDA Available: True
✅ GPU Device: NVIDIA A100-SXM4-80GB
✅ PyTorch3D: 0.7.2
✅ Open3D: 0.17.0
✅ Chamfer Distance: 已加载
✅ PointOps CUDA: 已加载
============================================================
🎉 所有依赖安装成功！环境配置完成！
============================================================
```

---

## 与原始版本的主要差异

| 项目 | 原始版本 | CUDA 11.7适配版本 | 说明 |
|------|---------|------------------|------|
| CUDA | 11.6 | 11.7 | 向后兼容 |
| PyTorch | >= 1.12 | 1.13.1+cu117 | 官方CUDA 11.7支持 |
| PyTorch3D | pip安装 | v0.7.2 (源码编译) | 需要匹配PyTorch 1.13 |
| Open3D | 0.9 | 0.17.0 | 更新稳定版本 |
| CUDA扩展安装 | `--user` | `--global` | 避免conda环境问题 |

---

## 常见问题

### Q1: pytorch3d编译失败
```bash
# 确保安装ninja
pip install ninja

# 检查CUDA路径
echo $CUDA_HOME
export CUDA_HOME=/usr/local/cuda-11.7
```

### Q2: CUDA扩展找不到
```bash
# 使用--global重新安装
cd /home/user/p2c
bash install.sh --global
```

### Q3: ModuleNotFoundError
```bash
# 添加到PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(python -m site --user-site)"
```

---

## 下一步使用

### 训练模型
```bash
cd /home/user/p2c
python main.py --config ./cfgs/EPN3D_models/P2C.yaml --exp_name your_exp_name
```

### 评估模型
```bash
python main.py --test --save_pred --config ./path_to_config_file/config.yaml --ckpts ./path_to_ckpt/ckpt.pth --exp_name your_exp_name
```

---

## 参考资源

- **原始论文**: [P2C: Self-Supervised Point Cloud Completion from Single Partial Clouds](https://arxiv.org/abs/2307.14726)
- **PyTorch CUDA版本**: https://pytorch.org/get-started/previous-versions/
- **PyTorch3D文档**: https://github.com/facebookresearch/pytorch3d
- **数据集下载**: 见原始README.md

---

## 致谢

本适配基于原始P2C项目 (ICCV 2023)，感谢作者提供的优秀实现。
