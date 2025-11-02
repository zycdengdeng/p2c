# P2C 车辆点云补全推理指南

## 📊 数据说明

### 你的数据结构
```
/mnt/zyc_wzh/dyn_merged_final_1/
  ├── 1_1742877034618_6.pcd     # ID=1, Label=Car
  ├── 2_1742877036141_1.pcd     # ID=2, Label=Car
  ├── 9_1742877043043_1.pcd     # ID=9, Label=Car
  ├── 16_1742877042066_5.pcd    # ID=16, Label=Truck
  └── ...

/mnt/zyc_wzh/piontTr/data_preparation/unique_id_statistics.csv
  ID,Label
  1,Car
  2,Car
  ...
```

### 补全目标
- **Car**: 32个点云文件
- **Suv**: 6个点云文件
- **Truck**: 1个点云文件
- **总计**: 39个需要补全的车辆点云

---

## 🚀 使用步骤

### 步骤1: 下载预训练权重

从以下地址下载P2C预训练模型：

- **Google Drive**: https://drive.google.com/file/d/1Cj2E2bhx7WsKxg1FMBysJajt4xIL8PD4/view?usp=sharing
- **WeiYun**: https://share.weiyun.com/2th1qD9z

下载后放到项目目录，例如：
```bash
mkdir -p /home/user/p2c/pretrained
# 将下载的模型放到这里，假设文件名为 p2c_pretrained.pth
```

---

### 步骤2: 激活环境

```bash
conda activate p2c
cd /home/user/p2c
```

---

### 步骤3: 运行推理

```bash
python inference_vehicles.py \
    --config cfgs/Vehicle_inference.yaml \
    --ckpts /home/user/p2c/pretrained/p2c_pretrained.pth \
    --output_dir ./inference_results \
    --exp_name vehicle_completion_test \
    --save_vis \
    --save_npy
```

**参数说明**:
- `--config`: 配置文件路径
- `--ckpts`: 预训练模型路径
- `--output_dir`: 输出目录
- `--exp_name`: 实验名称
- `--save_vis`: 保存可视化的.pcd文件
- `--save_npy`: 保存.npy文件供后续处理

---

### 步骤4: 查看结果

推理完成后，结果保存在：
```
./inference_results/vehicle_completion_test/
  ├── partial/              # 输入的不完整点云
  │   ├── *.pcd
  │   └── *.npy
  └── completed/            # 补全后的点云
      ├── *.pcd
      └── *.npy
```

---

## 📝 输出文件命名规则

每个点云会生成两个文件：

**原始文件**: `9_1742877043043_1.pcd` (ID=9, Label=Car)

**输出文件**:
- Partial: `9_1742877043043_1_ID9_Car_partial.pcd`
- Completed: `9_1742877043043_1_ID9_Car_completed.pcd`

---

## 🔍 可视化结果

### 使用Open3D可视化

```python
import open3d as o3d

# 加载partial和completed点云
partial = o3d.io.read_point_cloud("partial/xxx_partial.pcd")
completed = o3d.io.read_point_cloud("completed/xxx_completed.pcd")

# 设置不同颜色
partial.paint_uniform_color([1, 0, 0])    # 红色 - 输入
completed.paint_uniform_color([0, 1, 0])  # 绿色 - 补全

# 可视化
o3d.visualization.draw_geometries([partial, completed])
```

### 使用CloudCompare
```bash
# 打开CloudCompare并加载.pcd文件进行对比
cloudcompare partial/xxx_partial.pcd completed/xxx_completed.pcd
```

---

## ⚙️ 配置文件说明

### cfgs/dataset_configs/Vehicle.yaml
```yaml
NAME: VehicleDataset
N_POINTS: 2048                # 采样点数
DATA_ROOT: /mnt/zyc_wzh/dyn_merged_final_1  # 点云目录
CSV_PATH: /mnt/zyc_wzh/piontTr/data_preparation/unique_id_statistics.csv  # 标签文件
TARGET_LABELS: ['Car', 'Suv', 'Truck', 'Bus']  # 要补全的类别
```

### cfgs/Vehicle_inference.yaml
```yaml
dataset:
  test:
    _base_: cfgs/dataset_configs/Vehicle.yaml

model:
  NAME: P2C
  num_group: 64
  group_size: 32
  n_points: 2048
  # ... 其他模型参数
```

---

## 🔧 自定义配置

### 修改采样点数
编辑 `cfgs/dataset_configs/Vehicle.yaml`:
```yaml
N_POINTS: 4096  # 从2048改为4096
```

### 只补全特定类别
编辑 `cfgs/dataset_configs/Vehicle.yaml`:
```yaml
TARGET_LABELS: ['Car']  # 只补全Car类别
```

### 修改输入数据路径
编辑 `cfgs/dataset_configs/Vehicle.yaml`:
```yaml
DATA_ROOT: /your/custom/path
CSV_PATH: /your/custom/csv/path
```

---

## 🐛 常见问题

### Q1: "No samples found in dataset"
**原因**: 数据路径不正确或CSV文件找不到

**解决**:
```bash
# 检查路径是否存在
ls /mnt/zyc_wzh/dyn_merged_final_1
ls /mnt/zyc_wzh/piontTr/data_preparation/unique_id_statistics.csv

# 如果路径不对，修改 cfgs/dataset_configs/Vehicle.yaml
```

### Q2: CUDA out of memory
**解决**: 减少batch size或采样点数
```yaml
# 在 cfgs/Vehicle_inference.yaml 中
total_bs: 1  # 已经是最小了

# 或者减少采样点数
N_POINTS: 1024  # 从2048改为1024
```

### Q3: 预训练权重加载失败
**检查**:
```bash
# 确认checkpoint文件存在
ls -lh /home/user/p2c/pretrained/p2c_pretrained.pth

# 确认文件不是损坏的
file /home/user/p2c/pretrained/p2c_pretrained.pth
```

### Q4: 补全效果不好
**原因**: 预训练权重是在合成数据上训练的，真实场景存在域差异

**建议**:
1. **先可视化结果**，看具体哪里不好
2. **考虑微调**：用你的数据微调模型（如果有完整点云ground truth）
3. **调整参数**：修改`mask_ratio`等参数
4. **后处理**：对补全结果进行滤波、去噪等后处理

---

## 📊 性能预期

### 推理速度
- **A100 GPU**: ~10-20个点云/秒
- **RTX 3090**: ~5-10个点云/秒
- **总耗时**: 39个点云约4-8秒

### 内存占用
- **GPU**: ~2-4GB (取决于采样点数)
- **CPU**: ~2-4GB

---

## 🔄 批量推理脚本

如果你有多个目录需要处理：

```bash
#!/bin/bash
# batch_inference.sh

CHECKPOINT="/home/user/p2c/pretrained/p2c_pretrained.pth"
CONFIG="cfgs/Vehicle_inference.yaml"

# 处理多个数据目录
for DATA_DIR in /mnt/zyc_wzh/dyn_merged_final_*; do
    EXP_NAME=$(basename $DATA_DIR)

    echo "Processing: $DATA_DIR"

    # 修改配置文件中的DATA_ROOT（需要临时配置）
    # 或者直接传递参数

    python inference_vehicles.py \
        --config $CONFIG \
        --ckpts $CHECKPOINT \
        --output_dir ./inference_results \
        --exp_name $EXP_NAME \
        --save_vis \
        --save_npy

    echo "Completed: $EXP_NAME"
done
```

---

## 📚 下一步

### 如果效果满意
- 批量处理所有数据
- 将补全结果用于下游任务（检测、跟踪等）

### 如果效果不满意
1. **收集完整点云数据**（ground truth）
2. **微调模型**：
   ```bash
   python main.py \
       --config cfgs/Vehicle_finetune.yaml \
       --finetune_model /path/to/pretrained.pth \
       --exp_name vehicle_finetune
   ```
3. **数据增强**：对输入点云进行旋转、缩放等增强

---

## 📞 需要帮助？

如果遇到问题：
1. 检查环境是否正确配置（参考`CUDA_11.7_SETUP.md`）
2. 查看日志输出定位问题
3. 检查数据路径和格式
4. 确认预训练权重正确加载

---

## ✅ 完整流程检查清单

- [ ] CUDA 11.7环境配置完成
- [ ] 预训练权重已下载
- [ ] 数据路径配置正确
- [ ] CSV标签文件存在
- [ ] conda环境已激活
- [ ] 运行推理脚本
- [ ] 检查输出结果
- [ ] 可视化验证效果

---

**祝你补全顺利！** 🚗🚙🚚
