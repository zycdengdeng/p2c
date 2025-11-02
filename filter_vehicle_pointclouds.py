"""
过滤出需要补全的车辆点云文件
根据ID和Label筛选 Car, Suv, Truck, Bus
"""
import os
import csv
from pathlib import Path

# 配置
CSV_PATH = "/mnt/zyc_wzh/piontTr/data_preparation/unique_id_statistics.csv"
PCD_DIR = "/mnt/zyc_wzh/dyn_merged_final_1"
OUTPUT_LIST = "/home/user/p2c/vehicle_pointclouds_to_complete.txt"

# 需要补全的类别（注意CSV中的大小写）
TARGET_LABELS = ['Car', 'Suv', 'Truck', 'Bus']

def parse_csv(csv_path):
    """读取CSV并返回符合条件的ID列表"""
    vehicle_ids = []

    # 如果CSV文件不存在，使用用户提供的数据
    if not os.path.exists(csv_path):
        print(f"⚠️  CSV文件不存在: {csv_path}")
        print("使用硬编码的标签数据...")

        # 根据用户提供的CSV内容
        id_label_map = {
            1: 'Car', 2: 'Car', 3: 'Car', 4: 'Car', 5: 'Car', 6: 'Car',
            7: 'Car', 8: 'Car', 9: 'Car', 10: 'Car', 11: 'Car', 12: 'Car',
            13: 'Suv', 14: 'Car', 15: 'Suv', 16: 'Truck', 17: 'Suv', 18: 'Car',
            33: 'Car', 34: 'Car', 38: 'Suv', 39: 'Car', 40: 'Car', 41: 'Car',
            42: 'Car', 43: 'Car', 44: 'Car', 45: 'Suv', 46: 'Car', 47: 'Tricycle',
            48: 'Car', 49: 'Car', 50: 'Car', 52: 'Motorcycle', 54: 'Suv',
            55: 'Car', 56: 'Car', 57: 'Car', 59: 'Car', 60: 'Car', 61: 'Car'
        }

        for id_num, label in id_label_map.items():
            if label in TARGET_LABELS:
                vehicle_ids.append(id_num)
    else:
        # 读取CSV文件
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                id_num = int(row['ID'])
                label = row['Label']
                if label in TARGET_LABELS:
                    vehicle_ids.append(id_num)

    return sorted(vehicle_ids)

def filter_pointclouds(pcd_dir, vehicle_ids):
    """根据ID列表过滤点云文件"""
    pcd_files = []

    if not os.path.exists(pcd_dir):
        print(f"❌ 点云目录不存在: {pcd_dir}")
        return pcd_files

    # 遍历目录中的所有.pcd文件
    for filename in sorted(os.listdir(pcd_dir)):
        if filename.endswith('.pcd'):
            # 解析文件名：ID_timestamp_number.pcd
            try:
                file_id = int(filename.split('_')[0])
                if file_id in vehicle_ids:
                    pcd_files.append(os.path.join(pcd_dir, filename))
            except (ValueError, IndexError):
                print(f"⚠️  无法解析文件名: {filename}")
                continue

    return pcd_files

def main():
    print("="*60)
    print("车辆点云过滤工具 - P2C补全任务")
    print("="*60)

    # 1. 解析CSV获取目标ID
    print("\n[1/3] 解析标签文件...")
    vehicle_ids = parse_csv(CSV_PATH)
    print(f"✅ 找到 {len(vehicle_ids)} 个车辆ID: {vehicle_ids}")

    # 统计各类别数量
    id_label_map = {
        1: 'Car', 2: 'Car', 3: 'Car', 4: 'Car', 5: 'Car', 6: 'Car',
        7: 'Car', 8: 'Car', 9: 'Car', 10: 'Car', 11: 'Car', 12: 'Car',
        13: 'Suv', 14: 'Car', 15: 'Suv', 16: 'Truck', 17: 'Suv', 18: 'Car',
        33: 'Car', 34: 'Car', 38: 'Suv', 39: 'Car', 40: 'Car', 41: 'Car',
        42: 'Car', 43: 'Car', 44: 'Car', 45: 'Suv', 46: 'Car',
        48: 'Car', 49: 'Car', 50: 'Car', 54: 'Suv',
        55: 'Car', 56: 'Car', 57: 'Car', 59: 'Car', 60: 'Car', 61: 'Car'
    }

    label_counts = {}
    for vid in vehicle_ids:
        label = id_label_map.get(vid, 'Unknown')
        label_counts[label] = label_counts.get(label, 0) + 1

    print("\n类别统计:")
    for label, count in sorted(label_counts.items()):
        print(f"  - {label}: {count}个")

    # 2. 过滤点云文件
    print(f"\n[2/3] 扫描点云目录: {PCD_DIR}")
    pcd_files = filter_pointclouds(PCD_DIR, vehicle_ids)
    print(f"✅ 找到 {len(pcd_files)} 个需要补全的点云文件")

    # 3. 保存文件列表
    print(f"\n[3/3] 保存文件列表到: {OUTPUT_LIST}")
    with open(OUTPUT_LIST, 'w') as f:
        for pcd_file in pcd_files:
            # 提取ID和label
            filename = os.path.basename(pcd_file)
            file_id = int(filename.split('_')[0])
            label = id_label_map.get(file_id, 'Unknown')
            f.write(f"{pcd_file}\t{file_id}\t{label}\n")

    print(f"✅ 文件列表已保存")

    # 显示示例
    print("\n" + "="*60)
    print("需要补全的点云文件（前10个）:")
    print("="*60)
    for i, pcd_file in enumerate(pcd_files[:10]):
        filename = os.path.basename(pcd_file)
        file_id = int(filename.split('_')[0])
        label = id_label_map.get(file_id, 'Unknown')
        print(f"{i+1}. ID={file_id:2d} [{label:5s}] {filename}")

    if len(pcd_files) > 10:
        print(f"... 还有 {len(pcd_files) - 10} 个文件")

    print("\n" + "="*60)
    print("✅ 完成！下一步可以使用这些文件进行P2C推理")
    print("="*60)

if __name__ == '__main__':
    main()
