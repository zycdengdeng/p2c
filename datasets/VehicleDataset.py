"""
自定义车辆点云数据集 - 用于P2C补全推理
支持从单个目录加载.pcd文件，根据CSV标签过滤车辆类别
"""
import torch.utils.data as data
import numpy as np
import os
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
import data_transforms
from .io import IO
from .build import DATASETS
from utils.logger import *
import csv


@DATASETS.register_module()
class VehicleDataset(data.Dataset):
    """
    车辆点云数据集 - 用于补全推理

    数据结构：
    - 点云文件: {ID}_{timestamp}_{number}.pcd
    - 标签文件: CSV格式，包含ID和Label列
    - 过滤条件: 只加载Car, Suv, Truck, Bus类别
    """

    def __init__(self, config):
        self.data_root = config.DATA_ROOT
        self.npoints = config.N_POINTS
        self.csv_path = config.CSV_PATH
        self.target_labels = config.TARGET_LABELS  # ['Car', 'Suv', 'Truck', 'Bus']

        # 加载标签和文件列表
        self.file_list = self._build_file_list()
        self.transforms = self._get_transforms()

        print_log(f'[VehicleDataset] Total samples: {len(self.file_list)}', logger='VehicleDataset')

    def _parse_csv(self):
        """解析CSV获取ID到Label的映射"""
        id_to_label = {}

        if os.path.exists(self.csv_path):
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    id_num = int(row['ID'])
                    label = row['Label']
                    id_to_label[id_num] = label
        else:
            # 如果CSV不存在，使用硬编码的数据（根据用户提供的信息）
            print_log(f'[VehicleDataset] CSV not found: {self.csv_path}, using hardcoded labels',
                     logger='VehicleDataset')
            id_to_label = {
                1: 'Car', 2: 'Car', 3: 'Car', 4: 'Car', 5: 'Car', 6: 'Car',
                7: 'Car', 8: 'Car', 9: 'Car', 10: 'Car', 11: 'Car', 12: 'Car',
                13: 'Suv', 14: 'Car', 15: 'Suv', 16: 'Truck', 17: 'Suv', 18: 'Car',
                19: 'Non_motor_rider', 33: 'Car', 34: 'Car', 35: 'Non_motor_rider',
                38: 'Suv', 39: 'Car', 40: 'Car', 41: 'Car', 42: 'Car', 43: 'Car',
                44: 'Car', 45: 'Suv', 46: 'Car', 47: 'Tricycle', 48: 'Car',
                49: 'Car', 50: 'Car', 52: 'Motorcycle', 54: 'Suv', 55: 'Car',
                56: 'Car', 57: 'Car', 58: 'Non_motor_rider', 59: 'Car', 60: 'Car', 61: 'Car'
            }

        return id_to_label

    def _build_file_list(self):
        """构建需要补全的点云文件列表"""
        # 解析CSV获取标签映射
        id_to_label = self._parse_csv()

        # 获取目标ID（只保留车辆类别）
        target_ids = [id_num for id_num, label in id_to_label.items()
                     if label in self.target_labels]

        print_log(f'[VehicleDataset] Target vehicle IDs: {len(target_ids)} IDs',
                 logger='VehicleDataset')

        # 扫描数据目录
        file_list = []
        if not os.path.exists(self.data_root):
            print_log(f'[VehicleDataset] WARNING: Data root not found: {self.data_root}',
                     logger='VehicleDataset')
            return file_list

        for filename in sorted(os.listdir(self.data_root)):
            if not filename.endswith('.pcd'):
                continue

            try:
                # 解析文件名: ID_timestamp_number.pcd
                file_id = int(filename.split('_')[0])

                # 检查是否是目标车辆ID
                if file_id in target_ids:
                    file_path = os.path.join(self.data_root, filename)
                    label = id_to_label[file_id]

                    file_list.append({
                        'file_path': file_path,
                        'file_id': file_id,
                        'label': label,
                        'filename': filename
                    })

            except (ValueError, IndexError) as e:
                print_log(f'[VehicleDataset] Failed to parse filename: {filename}',
                         logger='VehicleDataset')
                continue

        # 统计类别分布
        label_counts = {}
        for item in file_list:
            label = item['label']
            label_counts[label] = label_counts.get(label, 0) + 1

        print_log(f'[VehicleDataset] Label distribution:', logger='VehicleDataset')
        for label, count in sorted(label_counts.items()):
            print_log(f'  - {label}: {count} files', logger='VehicleDataset')

        return file_list

    def _get_transforms(self):
        """数据预处理变换"""
        return data_transforms.Compose([{
            'callback': 'RandomSamplePoints',
            'parameters': {
                'n_points': self.npoints
            },
            'objects': ['partial']
        }, {
            'callback': 'ToTensor',
            'objects': ['partial']
        }])

    def __getitem__(self, idx):
        sample = self.file_list[idx]

        # 读取点云数据
        try:
            partial = IO.get(sample['file_path']).astype(np.float32)
        except Exception as e:
            print_log(f'[VehicleDataset] Error loading {sample["filename"]}: {e}',
                     logger='VehicleDataset')
            # 返回空点云作为fallback
            partial = np.zeros((self.npoints, 3), dtype=np.float32)

        # 数据增强/预处理
        data = {'partial': partial}

        if self.transforms is not None:
            data = self.transforms(data)

        # 添加元信息
        data['file_id'] = sample['file_id']
        data['label'] = sample['label']
        data['filename'] = sample['filename']

        return data

    def __len__(self):
        return len(self.file_list)
