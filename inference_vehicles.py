"""
P2C 车辆点云补全推理脚本
使用预训练权重对真实场景车辆点云进行补全
"""
import torch
import torch.nn as nn
import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path

# 添加项目路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from tools import builder
from utils import misc
from utils.config import cfg_from_yaml_file
from utils.logger import print_log
from datasets.io import IO


def parse_args():
    parser = argparse.ArgumentParser('P2C Vehicle Point Cloud Completion Inference')

    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file (e.g., cfgs/Vehicle_inference.yaml)')
    parser.add_argument('--ckpts', type=str, required=True,
                       help='Path to pretrained model checkpoint (.pth file)')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                       help='Output directory for completed point clouds')
    parser.add_argument('--exp_name', type=str, default='vehicle_completion',
                       help='Experiment name')
    parser.add_argument('--save_vis', action='store_true', default=True,
                       help='Save visualization-friendly .pcd files')
    parser.add_argument('--save_npy', action='store_true', default=True,
                       help='Save .npy files for further processing')

    args = parser.parse_args()
    return args


def load_model(config, ckpt_path, logger):
    """加载预训练模型"""
    print_log('Loading model...', logger=logger)

    # 构建模型
    base_model = builder.model_builder(config.model)

    # 加载checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # 提取模型权重
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'base_model' in checkpoint:
        state_dict = checkpoint['base_model']
    else:
        state_dict = checkpoint

    # 处理可能的键名不匹配
    base_ckpt = {k.replace("module.", ""): v for k, v in state_dict.items()}

    # 加载权重
    incompatible = base_model.load_state_dict(base_ckpt, strict=False)

    if incompatible.missing_keys:
        print_log(f'Missing keys: {incompatible.missing_keys}', logger=logger)
    if incompatible.unexpected_keys:
        print_log(f'Unexpected keys: {incompatible.unexpected_keys}', logger=logger)

    print_log('Model loaded successfully!', logger=logger)

    return base_model


def inference(model, dataset, args, config, logger):
    """对数据集进行推理"""
    print_log('='*60, logger=logger)
    print_log('Starting inference...', logger=logger)
    print_log(f'Total samples: {len(dataset)}', logger=logger)
    print_log('='*60, logger=logger)

    # 创建输出目录
    output_dir = Path(args.output_dir) / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    partial_dir = output_dir / 'partial'
    completed_dir = output_dir / 'completed'
    partial_dir.mkdir(exist_ok=True)
    completed_dir.mkdir(exist_ok=True)

    # 设置模型为评估模式
    model.eval()
    model.cuda()

    # 推理统计
    stats = {
        'total': len(dataset),
        'success': 0,
        'failed': 0,
        'by_label': {}
    }

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc='Inferencing'):
            try:
                # 获取数据
                data = dataset[idx]
                partial = data['partial'].unsqueeze(0).cuda()  # [1, N, 3]
                file_id = data['file_id']
                label = data['label']
                filename = data['filename']

                # 模型推理
                ret = model(partial)

                # 提取补全后的点云
                if 'dense_points' in ret:
                    completed = ret['dense_points'][-1]  # 使用最后一层的输出
                elif 'rebuild_points' in ret:
                    completed = ret['rebuild_points']
                elif isinstance(ret, dict) and 'coarse' in ret and 'fine' in ret:
                    completed = ret['fine']
                else:
                    # 尝试直接使用返回值
                    completed = ret

                # 转换为numpy
                partial_np = partial.squeeze(0).cpu().numpy()  # [N, 3]
                completed_np = completed.squeeze(0).cpu().numpy()  # [M, 3]

                # 生成输出文件名
                base_name = filename.replace('.pcd', '')
                output_name = f'{base_name}_ID{file_id}_{label}'

                # 保存partial
                if args.save_vis:
                    IO.put(str(partial_dir / f'{output_name}_partial.pcd'), partial_np)
                if args.save_npy:
                    np.save(str(partial_dir / f'{output_name}_partial.npy'), partial_np)

                # 保存completed
                if args.save_vis:
                    IO.put(str(completed_dir / f'{output_name}_completed.pcd'), completed_np)
                if args.save_npy:
                    np.save(str(completed_dir / f'{output_name}_completed.npy'), completed_np)

                # 更新统计
                stats['success'] += 1
                stats['by_label'][label] = stats['by_label'].get(label, 0) + 1

                # 打印进度
                if (idx + 1) % 10 == 0:
                    print_log(f'Processed {idx+1}/{len(dataset)}: {filename} (ID={file_id}, Label={label})',
                             logger=logger)

            except Exception as e:
                print_log(f'Error processing {filename}: {str(e)}', logger=logger)
                stats['failed'] += 1
                continue

    # 打印最终统计
    print_log('='*60, logger=logger)
    print_log('Inference completed!', logger=logger)
    print_log(f'Success: {stats["success"]}/{stats["total"]}', logger=logger)
    print_log(f'Failed: {stats["failed"]}/{stats["total"]}', logger=logger)
    print_log('By label:', logger=logger)
    for label, count in sorted(stats['by_label'].items()):
        print_log(f'  - {label}: {count}', logger=logger)
    print_log(f'\nResults saved to: {output_dir}', logger=logger)
    print_log('='*60, logger=logger)

    return stats


def main():
    # 解析参数
    args = parse_args()

    # 加载配置
    config = cfg_from_yaml_file(args.config)

    # 创建logger
    logger = 'VehicleInference'
    print_log('='*60, logger=logger)
    print_log('P2C Vehicle Point Cloud Completion Inference', logger=logger)
    print_log('='*60, logger=logger)
    print_log(f'Config: {args.config}', logger=logger)
    print_log(f'Checkpoint: {args.ckpts}', logger=logger)
    print_log(f'Output directory: {args.output_dir}', logger=logger)
    print_log('='*60, logger=logger)

    # 构建数据集
    print_log('Building dataset...', logger=logger)
    dataset_config = config.dataset.test
    dataset = builder.dataset_builder(dataset_config)
    print_log(f'Dataset built: {len(dataset)} samples', logger=logger)

    if len(dataset) == 0:
        print_log('ERROR: No samples found in dataset!', logger=logger)
        print_log('Please check:', logger=logger)
        print_log(f'  - Data root exists: {dataset_config.DATA_ROOT}', logger=logger)
        print_log(f'  - CSV file exists: {dataset_config.CSV_PATH}', logger=logger)
        return

    # 加载模型
    model = load_model(config, args.ckpts, logger)

    # 执行推理
    stats = inference(model, dataset, args, config, logger)

    print_log('\n🎉 Inference pipeline completed successfully!', logger=logger)


if __name__ == '__main__':
    main()
