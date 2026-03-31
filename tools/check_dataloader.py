import torch
from det3d.torchie import Config
from det3d.datasets import build_dataset
import numpy as np

def main():
    print("============== 正在测试 DataLoader 管道 ==============")
    # 1. 加载你的配置文件
    cfg = Config.fromfile('configs/nusc/voxelnet/nusc_centerpoint_voxelnet_0075voxel_fix_bn_z.py')
    
    # 2. 强制设为单卡模式测试
    cfg.data.train.samples_per_gpu = 1
    
    # 3. 构建数据集 (这会走通你所有的 pipeline: Load, Preprocess, Voxelization)
    dataset = build_dataset(cfg.data.train)
    
    print(f"✅ Config 构建的数据集总长度: {len(dataset)}")
    
    # 4. 抽取两帧测试 (一帧可能来自 custom，一帧可能来自 nuscenes)
    # 我们故意抽头尾的数据，大概率能覆盖两个数据集
    test_indices = [0, len(dataset) - 1]
    
    for idx in test_indices:
        print(f"\n--- 抽取第 {idx} 帧 ---")
        try:
            # 1. 跑通 DataLoader 获取处理好的点云
            data = dataset[idx]
            points = data['points']  
            
            # 🚨 核心修复：绕开 Pipeline，直接从数据集底层抓取最原始的标注框
            info = dataset._nusc_infos[idx]
            gt_boxes = info['gt_boxes'] 
            gt_names = info['gt_names']
            
            print(f"✅ 点云加载成功! Shape: {points.shape} (必须是 [N, 4])")
            print(f"✅ 包含真实物体数量: {len(gt_boxes)}")
            print(f"✅ 帧内类别: {np.unique(gt_names)}")
            
            # 导出供可视化
            np.savetxt(f'check_points_{idx}.txt', points[:, :3], fmt='%.4f')
            np.savetxt(f'check_boxes_{idx}.txt', gt_boxes, fmt='%.4f')
            print(f"已导出第 {idx} 帧供可视化！")
            
        except Exception as e:
            print(f"❌ 第 {idx} 帧读取崩溃! 报错信息: {e}")

if __name__ == '__main__':
    main()