import pickle
import numpy as np
from collections import Counter

def check_pkl_stats(pkl_path):
    print(f"============== 正在检查 {pkl_path} ==============")
    with open(pkl_path, 'rb') as f:
        infos = pickle.load(f)
    
    print(f"✅ 总帧数: {len(infos)}")
    
    all_names = []
    box_dims = set()
    
    for info in infos:
        all_names.extend(info['gt_names'])
        if len(info['gt_boxes']) > 0:
            box_dims.add(info['gt_boxes'].shape[1])
            
    print(f"\n✅ 类别统计分布:")
    counter = Counter(all_names)
    for name, count in counter.most_common():
        print(f"  - {name}: {count} 个")
        
    print(f"\n✅ Box 维度检查 (应只输出 9): {box_dims}")
    
    # 随机抽查第一帧的具体长相
    print(f"\n✅ 首帧抽查:")
    print(f"  - 点云路径: {infos[0]['lidar_path']}")
    if len(infos[0]['gt_boxes']) > 0:
        print(f"  - 首个 Box 坐标 [x, y, z, l, w, h, vx, vy, yaw]:\n    {infos[0]['gt_boxes'][0]}")

if __name__ == '__main__':
    check_pkl_stats('data/mixed_dataset/mixed_infos_train.pkl')