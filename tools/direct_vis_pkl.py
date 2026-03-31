import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os

def label2color(label_idx):
    colors = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231']
    return colors[label_idx % len(colors)]

def get_flu_corners(box):
    """
    你的混合 PKL 中已经统一为 FLU 格式：[x, y, z, l, w, h, vx, vy, yaw]
    FLU 定义：X向前，Y向左。0度时车头朝向 X 轴。
    """
    x, y = box[0], box[1]
    l, w = box[3], box[4] 
    yaw = box[8] 
    
    corners = np.array([
        [ l/2,  w/2],  # 左前角
        [ l/2, -w/2],  # 右前角
        [-l/2, -w/2],  # 右后角
        [-l/2,  w/2]   # 左后角
    ])
    
    rot_mat = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw),  np.cos(yaw)]
    ])
    
    rotated = corners @ rot_mat.T + np.array([x, y])
    return rotated

def load_and_plot(info, save_name):
    lidar_path = info['lidar_path']
    if not os.path.exists(lidar_path):
        print(f"❌ 找不到点云文件: {lidar_path}")
        return

    print(f"正在渲染: {lidar_path}")
    
    # ================= 核心：绝对干净的数据读取 =================
    if 'nuscenes' in lidar_path.lower() or lidar_path.endswith('.bin'):
        # 读取 nuScenes 原始点云 (RFU)
        # points_rfu = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :4]
        
        # 🚨 模拟 loading.py 里的点云旋转：RFU -> FLU
        # points = np.zeros_like(points_rfu)
        # points[:, 0] = points_rfu[:, 1]   # X_flu (前) = Y_rfu
        # points[:, 1] = -points_rfu[:, 0]  # Y_flu (左) = -X_rfu
        # points[:, 2:] = points_rfu[:, 2:]
        points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :4]
    else:
        # 读取 Custom 原始点云 (本身就是 FLU)
        with open(lidar_path, 'rb') as f:
            while True:
                if f.readline().strip() == b'DATA binary': break
            points = np.frombuffer(f.read(), dtype=np.float32).reshape(-1, 4)
    # ============================================================

    # 取出合并 PKL 里已经转换好的框
    boxes = info['gt_boxes']
    
    plt.figure(figsize=(12, 12), dpi=150)
    plt.style.use('dark_background')
    
    # 过滤点云
    mask = (np.abs(points[:, 0]) < 50) & (np.abs(points[:, 1]) < 50)
    filtered_points = points[mask]
    
    # 视觉映射：为了符合人类直觉，画图时向上表示 X(前)，向左表示 Y(左)
    plt.scatter(-filtered_points[:, 1], filtered_points[:, 0], s=0.5, c='white', alpha=0.3, edgecolors='none')
    
    for i, box in enumerate(boxes):
        corners = get_flu_corners(box)
        plot_corners = np.column_stack((-corners[:, 1], corners[:, 0]))
        
        polygon = Polygon(plot_corners, fill=False, edgecolor=label2color(i), linewidth=2, alpha=0.8)
        plt.gca().add_patch(polygon)
        
        # 画车头连线
        front_center = (corners[0] + corners[1]) / 2  
        plt.plot([-box[1], -front_center[1]], [box[0], front_center[0]], color='red', linewidth=2)

    plt.xlim(-50, 50)
    plt.ylim(-50, 50)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title(f"Direct PKL Visualization\n{save_name}\n(Up: Forward(+X), Left: Left(+Y))", color='white', pad=20)
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    plt.savefig(f'{save_name}.png', bbox_inches='tight', facecolor='black')
    plt.close()
    print(f"✅ 生成完毕: {save_name}.png")

if __name__ == '__main__':
    pkl_path = 'data/mixed_dataset/mixed_infos_train.pkl'
    print(f"============== 加载 {pkl_path} ==============")
    with open(pkl_path, 'rb') as f:
        infos = pickle.load(f)
    
    # 自动寻找一帧 Custom 和一帧 nuScenes
    custom_info = next((info for info in infos if 'custom' in info['lidar_path'].lower()), None)
    nusc_info = next((info for info in infos if 'nuscenes' in info['lidar_path'].lower()), None)
    
    if custom_info: load_and_plot(custom_info, "Direct_Check_Custom")
    if nusc_info: load_and_plot(nusc_info, "Direct_Check_NuScenes")