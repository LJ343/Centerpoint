import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os

def label2color(label_idx):
    colors = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231']
    return colors[label_idx % len(colors)]

def get_bev_corners(box):
    # FLU 格式：[x, y, z, l, w, h, vx, vy, yaw]
    x, y = box[0], box[1]
    l, w = box[3], box[4] 
    yaw = box[8] 
    
    # 0度朝向 X (正前方)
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

def plot_gt(idx):
    points_path = f'check_points_{idx}.txt'
    boxes_path = f'check_boxes_{idx}.txt'
    if not os.path.exists(points_path) or not os.path.exists(boxes_path): return

    points = np.loadtxt(points_path)
    try:
        boxes = np.loadtxt(boxes_path)
        if boxes.ndim == 1: boxes = boxes.reshape(1, -1) 
    except:
        boxes = np.zeros((0, 9))

    plt.figure(figsize=(12, 12), dpi=150)
    plt.style.use('dark_background')
    
    mask = (np.abs(points[:, 0]) < 50) & (np.abs(points[:, 1]) < 50)
    filtered_points = points[mask]
    
    # 🚨 视觉魔法：为了让 X(前) 朝上显示，Y(左) 朝左显示
    # 我们把坐标轴映射为: 横轴 = -Y, 纵轴 = X
    plt.scatter(-filtered_points[:, 1], filtered_points[:, 0], s=0.5, c='white', alpha=0.3, edgecolors='none')
    
    for i, box in enumerate(boxes):
        corners = get_bev_corners(box)
        # 同样应用视觉映射：横向 -Y, 纵向 X
        plot_corners = np.column_stack((-corners[:, 1], corners[:, 0]))
        
        polygon = Polygon(plot_corners, fill=False, edgecolor=label2color(i), linewidth=2, alpha=0.8)
        plt.gca().add_patch(polygon)
        
        # 车头连线
        front_center = (corners[0] + corners[1]) / 2  
        plt.plot([-box[1], -front_center[1]], [box[0], front_center[0]], color='red', linewidth=2)

    plt.xlim(-50, 50)
    plt.ylim(-50, 50)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title(f"Driver View - Frame {idx}\n(Up: Forward(+X), Left: Left(+Y))", color='white', pad=20)
    plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    plt.savefig(f'visual_gt_{idx}.png', bbox_inches='tight', facecolor='black')
    plt.close()

if __name__ == '__main__':
    plot_gt(0)
    plot_gt(103824) # 替换你的nuScenes帧