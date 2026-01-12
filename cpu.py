import os
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互后端，适合脚本渲染
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import trimesh
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

import multiprocessing as mp
from pathlib import Path   # 如果你前面已经 import 过 Path 就不用加

# =======================
# 1. 基本路径配置（请根据自己的电脑修改）
# =======================

# 原始 ModelNet10 路径（包含 train/test 文件夹）
RAW_MODELNET_ROOT = r"C:\Materials\M2\3d\ModelNet10"          # TODO: 改成你自己的路径
# 渲染后的 2D 图像保存路径
RENDER_ROOT       = r"C:\Materials\M2\3d\ModelNet10_2D"       # TODO: 改成你自己的路径

# 渲染图像的尺寸
IMG_SIZE = 128

# 是否执行渲染（如果已经渲染过，可以设为 False 直接训练）
DO_RENDER = True

# 每个模型渲染多少个视角
NUM_VIEWS = 5


# =======================
# 2. 3D -> 2D 渲染部分（CPU + Windows 兼容）
# =======================

def get_views(num_views=5):
    """
    生成若干个 (elev, azim) 视角组合
    elev: 俯仰角
    azim: 方位角
    """
    views = []
    for i in range(num_views):
        elev = 20 + np.random.uniform(-10, 10)
        azim = 360.0 * i / num_views
        views.append((elev, azim))
    return views


def render_off_to_images(off_path, out_dir, base_name, views):
    """
    使用 trimesh + matplotlib 渲染一个 .off 模型为多视角 PNG 图像
    - off_path: 输入的 .off 文件
    - out_dir: 输出目录
    - base_name: 输出文件基础名（不带扩展名）
    - views: [(elev, azim), ...]
    """
    os.makedirs(out_dir, exist_ok=True)

    try:
        mesh = trimesh.load(off_path, force='mesh')
    except Exception as e:
        print(f"[WARN] Failed to load {off_path}: {e}")
        return

    # 顶点 & 面片
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    if vertices.size == 0 or faces.size == 0:
        print(f"[WARN] Empty mesh: {off_path}")
        return

    # 归一化模型：中心移到原点，缩放到 [-1, 1]
    center = vertices.mean(axis=0)
    vertices = vertices - center
    scale = np.max(np.linalg.norm(vertices, axis=1))
    if scale > 0:
        vertices = vertices / scale

    for idx, (elev, azim) in enumerate(views):
        fig = plt.figure(figsize=(2, 2), dpi=IMG_SIZE // 2)
        ax = fig.add_subplot(111, projection='3d')

        tri = Poly3DCollection(vertices[faces], linewidths=0.05)
        tri.set_edgecolor('k')
        tri.set_facecolor((0.8, 0.8, 0.8))
        ax.add_collection3d(tri)

        # 统一坐标范围
        max_range = 1.0
        for axis in 'xyz':
            getattr(ax, f'set_{axis}lim')((-max_range, max_range))

        ax.view_init(elev=elev, azim=azim)
        ax.axis('off')

        plt.tight_layout(pad=0)
        out_path = os.path.join(out_dir, f"{base_name}_view{idx}.png")
        fig.savefig(out_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)


from pathlib import Path
import os
import numpy as np
from tqdm import tqdm

def _render_worker(args):
    """
    多进程渲染的子进程函数
    args: (off_path_str, cls_out_dir_str, views)
    """
    off_path_str, cls_out_dir_str, views = args
    off_path = Path(off_path_str)
    cls_out_dir = cls_out_dir_str
    base_name = off_path.stem

    render_off_to_images(
        off_path=str(off_path),
        out_dir=cls_out_dir,
        base_name=base_name,
        views=views
    )

def render_split(split_name: str):
    """
    目录结构：
        RAW_MODELNET_ROOT / class_name / split_name / *.off
    输出：
        RENDER_ROOT / split_name / class_name / xxx_view*.png
    """
    root = Path(RAW_MODELNET_ROOT)
    if not root.exists():
        print(f"[ERROR] RAW_MODELNET_ROOT 不存在: {root}")
        return

    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    print(f"即将处理 split = [{split_name}] 的类别: {classes}")

    for cls in classes:
        cls_in_dir = root / cls / split_name
        if not cls_in_dir.exists():
            print(f"[WARN] 跳过 {cls}，没有目录: {cls_in_dir}")
            continue

        cls_out_dir = Path(RENDER_ROOT) / split_name / cls
        os.makedirs(cls_out_dir, exist_ok=True)

        off_files = sorted(list(cls_in_dir.glob("*.off")))
        print(f"[{split_name}] 类别 {cls}，模型数: {len(off_files)}")

        if len(off_files) == 0:
            continue

        # 固定视角（所有进程共享）
        np.random.seed(42)
        views = get_views(NUM_VIEWS)

        # 生成任务列表
        jobs = [
            (str(p), str(cls_out_dir), views)
            for p in off_files
        ]

        # 使用 CPU 核心数 - 1，保留一点给系统
        num_workers = max(1, mp.cpu_count() - 1)
        print(f"  -> 使用 {num_workers} 个进程进行渲染")

        # Windows 必须用 spawn，上面已经在 __main__ 里调用，不会死循环
        with mp.get_context("spawn").Pool(processes=num_workers) as pool:
            # 只为了显示进度条，结果本身不用
            for _ in tqdm(
                pool.imap_unordered(_render_worker, jobs),
                total=len(jobs),
                desc=f"{split_name}-{cls}",
                ncols=80
            ):
                pass

        print(f"  -> {cls} 渲染完成")




def run_render():
    print("开始执行 3D -> 2D 渲染（Windows + CPU）...")
    # 清理旧结果（按需）
    # 如果你不想自动清空，可以把下面两行注释掉
    if os.path.exists(RENDER_ROOT):
        print(f"清空旧的渲染目录: {RENDER_ROOT}")
        import shutil
        shutil.rmtree(RENDER_ROOT)
    os.makedirs(RENDER_ROOT, exist_ok=True)

    for split in ["train", "test"]:
        render_split(split)
    print("全部渲染完成。")


# =======================
# 3. CNN 分类模型（使用渲染后的 2D 图片）
# =======================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),   # 64 -> 32

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),   # 32 -> 16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),   # 16 -> 8
        )

        # 8x8 特征图
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_dataloaders(batch_size=64):
    """
    使用 torchvision.datasets.ImageFolder 从 RENDER_ROOT 加载数据
    路径结构需要是：
        RENDER_ROOT/train/class_name/xxx.png
        RENDER_ROOT/test/class_name/xxx.png
    """
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5]),
        ]),
        'test': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5]),
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(
            root=os.path.join(RENDER_ROOT, x),
            transform=data_transforms[x]
        )
        for x in ['train', 'test']
    }

    num_loader_workers = max(1, mp.cpu_count() // 2)  # 一半核心给 DataLoader

    dataloaders = {
        x: DataLoader(
            image_datasets[x],
            batch_size=batch_size,
            shuffle=True if x == 'train' else False,
            num_workers=num_loader_workers,
            pin_memory=False
        )
        for x in ['train', 'test']
    }
    print(f"DataLoader 使用 num_workers = {num_loader_workers}")


    class_names = image_datasets['train'].classes
    print(f"类别数: {len(class_names)}")
    print("类别列表:", class_names)

    return dataloaders, class_names


def train_model_cpu(num_epochs=10, lr=1e-3, batch_size=64):
    """
    在 CPU 上训练 CNN 模型
    """
    # 强制只用 CPU
    device = torch.device("cpu")
    print("使用设备:", device)

    dataloaders, class_names = get_dataloaders(batch_size=batch_size)

    model = SimpleCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")

        # 训练阶段
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for inputs, labels in tqdm(dataloaders['train'], desc="Train", ncols=80):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = running_corrects / total
        print(f"Train Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

        # 测试阶段
        model.eval()
        test_corrects = 0
        test_total = 0
        with torch.no_grad():
            for inputs, labels in tqdm(dataloaders['test'], desc="Test ", ncols=80):
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                test_corrects += torch.sum(preds == labels).item()
                test_total += labels.size(0)

        test_acc = test_corrects / test_total if test_total > 0 else 0
        print(f"Test  Acc: {test_acc:.4f}")

    # 训练完成，保存模型
    out_model_path = "modelnet10_cnn_cpu.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "img_size": IMG_SIZE
    }, out_model_path)
    print(f"\n训练完成，模型已保存到: {out_model_path}")


# =======================
# 4. 主入口
# =======================

if __name__ == "__main__":
    # 1) 先渲染 3D -> 2D（如果已经渲染过，可以把 DO_RENDER 设成 False）
    import torch

    torch.set_num_threads(max(1, mp.cpu_count() - 1))

    if DO_RENDER:
        run_render()
    else:
        print("跳过渲染，直接使用已有的 2D 图像。")

    # 2) 在 CPU 上训练 CNN 模型
    train_model_cpu(
        num_epochs=10,   # 可以根据机器性能调整
        lr=1e-3,
        batch_size=64
    )
