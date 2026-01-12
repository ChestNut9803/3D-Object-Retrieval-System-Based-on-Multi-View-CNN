import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# =======================
# 1. 基本配置（路径和参数）
# =======================

# 已渲染好的 2D 图片根目录
# 结构：
#   RENDER_ROOT/train/class_name/xxx_view0.png
#   RENDER_ROOT/train/class_name/xxx_view1.png
#   ...
#   RENDER_ROOT/test/class_name/xxx_view0.png
RENDER_ROOT = r"C:\Materials\M2\3d\ModelNet10_2D"   # 和你之前的一致
IMG_SIZE    = 128
NUM_VIEWS   = 5                                      # 和渲染时保持一致

BATCH_SIZE  = 32
NUM_EPOCHS  = 15
LR          = 1e-4

# =======================
# 2. Multi-View 数据集
# =======================

class MultiViewImageDataset(Dataset):
    """
    从 RENDER_ROOT/{split}/{class}/xxx_view{0..V-1}.png 读取多视角图像，
    每个样本返回：
        views_tensor: (V, C, H, W)
        label: int
    """

    def __init__(self, root_dir, split="train", num_views=5, transform=None):
        """
        root_dir: RENDER_ROOT
        split: "train" 或 "test"
        num_views: 每个模型的视角数
        transform: 对单张图像的 transform
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.num_views = num_views
        self.transform = transform

        split_dir = self.root_dir / split
        assert split_dir.exists(), f"{split_dir} 不存在，请确认渲染路径是否正确"

        # 类别名（按照文件夹名排序）
        self.classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # 构建样本列表：[(view_paths_list, label), ...]
        self.samples = []
        for cls_name in self.classes:
            cls_dir = split_dir / cls_name
            # 找出该类别下所有 png
            png_files = sorted(list(cls_dir.glob("*.png")))
            if len(png_files) == 0:
                continue

            # 根据 base name 分组，例如：
            #   "bathtub_0001_view0.png" -> base = "bathtub_0001"
            #   "bathtub_0001_view1.png" -> base = "bathtub_0001"
            # 我们希望把同一个 base 的所有视角聚合到一起
            groups = {}
            for p in png_files:
                name = p.stem  # e.g. "bathtub_0001_view0"
                if "_view" in name:
                    base = name.split("_view")[0]
                else:
                    # 如果没有 _view 字段，就直接用全名（保险起见）
                    base = name
                groups.setdefault(base, []).append(p)

            # 对每个 base，选取/排序视角
            for base, view_paths in groups.items():
                # 排序，让 view0, view1, ... viewN 有序
                view_paths_sorted = sorted(
                    view_paths,
                    key=lambda x: int(x.stem.split("_view")[-1]) if "_view" in x.stem else 0
                )

                # 只保留至少 num_views 张图像的样本，避免残缺
                if len(view_paths_sorted) < self.num_views:
                    continue

                # 取前 num_views 张（如果更多）
                view_paths_sorted = view_paths_sorted[:self.num_views]

                self.samples.append((view_paths_sorted, self.class_to_idx[cls_name]))

        print(f"[{split}] 样本数: {len(self.samples)}, 类别数: {len(self.classes)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        view_paths, label = self.samples[idx]

        views = []
        for vp in view_paths:
            img = Image.open(vp).convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            views.append(img)  # (C, H, W)

        # stack -> (V, C, H, W)
        views_tensor = torch.stack(views, dim=0)
        label = torch.tensor(label, dtype=torch.long)
        return views_tensor, label


def mv_collate_fn(batch):
    """
    DataLoader 的 collate_fn:
        batch: List[ (views_tensor(V,C,H,W), label) ]
    输出:
        views_batch: (B, V, C, H, W)
        labels_batch: (B,)
    """
    views_list, labels_list = zip(*batch)  # unzip
    views_batch = torch.stack(views_list, dim=0)   # (B, V, C, H, W)
    labels_batch = torch.stack(labels_list, dim=0) # (B,)
    return views_batch, labels_batch


# =======================
# 3. MVCNN 模型（ResNet18 backbone + view pooling）
# =======================

class MVCNN(nn.Module):
    def __init__(self, num_classes, num_views=5, pretrained=True):
        super().__init__()
        self.num_views = num_views

        # 使用 ResNet18 作为单视图特征提取 backbone
        # 根据你的 torchvision 版本选择参数写法：
        try:
            # 新版本写法
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        except Exception:
            # 兼容旧版本
            backbone = models.resnet18(pretrained=pretrained)

        # 去掉最后的 fc 层，只保留特征提取部分
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # 输出 (B, 512, 1, 1)
        self.feat_dim = backbone.fc.in_features  # 通常是 512

        # 分类层（对 view-pooling 后的特征分类）
        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        """
        x: (B, V, C, H, W)
        """
        B, V, C, H, W = x.shape
        # 合并 batch 和 view 维度，一次性送入 backbone
        x = x.view(B * V, C, H, W)                    # (B*V, C, H, W)
        feats = self.feature_extractor(x)             # (B*V, 512, 1, 1)
        feats = feats.view(B, V, self.feat_dim)       # (B, V, 512)

        # View-Pooling：常用 max pooling 或 average pooling
        pooled, _ = torch.max(feats, dim=1)           # (B, 512)
        # pooled = torch.mean(feats, dim=1)           # 如果想用 average pooling

        logits = self.classifier(pooled)              # (B, num_classes)
        return logits


# =======================
# 4. 构建 DataLoader
# =======================

def get_mv_dataloaders(batch_size=16, num_views=5):
    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            # 多视角下是否做随机增强可以自己决定，这里只做简单增强
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5]),
        ]),
        "test": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5]),
        ]),
    }

    image_datasets = {
        split: MultiViewImageDataset(
            root_dir=RENDER_ROOT,
            split=split,
            num_views=num_views,
            transform=data_transforms[split]
        )
        for split in ["train", "test"]
    }

    # Windows 下 num_workers>0 需要放在 if __name__ == "__main__" 里（我们下面有）
    num_workers = 0  # 如果你想更快，可改为 2 或 4，看你机器情况

    dataloaders = {
        split: DataLoader(
            image_datasets[split],
            batch_size=batch_size,
            shuffle=True if split == "train" else False,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=mv_collate_fn
        )
        for split in ["train", "test"]
    }

    print(f"类别数: {len(image_datasets['train'].classes)}")
    print("类别列表:", image_datasets['train'].classes)

    return dataloaders, image_datasets["train"].classes


# =======================
# 5. 训练函数（GPU）
# =======================

def train_mvcnn(
    num_epochs=NUM_EPOCHS,
    lr=LR,
    batch_size=BATCH_SIZE,
    num_views=NUM_VIEWS
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    dataloaders, class_names = get_mv_dataloaders(batch_size=batch_size, num_views=num_views)

    model = MVCNN(num_classes=len(class_names), num_views=num_views, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_test_acc = 0.0

    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")

        # -------- Train --------
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total = 0

        for views_batch, labels in tqdm(dataloaders["train"], desc="Train", ncols=80):
            # views_batch: (B, V, C, H, W)
            views_batch = views_batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(views_batch)          # (B, num_classes)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_corrects / total
        print(f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}")

        # -------- Test --------
        model.eval()
        test_corrects = 0
        test_total = 0
        with torch.no_grad():
            for views_batch, labels in tqdm(dataloaders["test"], desc="Test ", ncols=80):
                views_batch = views_batch.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(views_batch)
                _, preds = torch.max(outputs, 1)
                test_corrects += torch.sum(preds == labels).item()
                test_total += labels.size(0)

        test_acc = test_corrects / test_total if test_total > 0 else 0
        print(f"Test  Acc: {test_acc:.4f}")

        # 保存最优模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_path = "modelnet10_mvcnn_best_gpu.pth"
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "img_size": IMG_SIZE,
                "num_views": num_views
            }, save_path)
            print(f"  -> 当前最佳模型已保存到: {save_path} (Acc={best_test_acc:.4f})")

    print(f"\n训练结束，最佳测试精度: {best_test_acc:.4f}")


# =======================
# 6. 主入口
# =======================

if __name__ == "__main__":
    # 为了 DataLoader 在 Windows 下正常工作，所有创建多进程的代码都要在这里面
    # 如果你想限制 CPU 线程数，可以在这里设置：
    # import torch
    # torch.set_num_threads(4)

    train_mvcnn()
