import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms, models
import matplotlib.pyplot as plt

# =======================
# 0. 基本配置（保持和训练时一致）
# =======================

RENDER_ROOT = r"C:\Materials\M2\3d\ModelNet10_2D"   # 渲染好的 2D 图像根目录
IMG_SIZE    = 128
NUM_VIEWS   = 5                                      # 渲染时用了 5 个视角

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", DEVICE)


# =======================
# 1. Multi-View 数据集（和训练时逻辑保持一致）
# =======================

class MultiViewImageDataset(Dataset):
    """
    从 RENDER_ROOT/{split}/{class}/xxx_view{0..V-1}.png 读取多视角图像，
    每个样本返回：
        views_tensor: (V, C, H, W)
        label: int
    """

    def __init__(self, root_dir, split="test", num_views=5, transform=None):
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
            png_files = sorted(list(cls_dir.glob("*.png")))
            if len(png_files) == 0:
                continue

            groups = {}
            for p in png_files:
                name = p.stem  # e.g. "bathtub_0001_view0"
                if "_view" in name:
                    base = name.split("_view")[0]
                else:
                    base = name
                groups.setdefault(base, []).append(p)

            for base, view_paths in groups.items():
                view_paths_sorted = sorted(
                    view_paths,
                    key=lambda x: int(x.stem.split("_view")[-1]) if "_view" in x.stem else 0
                )
                if len(view_paths_sorted) < self.num_views:
                    continue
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

        views_tensor = torch.stack(views, dim=0)      # (V, C, H, W)
        label = torch.tensor(label, dtype=torch.long)
        return views_tensor, label


# =======================
# 2. MVCNN 模型（加了 return_feat，用于检索特征）
# =======================

class MVCNN(nn.Module):
    def __init__(self, num_classes, num_views=5, pretrained=True):
        super().__init__()
        self.num_views = num_views

        try:
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
        except Exception:
            backbone = models.resnet18(pretrained=pretrained)

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])  # (B,512,1,1)
        self.feat_dim = backbone.fc.in_features

        self.classifier = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x, return_feat: bool = False):
        """
        x: (B, V, C, H, W)
        return_feat=True 时返回 (logits, pooled_feat(512))
        """
        B, V, C, H, W = x.shape
        x = x.view(B * V, C, H, W)
        feats = self.feature_extractor(x)           # (B*V, 512, 1, 1)
        feats = feats.view(B, V, self.feat_dim)     # (B, V, 512)

        pooled, _ = torch.max(feats, dim=1)         # (B, 512)
        logits = self.classifier(pooled)            # (B, num_classes)

        if return_feat:
            return logits, pooled
        else:
            return logits


# =======================
# 3. 加载模型和测试集
# =======================

def load_model_and_dataset():
    # 1) 加载 checkpoint
    ckpt_path = "modelnet10_mvcnn_best_gpu.pth"
    assert os.path.exists(ckpt_path), f"找不到权重文件: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    class_names = ckpt["class_names"]
    num_views = ckpt.get("num_views", NUM_VIEWS)

    # 2) 构建模型，并加载权重
    model = MVCNN(num_classes=len(class_names), num_views=num_views, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    # 3) 构建 test dataset（不需要 DataLoader，逐个样本提特征即可）
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5]),
    ])

    test_dataset = MultiViewImageDataset(
        root_dir=RENDER_ROOT,
        split="test",
        num_views=num_views,
        transform=test_transform
    )

    return model, test_dataset, class_names


# =======================
# 4. 提取所有测试样本的特征（descriptor）
# =======================

def extract_all_features(model, dataset):
    """
    对 test 集里的每个模型：
        输入多视角 -> MVCNN -> 得到一个 512 维特征
    返回:
        feats:  (N, 512)
        labels: (N,)
    """
    all_feats = []
    all_labels = []

    for i in tqdm(range(len(dataset)), desc="Extracting features"):
        views, label = dataset[i]                   # (V,C,H,W), scalar
        views = views.unsqueeze(0).to(DEVICE)       # (1,V,C,H,W)
        label = label.item()

        with torch.no_grad():
            _, feat = model(views, return_feat=True)  # (1,512)
        all_feats.append(feat.squeeze(0).cpu().numpy())
        all_labels.append(label)

    feats = np.stack(all_feats, axis=0)             # (N,512)
    labels = np.array(all_labels, dtype=np.int64)   # (N,)
    print("特征矩阵 shape:", feats.shape)
    return feats, labels


# =======================
# 5. 检索相关函数：Top-K、指标计算、可视化
# =======================

def retrieve_topk(norm_feats, query_idx, K=5):
    """
    norm_feats: (N,D)，已经做过 L2 归一化
    query_idx:  查询样本索引
    返回: Top-K 的样本索引
    """
    query = norm_feats[query_idx]                  # (D,)
    sims = norm_feats @ query                      # (N,)
    sims[query_idx] = -np.inf                      # 不和自己比
    topk_idx = np.argsort(-sims)[:K]
    return topk_idx


def evaluate_retrieval(feats, labels, Ks=(1, 5, 10)):
    """
    计算每个 K 下的平均 Precision@K / Recall@K / F1@K
    """
    N, D = feats.shape
    # L2 归一化
    norm_feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    results = {}
    for K in Ks:
        Ps, Rs, F1s = [], [], []
        for i in range(N):
            topk = retrieve_topk(norm_feats, i, K)
            correct = np.sum(labels[topk] == labels[i])
            total_same = np.sum(labels == labels[i]) - 1  # 去掉自己

            P = correct / K
            R = correct / total_same if total_same > 0 else 0.0
            F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0.0

            Ps.append(P)
            Rs.append(R)
            F1s.append(F1)

        results[K] = {
            "precision": float(np.mean(Ps)),
            "recall": float(np.mean(Rs)),
            "f1": float(np.mean(F1s)),
        }

    return results


def visualize_retrieval_example(dataset, feats, labels, class_names,
                                query_idx=10, K=5, save_path=None):
    """
    可视化一个 query 的 Top-K 检索结果：
        第 1 行：query 的多视角
        后面每一行：Top-1, ..., Top-K 的多视角，标记 ✓ / ✗
    """
    num_views = dataset.num_views
    norm_feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    topk_idx = retrieve_topk(norm_feats, query_idx, K=K)

    fig = plt.figure(figsize=(3 * num_views, 3 * (K + 1)))

    # --- 画 Query ---
    query_paths, q_label = dataset.samples[query_idx]
    for v in range(num_views):
        img = Image.open(query_paths[v]).convert("RGB")
        ax = fig.add_subplot(K + 1, num_views, v + 1)
        ax.imshow(img)
        ax.axis("off")
        if v == 0:
            ax.set_title(f"QUERY: {class_names[q_label]}", fontsize=10)

    # --- 画 Top-K ---
    for rank, idx in enumerate(topk_idx, start=1):
        paths, lb = dataset.samples[idx]
        correct = (lb == q_label)
        for v in range(num_views):
            img = Image.open(paths[v]).convert("RGB")
            ax = fig.add_subplot(K + 1, num_views, rank * num_views + v + 1)
            ax.imshow(img)
            ax.axis("off")
            if v == 0:
                title = f"Top-{rank}: {class_names[lb]} "
                title += "✓" if correct else "✗"
                ax.set_title(title, fontsize=10,
                             color=("green" if correct else "red"))

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        print(f"检索可视化已保存到: {save_path}")
    else:
        plt.show()


# =======================
# 6. 主流程：加载模型 -> 提特征 -> 评价 -> 可视化
# =======================

if __name__ == "__main__":
    model, test_dataset, class_names = load_model_and_dataset()

    feats, labels = extract_all_features(model, test_dataset)
    np.save("test_feats.npy", feats)
    np.save("test_labels.npy", labels)

    metrics = evaluate_retrieval(feats, labels, Ks=(1, 5, 10))
    print("\n=== Retrieval Metrics (test set) ===")
    for K, m in metrics.items():
        print(f"Top-{K}: "
              f"P={m['precision']:.4f}, "
              f"R={m['recall']:.4f}, "
              f"F1={m['f1']:.4f}")

    # 可视化一个示例 Query（你可以改成别的索引）
    query_idx = 10
    print(f"\n可视化 Query 索引 = {query_idx} 的 Top-{5} 检索结果 ...")
    visualize_retrieval_example(
        test_dataset, feats, labels, class_names,
        query_idx=query_idx, K=5,
        save_path=f"retrieval_query_{query_idx}.png"
    )
