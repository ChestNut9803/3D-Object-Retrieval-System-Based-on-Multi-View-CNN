##  Introduction
[cite_start]The goal of this project is to solve the 3D object retrieval problem: finding the most similar 3D object in a database based on a given query object[cite: 6]. 

[cite_start]Directly processing 3D representations (like meshes or point clouds) is computationally expensive and complex[cite: 7, 23]. To reduce complexity, this project implements a **Multi-View CNN (MVCNN)** approach. [cite_start]We render 3D objects into 2D images from multiple viewpoints and use Convolutional Neural Networks (CNNs) to learn discriminative features[cite: 8].

##  Dataset: ModelNet10
We utilize the **ModelNet10** dataset for training and testing.

* [cite_start]**Content:** 4,899 pre-aligned shapes across 10 categories[cite: 16].
* **Split:**
    * [cite_start]**Training Set:** 3,991 shapes (~80%)[cite: 16].
    * [cite_start]**Test Set:** 908 shapes (~20%)[cite: 16].
* [cite_start]**Note:** We adopted the official train/test split provided by ModelNet10[cite: 19].

##  Methodology

### 1. From 3D to 2D (Rendering)
[cite_start]Since single viewpoints often miss geometric information, we use multi-view rendering to approximate the 3D shape[cite: 11, 25].
* [cite_start]**Preprocessing:** Load `.off` meshes using `trimesh`, extract vertices/triangles, and normalize them (center at origin, scale to unit sphere)[cite: 26].
* [cite_start]**Rendering:** Use `matplotlib`'s 3D interface to render fixed-size RGB images from multiple angles[cite: 27, 28].

### 2. Network Architecture (ResNet18 + MVCNN)
[cite_start]We chose **ResNet18** as the backbone because it is lightweight, computationally efficient, and powerful enough for $128\times128$ images[cite: 32].

* [cite_start]**Feature Extraction:** Each view is passed through a ResNet18 (pre-trained on ImageNet) to extract a 512-dimensional feature vector[cite: 33, 35]. Weights are shared across views.
* [cite_start]**Aggregation:** We perform **Max/Avg pooling** along the viewpoint dimension to fuse these features into a single global 3D shape descriptor[cite: 30, 36].
* [cite_start]**Retrieval:** The global feature serves as an embedding for similarity calculation and Top-K retrieval[cite: 37].

##  Experimental Results

### Training Performance
* [cite_start]**Accuracy:** Training accuracy increased rapidly, exceeding 0.96 after epoch 5, and stabilized near **0.99**[cite: 58].
* [cite_start]**Loss:** Training loss converged to approximately **0.03** without significant oscillation[cite: 77].

![Training Curves](path/to/your/accuracy_loss_curves.png)
*(See PDF Page 4 for charts)*

### Test Performance
* [cite_start]The test accuracy fluctuated between **0.87 and 0.93**[cite: 59].
* [cite_start]The model shows good generalization with only a slight tendency for overfitting[cite: 59].

### Retrieval Demonstration
[cite_start]Below is an example of Top-5 retrieval results for the query class "Bathtub"[cite: 81]:

| Query | Top-1 | Top-2 | Top-3 | Top-4 | Top-5 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Bathtub | Bathtub | Bathtub | Bathtub | Bathtub | Bathtub |

[cite_start]*(See PDF Page 5 for the visual results)* [cite: 82-86]

## Evaluation Metrics
[cite_start]We evaluated the retrieval performance using Precision, Recall, and F1 scores at different K values (Top-1, Top-5, Top-10)[cite: 87].
