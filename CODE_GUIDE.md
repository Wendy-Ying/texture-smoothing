# 代码说明 · CODE GUIDE

> 这份文档逐个文件讲清楚代码在做什么、为什么这么写、怎么改。

---

## 0. 建议阅读顺序

| 顺序 | 文件 | 为什么先读它 |
|---|---|---|
| 1 | `core/image_io.py` | 全项目统一的数据约定（float32 [0,1]） |
| 2 | `core/filtering.py` | 后面三个算法都靠这里的滤波/差分原语 |
| 3 | `algorithms/rolling_guidance.py` | 最短的算法（62 行），先建立"公式 → 代码"的映射感 |
| 4 | `core/optim.py` + `algorithms/rtv.py` | 唯一的"解线性方程组"型算法 |
| 5 | `algorithms/region_covariance.py` | 最长的算法（235 行），描述子 + 非局部搜索 |
| 6 | `core/metrics.py` | 评价指标，决定你怎么看结果 |
| 7 | `algorithms/registry.py` | 算法 → UI/脚本的"登记表" |
| 8 | `app.py` | Gradio UI 与回调 |
| 9 | `scripts/*` | 数据生成、批量实验、调优、出图 |

---

## 1. 全局约定（读代码前必须知道）

```python
# 全项目内部统一：float32 在 [0, 1]，灰度 (H, W)，彩色 (H, W, 3) 且是 RGB
```

| 约定 | 说明 |
|---|---|
| dtype | 算法内部用 `float32`（RTV 求解时临时升到 `float64` 保证精度） |
| 形状 | 灰度 `(H, W)`、彩色 `(H, W, 3)`；所有函数都接受这两种，返回同样形状 |
| 颜色顺序 | **RGB**（不是 OpenCV 的 BGR） |
| 边界 | 统一 `mode="nearest"/"edge"`（复制边缘），避免零填充在图像四周造出假边缘 |
| 外部依赖 | `algorithms/` 只用 **numpy + scipy**；`core/` 再加 **Pillow**；matplotlib/gradio/pypdf 只在脚本和 UI 里用 |

**为什么不用 OpenCV**：助教环境里不一定装了 OpenCV；用 numpy/scipy 可以保证 `pip install -r requirements.txt`
在 Windows / macOS / Linux 上都能跑。代价是自己实现联合双边滤波（见 §4.2）。

---

## 2. 数据流

```
                    ┌─────────────────────────────────────────────┐
  data/*.png ──────►│ core/image_io.load_image   → float32 [0,1]  │
                    └──────────────────┬──────────────────────────┘
                                       ▼
                    ┌─────────────────────────────────────────────┐
                    │ resize_max_side / resize_to_longest_side     │
                    └──────────────────┬──────────────────────────┘
                                       ▼
                    ┌─────────────────────────────────────────────┐
                    │ algorithms/<alg>_filter(img, **params)      │
                    │   RGF: 高斯 + N 次联合双边                    │
                    │   RTV: IRLS + 稀疏线性求解                    │
                    │   RC : 区域协方差 + 非局部加权平均              │
                    └──────────────────┬──────────────────────────┘
                                       ▼
        ┌──────────────────────────────┴──────────────────────────────┐
        ▼                                                             ▼
┌───────────────────────┐                              ┌──────────────────────────┐
│ core/metrics          │                              │ core/visualize           │
│  PSNR/SSIM（有 GT）    │                              │  contact_sheet（拼图）     │
│  去纹理/结构保持（无GT）│                              │  detail_layer（纹理残差）  │
└───────────┬───────────┘                              └────────────┬─────────────┘
            ▼                                                       ▼
   results/comparison/metrics_*.csv                     results/figures/*.png
```

UI 走的是同一套：`app.py → _prepare() → algo.run() → _measure()/detail_layer()`。

---

## 3. 文件总览

| 文件 | 行数 | 职责 |
|---|---:|---|
| `app.py` | 442 | Gradio 界面：三个页签 + 回调 + CSS + 主题/语言处理 |
| `configs/params.py` | 48 | 全部路径与常量（UI 尺寸、预设名、数据集顺序…） |
| `algorithms/registry.py` | 191 | 算法登记表：参数定义、默认值、预设、统一调用入口 |
| `algorithms/rolling_guidance.py` | 62 | Rolling Guidance Filter |
| `algorithms/rtv.py` | 112 | Relative Total Variation（IRLS） |
| `algorithms/region_covariance.py` | 299 | Region Covariance 描述子 + 非局部滤波（window / kdtree 两种搜索） |
| `core/image_io.py` | 122 | 读写、缩放、色彩空间、uint8↔float |
| `core/filtering.py` | 187 | 高斯/均值、前向/中心差分、联合双边滤波 |
| `core/optim.py` | 85 | 加权 Laplacian 组装 + 稀疏求解器 |
| `core/metrics.py` | 141 | PSNR、SSIM、去纹理、结构保持、计时 |
| `core/visualize.py` | 80 | 拼图、结果特写、纹理残差可视化 |
| `scripts/make_test_data.py` | 119 | 造"结构 + 纹理"合成图（带 GT） |
| `scripts/extract_slide_images.py` | 100 | 从课件 PDF 抽取真实纹理图 |
| `scripts/run_single.py` | 79 | 单图单算法命令行 |
| `scripts/run_benchmark.py` | 162 | 批量指标表 + 计时表 |
| `scripts/make_figures.py` | 214 | 生成报告用的 5 类图 |
| `scripts/make_light_override.py` | 45 | 生成"强制浅色"CSS |
| `scripts/compare_rc_variants.py` | 173 | RC 的模型 1/2 与 kdtree 变体对比 |
| `scripts/make_failure_cases.py` | 97 | 失败案例图 |
| `scripts/tune_params.py` | 169 | 参数扫描 |
| `scripts/timing_sweep.py` | 21 | 单独的计时扫描 |
| `scripts/rebuild_all.py` | 52 | 一键重建全部结果 |
| `scripts/make_report.py` | 395 | 生成 2 页 PDF 报告 |
| `scripts/analyze_tuning.py` | 150 | Pareto 前沿 + 选档 |
| `tests/test_smoke.py` | 121 | 7 个回归测试 |

---

## 4. `core/` —— 公共工具

### 4.1 `core/image_io.py`

统一"文件 ↔ 数组"的转换，是所有模块的第一道关。

| 函数 | 作用 | 备注 |
|---|---|---|
| `load_image(path, gray=False)` | 读成 `float32 [0,1]` | 会先做 `ImageOps.exif_transpose`（手机照片方向） |
| `save_image(path, img)` | 写回 PNG，自动建父目录 | 内部先 `to_uint8` |
| `to_float(img)` / `to_uint8(img)` | dtype 转换 | `to_uint8` 用 `+0.5` 四舍五入 |
| `ensure_float01(img)` | **把任意输入归一化到 [0,1]** | 关键：Gradio 传进来的是 `uint8 [0,255]`，见 §11 的坑 2 |
| `to_gray(img)` | RGB → 亮度（Rec.601） | 只用于需要单通道的场合（指标、RC 特征） |
| `as_color(img)` | 灰度 → 三通道 | 只为了拼图时尺寸一致 |
| `resize_max_side(img, max_side)` | **只缩小**，不放大 | UI 和 benchmark 用它控制成本 |
| `resize_to_longest_side(img, size)` | **可放大可缩小** | 计时实验要"真的测到 384 px" |
| `list_images(folder)` | 列目录里的图片 | 按后缀过滤并排序 |

### 4.2 `core/filtering.py`

三个算法的公共积木。**这一层的注释最多，因为坑都在这里。**

| 函数/组 | 说明 |
|---|---|
| `pad_image(img, ry, rx, mode)` | 二维反射填充；图太小放不下时自动退化成 `edge` |
| `gaussian_blur(img, sigma)` | 直接调 `scipy.ndimage.gaussian_filter`，彩色图用 `sigma=(s,s,0)` **不跨通道平滑** |
| `box_blur(img, radius)` | `uniform_filter`，用于区域协方差的窗口均值 |
| `forward_diff_x/y` | 前向差分，最后一列/行置 0（RTV 需要） |
| `central_diff_x/y` | 中心差分，边界用单边差分（RC 的 7 维特征需要） |
| `joint_bilateral_filter(src, guidance, σs, σr, radius, stride)` | 联合双边滤波，RGF 的核心 |

**两个实现细节值得单独说：**

1. **为什么差分要按 `axis` 显式切片**（`_axis_slice`）
   `img[..., :, :-1]` 在 `(H, W, 3)` 上其实是 `img[:, :, :-1]` —— 沿**通道轴**切，不是在 x 方向切。
   彩色图上会得到"通道差"，RTV 会整体糊掉。这是实际踩到的 bug（§11 坑 1）。
   所以统一写成 `_forward_diff(img, axis=1)`，内部用 `index[axis] = slice(...)`。

2. **联合双边滤波的"偏移累加"实现**
   直接写四重循环会慢到不可用，代码用"固定偏移 → 整图向量化"：

   ```python
   for dy in offsets:            # 邻域行偏移（可 stride 抽样）
       for dx in offsets:        # 邻域列偏移
           diff = shifted_guide - guide          # (H, W, Cg)
           d2   = sum(diff**2, axis=2)           # (H, W)
           w    = exp(-(dx²+dy²)/2σs² - d2/2σr²)
           acc += w * shifted_src
           w_sum += w
   return acc / w_sum
   ```

   - 空间权重 `exp(-(dx²+dy²)/2σs²)` 是常数，直接折进循环里，省一次逐像素乘法；
   - `stride>1` 时对邻域抽样（UI 里用来换速度，默认 benchmark 用 `stride=1`）；
   - 复杂度 `O(N·(2r+1)²·C)`，`radius` 默认 `round(2.5σs)`。

### 4.3 `core/optim.py`

只有 RTV 用到，但拆出来之后 `rtv.py` 读起来就像课件上的公式。

`weighted_laplacian_2d(wx, wy, shape)`
构造 `L = Cxᵀ diag(wx) Cx + Cyᵀ diag(wy) Cy`，即图像网格上的**加权 5 点 Laplacian**。
做法是把每条边（像素 `k` 与 `k+1`）贡献的 4 个三元组都塞进 COO：

```
(k,k)=w, (k+1,k+1)=w, (k,k+1)=-w, (k+1,k)=-w
```

`make_solver(A, method="auto", tol=1e-5)`
返回一个可复用的 `b -> x` 求解器：

- `"direct"`：`spla.factorized(A.tocsc())`，**只分解一次**，三个颜色通道共用；
- `"cg"`：Jacobi 预条件共轭梯度（`M = diag(A)⁻¹`），CG 不收敛时自动退回直接法；
- `"auto"`：未知数 ≤ 30 万用直接法，否则 CG。

`make_solver` 返回闭包而不是每次传 `A`，就是为了"一次分解、多次求解"。

### 4.4 `core/metrics.py`

| 指标 | 定义 | 什么时候用 |
|---|---|---|
| `psnr(a, b)` | `10·log10(1/MSE)`，完全相同时返回 `inf` | 合成图（有 GT） |
| `ssim(a, b)` | 高斯窗（σ=1.5）+ `C1=0.01², C2=0.03²` | 合成图（有 GT） |
| `residual_energy` | `‖I−S‖ / ‖I−mean(I)‖` | 粗略看"改动了多少" |
| `texture_removal` | `1 − ‖HP(out)‖/‖HP(in)‖`，`HP = x − G₂(x)` | **无 GT**（真实图） |
| `structure_preservation` | 在"模糊过的输入"上取最强 10% 梯度做掩码，比 `mean‖∇out‖/mean‖∇in‖` | **无 GT**（真实图） |
| `edge_preservation` | 直接在最强的 10% 输入梯度上比（不做模糊） | 参考用；纹理图上会误导（见下） |

**为什么"两个无参考指标必须一起看"**：

- 只改一点点 → `texture_removal ≈ 0`，`structure_preservation ≈ 1`（什么都不做的滤波器就是 0 / 1）；
- 全图糊掉 → 前者接近 1，后者掉到 0.6 以下（Gaussian 是 0.89 / 0.65）。
- 所以**单独任何一个都能被骗**，报告里必须成对呈现（`no_reference.png` 就是并排画）。

**为什么 `structure_preservation` 要在"模糊过的输入"上取掩码**：
纹理图的"最强梯度"大多来自纹理本身；先模糊再取梯度，掩码里才是物件轮廓。
这个改动不是拍脑袋：早期版本用的是"低通相对误差"，实测**换截止频率排序会翻转**（§11 坑 4）。

### 4.5 `core/visualize.py`

| 函数 | 说明 |
|---|---|
| `to_pil(img)` | float → PIL（灰度自动转 RGB） |
| `fit_square(pil, cell)` | 等比缩放后 **letterbox** 到正方形，避免真实照片被拉伸（§11 坑 3） |
| `contact_sheet(items, cols, cell)` | 带标题的拼图；标题用 PIL 默认字体，按格宽自动调字号 |
| `detail_layer(img_in, img_out, signed=True, gain=3)` | 纹理残差图：`0.5 + gain·(I−S)`（signed）或 `gain·|I−S|` |

`detail_layer` 就是把"被去掉的那层纹理"画出来，报告里第三列就是它。

---

## 5. `algorithms/` —— 三个算法 + 登记表

### 5.1 `rolling_guidance.py`（RGF，ECCV 2014）

```python
def rolling_guidance_filter(img, sigma_s=3.0, sigma_r=0.05, n_iter=4,
                            radius=None, stride=1):
    guide = gaussian_blur(img, sigma_s)              # 第 1 步：小结构被抹掉
    for _ in range(n_iter):                          # 第 2 步：滚导
        guide = joint_bilateral_filter(src=img, guidance=guide,
                                       sigma_s=sigma_s, sigma_r=sigma_r,
                                       radius=radius, stride=stride)
    return clip(guide)
```

对应课件 W3 p.130–138：

- **第 1 步**用 `σ_s` 的高斯，把尺寸小于 `σ_s` 的结构去掉（"Scale Space Theory"）；
- **第 2 步**的联合双边滤波：`src` 永远是**原图**，`guidance` 是**上一轮输出**。
  于是"被高斯抹掉的小结构"找不到相似的引导像素，回不来；"活下来的大结构"会被重新拉清晰。

参数含义（重要）：

| 参数 | 是"尺度"还是"强度" | 实测规律 |
|---|---|---|
| `sigma_s` | **尺度**（决定多大的结构会被抹掉） | 2→5 能在几乎不掉结构的情况下把去除量从 0.28 抬到 0.56 |
| `sigma_r` | **强度** | 0.05→0.3 会把结构保持从 1.00 打到 0.51 |
| `n_iter` | 迭代次数 | 3–5 足够；再多只是变慢 |

代码里 `radius` 默认 `round(2.5·sigma_s)`——邻域半径必须随尺度走，否则 `σ_s` 大了也去不掉。

### 5.2 `rtv.py`（RTV，SIGGRAPH Asia 2012）

课件 W3 p.10–79 的公式 → 代码的完整映射：

```
能量： E(S) = Σ_p (S_p − I_p)²  +  λ Σ_p [ D_x/(K_x+ε) + D_y/(K_y+ε) ]
       D_x(p) = Σ_{q∈R(p)} g_{p,q} |∂_x S(q)|      窗口总变差
       K_x(p) = |Σ_{q∈R(p)} g_{p,q} ∂_x S(q)|       窗口内在变差
```

课件 p.25–29 把比值拆成"二次项 + 冻结权重"：

```
D_x/(K_x+ε) ≈  u_{x,q} · w_{x,q} · (∂_x S)_q²
u_{x,q} = Σ_{p∈R(q)} g_{p,q}/(K_x(p)+ε)   = G ⊛ (1/(K_x+ε))     ← 一次高斯
w_{x,q} = 1/(|(∂_x S)_q| + ε_s)                                  ← 逐像素倒数
```

于是每次迭代只要解一个稀疏线性系统（IRLS）：

```
(I + λL) s = i ,   L = Cxᵀ Ux Wx Cx + Cyᵀ Uy Wy Cy
```

代码结构（`relative_total_variation`）：

```python
for _ in range(n_iter):
    dx, dy = forward_diff_x(S), forward_diff_y(S)
    Kx, Ky = |G⊛dx|, |G⊛dy|                     # 窗口内在变差
    ux, uy = G⊛(1/(Kx+eps)), G⊛(1/(Ky+eps))     # 区域权重
    wx, wy = 1/(|dx|+eps_s), 1/(|dy|+eps_s)     # 边缘权重
    L = weighted_laplacian_2d(mean_c(ux*wx), mean_c(uy*wy), (H, W))
    A = I + lam * L
    solve = make_solver(A, method=solver)        # 一次分解
    for c in channels:                           # 三通道共用同一个 A
        S[..., c] = solve(I[..., c].ravel()).reshape(H, W)
```

参数：

| 参数 | 默认 | 含义 / 调参经验 |
|---|---|---|
| `lam` | 8e-4 | 强度；本实现的有效区间 **1e-4 ~ 3e-3**（课件写 0.015 量级，见 §11 说明） |
| `sigma` | 2.0 | 定义区域 `R(p)` 的高斯窗口；**比 λ 更敏感**，同去除量下 σ=2 通常比 σ=3 结构更好 |
| `eps` | 1e-3 | 防止 `K+ε` 为 0 |
| `eps_s` | 1e-4 | 防止 `|∂S|+ε_s` 为 0（同时决定"多小的梯度算平"） |
| `n_iter` | 4 | IRLS 轮数 |
| `share_weights` | True | 三通道权重取平均 → 一个矩阵解三个通道（快 3 倍）；False 则每通道单独解 |

输出前统一 `clip(0,1).astype(float32)`（内部用 float64）。

### 5.3 `region_covariance.py`（RC，SIGGRAPH Asia 2013）

分四步，函数一一对应：

| 步骤 | 函数 | 说明 |
|---|---|---|
| 1. 特征图 | `feature_image(gray)` | `[I, Ix, Iy, Ixx, Iyy, x/W, y/H]` —— **7 维**，坐标归一化到 [0,1] |
| 2. 区域协方差 | `region_covariances(features, patch_size, ridge)` | 对每个像素取 `k×k` 窗口算均值 μ 和协方差 C |
| 3a. 相似度模型 1 | `sigma_point_embedding(mu, cov, alpha)` | Cholesky `C=LLᵀ`，构造 sigma points，拼成 21 维向量 Ψ |
| 3b. 相似度模型 2 | `whitening_matrices(cov)` | 预计算 `C^(−1/2)`，用 Mahalanobis 距离 |
| 4. 非局部滤波 | `region_covariance_filter(...)` | `S(p) = Σ w_pq·I(q) / Σ w_pq` |

**第 2 步为什么快**：不循环窗口，而是用 `box_blur` 一次算出
`Σz`（7 通道）和 `Σzzᵀ`（28 个对称元素），再 `cov = (E[zzᵀ] − μμᵀ)·n/(n−1)`。
另做的两件事：先减全局均值（改善数值条件）、加对角 ridge（保证正定）。

**模型 1（默认）**：Ψ(C) = `[μ, s₁…s_d, s_{d+1}…s_{2d}]`，
`s_i = α√d·L_i`（L 的第 i 列），`s_{d+i} = −α√d·L_i`，权重 `exp(−‖Ψp−Ψq‖²/2σ²)`。
距离只要 21 维向量差，**便宜**，所以是默认。

**模型 2**：`d(p,q)² = (μp−μq)ᵀ C_p⁻¹ (μp−μq)`，用 `C^(−1/2)` 白化后做内积。
课件 Slide 87 写的是池化协方差 `C_p − C_q`，这里用 `C_p` 白化（保持向量化），
**属于实现选择**，报告里要写明。

**第 4 步怎么做到可跑**：`_accumulate(painter, ...)` 对邻域每个偏移调用 `painter(dy,dx)`，
后者返回**整图**的 `d²`（模型 1：21 维差；模型 2：`einsum('hwij,hwj->hwi')` 再平方和），然后加权累加。

两个性能相关实现（见 §13 的实测数字）：

- **零拷贝平移**：图像先 `pad_image(..., mode="edge")` 填充一次，之后每个偏移都用**切片（视图）**取，
  不再用 `np.ix_` 复制整图。数学上等价，输出逐像素一致，384 px 下 12 s → 2.9 s（4.1×）。
- **`backend="kdtree"`**：`_kdtree_filter()` 用 `scipy.spatial.cKDTree` 在描述子空间做全局 k-NN
  （默认 64 个邻居），跳过窗口循环。只在 `model="sigma_points"` 下可用（Mahalanobis 是逐像素度量，
  建不了一棵树）。

参数：

| 参数 | 默认 | 影响 |
|---|---|---|
| `patch_size`（k） | 11 | 描述子的空间支撑；越大越稳、越慢 |
| `search_radius`（r） | 8 | 非局部搜索半径 |
| `sigma` | 0.05 | 相似度高斯宽度；**0.05→0.15 会让去除量从 0.48 跳到 0.74**（响应很陡） |
| `stride` | 2 | 邻域抽样；1 更准但慢约 4 倍 |
| `model` | `sigma_points` | 模型 1 / 2（**两者的 σ 不可通用**，见 §6 与 README §2.12） |
| `backend` | `window` | `window` = 精确窗口；`kdtree` = 全局 k-NN（只支持模型 1） |
| `k_neighbors` | 64 | kdtree 的邻居数 |

### 5.4 `registry.py`

把"算法"变成**数据**，这样 UI 和脚本都不用写 if/else。

```python
@dataclass(frozen=True)
class Param:      # 一个可调项：key/label/default/min/max/step/integer/choices/help
@dataclass(frozen=True)
class Algorithm:  # key/name/reference/description/fn/params/presets
    def defaults(self)            -> dict
    def resolve(self, preset, **overrides) -> dict   # 预设 → 覆盖 → 默认
    def run(self, img, **params)  -> ndarray          # 过滤掉不认识的键再调用 fn
```

- `ALGORITHMS`：三个算法；
- `PRESET_NAMES = ("light","medium","strong")`；
- `get_algorithm(key)` 两者都查；`algorithm_choices()` 给单选按钮用。

`Param.default` 与 `medium` 预设**保持一致**，这样 UI 一打开滑条就是 medium 的值
（否则会出现"界面显示 1e-3、实际预设 8e-4"的不一致）。

---

## 6. `app.py` —— Gradio 界面

### 6.1 三个页签

| 页签 | 内容 | 有关键控件吗 |
|---|---|---|
| Single algorithm | 输入/示例 · smoothed · removed texture · 算法面板 | **有**（算法、预设、参数、max side） |
| Compare | 输入/示例 · 6 格对比 · 全宽表 | **没有**（固定用 `COMPARE_PRESET`） |
| About | 三个算法的说明 + 参数表 | — |

Single 页是两行：第一行三栏（输入 / smoothed / 纹理层），第二行一个圆角面板把所有算法相关控件收在一起。

### 6.2 回调是怎么接的

```python
PARAM_ORDER = [(algo_key, param_key), ...]   # 扁平化顺序，模块级常量
param_inputs = [comps[pair] for pair in PARAM_ORDER]

def _split_params(algo_key, values):         # 扁平 list → 当前算法的 dict
def _toggle(selected):                       # 只显示选中算法的参数组
def _apply_preset(selected, preset):         # 把预设值写回滑条
def run_single(image, algo_key, preset, max_size, *param_values)
def run_compare(image)

algo_radio.change(_toggle, ...)
preset_radio.change(_apply_preset, ...)
demo.load(_apply_preset, ...)                # 页面打开时也让滑条=预设值
run_btn.click(run_single, ...)
cmp_btn.click(run_compare, ...)
```

**为什么参数要扁平化**：Gradio 的事件签名是位置参数，不同算法的参数个数不同（3/3/5），
所以把所有参数按固定顺序拼成一个 list 传进去，再用 `_split_params` 还原。

### 6.3 结果展示

| 函数 | 输出 |
|---|---|
| `run_single` | `smoothed`、`removed texture`、一段 Markdown 指标 |
| `run_compare` | 6 格拼图（`contact_sheet`）、Markdown 表格 |
| `_measure` | 一行文字：`texture removed … · structure kept … · removed energy … · edge ratio …` |

`run_compare` **不接受任何参数**：内部固定 `COMPARE_PRESET`（=medium）和 `COMPARE_MAX_SIZE`（=320 px），
并在表格上方自动写一句"every method runs with its tuned medium preset"。

### 6.4 主题、CSS、语言

`ui_css(force_light)` 里都是"为了截图/排版"的样式：

| 规则 | 目的 |
|---|---|
| `footer {display:none}` + `.show-api/.settings` | 去掉 Gradio 的页脚杂项 |
| `.gradio-container {max-width:100%}` | 用满窗口宽度（默认 1152） |
| `.row-options` | 单选按钮**横向排**（默认竖排） |
| `.param-grid .form {display:grid}` | 参数滑条自适应网格（Gradio 实际是 `.param-grid > .styler > .form > 滑条`） |
| `.param-grid .form > .wide-param {grid-column: span 2}` | 两选项的 radio 占两格，避免换行 |
| `.algo-panel` | 第二行的圆角矩形面板 |
| `button.gallery-item {width/height:54px}` | 示例缩略图压成一条 |
| `.metric-line` | 指标行小字号 |

`force_light=True` 时再把 `assets/force_light.css` 拼进来 —— 那文件由 `scripts/make_light_override.py`
从 Gradio 自己生成的 `/theme.css` 里提取浅色变量、用 `!important` 钉死，**只用于截图**（深色浏览器下也能拍出白底）。

`EN_TOOLTIPS_JS` 是 `launch(js=...)` 注入的一小段脚本：Gradio 的"上传提示 / 报错标题"跟随浏览器语言，
这段用 MutationObserver 把中文的 `title` / `aria-label` / 文本节点换成英文（字典见代码）。
上传区本身则用 `gr.Image(placeholder=...)` 直接给英文。

> 试过官方的 `launch(i18n=gr.I18n(zh={...}))`，在本版本**不会下发到前端 bundle**（`/config` 里没有 i18n 字段），所以没采用。

---

## 7. `configs/params.py`

没有逻辑，全是常量——但改这里会影响所有脚本/UI。

| 常量 | 值 | 作用 |
|---|---|---|
| `ROOT` / `DATA_DIR` / `RESULTS_DIR` / `REPORT_DIR` / `SLIDES_DIR` | 路径 | 所有脚本都从这里取路径 |
| `INPUT_DIR` / `SYNTHETIC_DIR` / `REFERENCE_DIR` | 数据位置 | — |
| `SINGLE_DIR` / `COMPARISON_DIR` / `OUTPUT_DIR` / `FIGURES_DIR` | 输出位置 | — |
| `UI_MAX_SIZE = 384` | 单算法页默认最大边 | 再大 RTV/RC 会明显卡 |
| `COMPARE_ORDER` | `("rgf","rtv","rc")` | 对比时的顺序 |
| `DEFAULT_PRESET` / `REFERENCE_PRESET` | `"medium"` | UI 默认 / benchmark 存图用哪档 |
| `COMPARE_PRESET = "medium"` | 对比页固定预设 | — |
| `COMPARE_MAX_SIZE = 320` | 对比页固定尺寸 | — |

---

## 8. `scripts/`

### 8.1 `make_test_data.py` —— 造合成数据

> 真实图没有 GT，所以另做一组"结构已知"的图来算 PSNR/SSIM。

- `structure_canvas(size)`：渐变底 + 两个圆 + 两个矩形；
- `texture_mosaic(size, tile_px=3)`：3 px 彩色马赛克块（对应十字绣/马赛克的尺度）；
- `texture_noise(size)`：2×2 上采样的低频噪声 + 逐像素细噪声；
- `texture_dots(size)`：正弦条纹 + 随机点；
- `compose(structure, texture)`：`0.85·S + 0.1 + 0.9·(T − mean(T))`，纹理零均值，保证结构可见；
- 输出 `{mosaic,noise,dots}.png` 和对应的 `_gt.png`。

```powershell
python scripts/make_test_data.py --size 256
python scripts/make_test_data.py --size 512 --out data/synthetic_large   # 只给计时用
```

### 8.2 `extract_slide_images.py` —— 从课件 PDF 抽真实图

- 用 `pypdf` 读 `slides/W3-Texture smoothing.pdf`，按 `SLIDE_PAGES = {8:0, 9:0, 55:0, …}`
  取指定页的指定嵌入图；
- 转 RGB 存 `data/reference/w3_slideXXX.png`；
- 顺手清掉不在列表里的旧文件，并在 `results/figures/` 生成缩略总览；
- **需要 `pypdf`**（只在 requirements 里给这个脚本用）。

### 8.3 `run_single.py` —— 单图单算法

```powershell
python scripts/run_single.py data/synthetic/mosaic.png --algo rtv --preset strong
python scripts/run_single.py my.jpg --algo rc --set patch_size=11 --set sigma=0.25
```

- `--set key=value` 会按 `Param.integer/choices` 做类型转换（`_cast`）；
- 输出三张图：结果、纹理残差、三格拼图，外加终端里的指标。

### 8.4 `run_benchmark.py` —— 批量实验

```powershell
python scripts/run_benchmark.py --folder data/synthetic --tag synthetic --max-size 256 --no-timings
python scripts/run_benchmark.py --folder data/reference --tag reference --max-size 256 --no-timings
python scripts/run_benchmark.py --folder data/synthetic_large --max-size 256   # 计时 + 指标
```

| 函数 | 产出 |
|---|---|
| `write_metrics(...)` | `metrics_{tag}.csv`：每行 = 图 × 算法 × 预设，列含 PSNR/SSIM、`texture_removed`、`structure_preserved`、耗时、参数 |
| `write_timings(...)` | `timings.csv`：`resize_to_longest_side` 到 128/192/256/320/384 各测一次 |

有 GT 时自动找 `<stem>_gt.png`；没有就留空（真实图）。

### 8.5 `make_figures.py` —— 出图

| 函数 | 图 |
|---|---|
| `comparison_sheets(folder)` | 每张图一格拼图（输入 / GT / 5 个方法），列数按数量自适应 |
| `quality_plot(rows)` | 有 GT 的行 → PSNR/SSIM 分组柱状图 |
| `no_reference_plot(rows)` | 无 GT 的行 → 去纹理 / 结构保持双柱状图 |
| `runtime_plot(rows)` | 计时 CSV → 对数坐标折线（均值±标准差） |

`_read_all_metrics("metrics*.csv")` 会把两个数据集的 CSV 都读进来，靠"有没有 psnr"分流。

### 8.6 `make_light_override.py` —— 生成强制浅色 CSS

从 `http://127.0.0.1:7864/theme.css` 解析：

- 所有 `:root {...}` 块（浅色变量）；
- `:root.dark, :root .dark {...}` 块（深色重映射）；

把"深色里被改过、且浅色里有对应值"的 51 个变量用 `!important` 写回浅色值；
只在深色块出现的 19 个（阴影/边框/loader）写 `unset`。输出 `assets/force_light.css`。

### 8.7 `tune_params.py` —— 参数扫描

- `GRIDS`：RTV 18 组（6 λ × 3 σ）、RGF 16 组（4 σs × 4 σr）、RC 18 组（3 k × 2 r × 3 σ）；
- 每张图上跑一遍，记录 `texture_removed`、`structure_preserved`、耗时；
- 输出 `results/tuning/trials_<algo>.csv` 和 `tune_<algo>.png`（散点 + 运行时间着色）。

### 8.8 `analyze_tuning.py` —— 选档

- `pareto(rows)`：保留"不被支配"的点（更多去除 + 更好结构）；
- `pick(rows, target, tol)`：**先取最接近目标去除量**的，再在 0.01 容差内挑结构最好的
  （顺序很重要：先看结构会悄悄漂到更弱的设置）；
- 输出 `summary.csv` + `tuning_<algo>.png`（图上标出 light/medium/strong 三个选中点）。

```powershell
python scripts/tune_params.py --images 5 --max-size 224
python scripts/analyze_tuning.py --targets 0.40 0.55 0.75
```

---

### 8.9 `compare_rc_variants.py` —— RC 的两个模型 + kdtree 对比

三个变体跑同一预设（k=11/r=8/stride=2）：`model1/window`、`model2/window`（σ 单独标定到 0.4）、
`model1/kdtree`。输出 `results/comparison/rc_variants.csv`、`rc_variants_timing.csv` 和
`results/figures/rc_variants.png`（左：运行时间；右：质量柱状图）。
### 8.10 `make_failure_cases.py` —— 失败案例图

1×3 三格：RGF σs=2 在 9 px 粗纹理上（尺度太小，纹理仍在）、RTV λ=4e-3（过平滑，结构被抹掉）、
RC σ=0.3（边界糊）。输出 `results/figures/failure_cases.png`。
### 8.11 `rebuild_all.py` / `timing_sweep.py` —— 一键重建

`rebuild_all.py` 依次跑：两个数据集的 benchmark → 计时扫描 → 出图 → RC 变体 → 失败案例
→（`--report` 时）重出 PDF。`timing_sweep.py` 只是把计时那一步单独抽出来。
### 8.12 `make_report.py` —— 生成 2 页 PDF

reportlab + Arial，A4 双页；表格数字**直接读 `results/comparison/metrics_*.csv`**，
所以重跑实验后只需再跑一次这个脚本，报告数字自动更新。
顶部 `NAME` / `STUDENT_ID` 两个常量需要改成自己的。
## 9. `tests/test_smoke.py`

7 个测试，跑法：`python tests/test_smoke.py`（也可以 `pytest`）。

| 测试 | 防什么回归 |
|---|---|
| `test_filtering_preserves_constant` | 高斯/双边滤波不能改变常数图（边界处理错会出现暗边） |
| `test_laplacian_is_symmetric_psd` | Laplacian 必须对称、行和为 0 |
| `test_every_algorithm_reduces_texture_and_runs` | 三个算法都能跑、形状不变、值域 [0,1]、确实去掉了东西 |
| `test_uint8_input_matches_float_input` | **UI 传 uint8 时不能被当成 [0,1] 而全白**（§11 坑 2） |
| `test_no_reference_metrics` | 什么都不做 → 0/1；模糊 → 去纹理升高、结构保持下降 |
| `test_metrics_behave` | PSNR/SSIM 的自洽性（同图 → inf / 1.0） |
| `test_visualisation_runs` | 拼图和残差图能生成 |

---

## 10. 关键设计决策

| 决策 | 原因 | 代价 |
|---|---|---|
| 全部用 numpy/scipy，不依赖 OpenCV | 助教环境可复现 | 联合双边滤波要手写（慢一些） |
| 算法只通过 `registry.py` 暴露 | UI/脚本不用 if/else；加算法只改一处 | 多一层间接 |
| `float32 [0,1]` 单一约定 | 避免 255/1 混用（§11 坑 2） | 每次 I/O 要转换 |
| 预设按 **iso-removal** 标定 | 不同算法的"medium"必须去同样多的纹理才可比 | 需要先跑扫描 |
| RC 用"填充一次 + 切片"代替逐偏移复制 | 同样的数学、少一个数量级的拷贝 | 代码里多一层 padding 处理 |
| RTV 用 IRLS + 稀疏求解 | 直接照课件公式，结果可解释 | 比滤波类慢；λ 需要按实现标定 |
| 无参考指标成对使用 | 单指标可被"什么都不做"或"全糊掉"骗过 | 报告里要多解释一句 |
| Compare 页固定预设 | 一键对比，避免用户调出不可比的组合 | 想调参要去 Single 页 |

---

## 11. 调试记录（都是实际踩到的）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 彩色图上 RTV 把整张图糊平 | `img[..., :, :-1]` 在 `(H,W,3)` 上沿**通道轴**切片，差分变成"通道差" | 改成 `_forward_diff(img, axis=1)`，用 `index[axis]=slice(...)` |
| 2 | UI 输出全白 | Gradio `Image(type="numpy")` 给的是 `uint8 [0,255]`，而 `to_uint8` 假定输入 [0,1] → 全部 clip 成 1 | 加 `ensure_float01()` 在边界归一化 + 回归测试 |
| 3 | 真实照片在拼图里被拉变形 | `contact_sheet` 强制 `resize((cell,cell))` | 改成等比缩放 + letterbox（`fit_square`） |
| 4 | 换一个低通截止频率，方法排序就翻转 | 早期"结构误差"指标把纹理能量算进了低通带，被纹理泄漏污染 | 换成"大尺度边缘保持"（掩码来自模糊后的输入） |
| 5 | 调优后 UI 滑条仍显示旧值 | 预设只在用户点选时写回，组件默认值没跟着改 | 默认值对齐 medium + `demo.load(_apply_preset)` |
| 6 | 界面出现中文 | Gradio 自带文案跟随浏览器语言 | `gr.Image(placeholder=...)` + `EN_TOOLTIPS_JS` 兜底 |
| 7 | Model 2 输出 = 原图（`tex=0.000`） | Mahalanobis 距离尺度比 sigma-point 大 ~500 倍，`sigma=0.05` 时权重全部下溢成 0 | 两个模型各自标定 σ（Model 2 用 0.4），并写明"σ 不可通用" |
| 8 | 加了 cKDTree 反而更慢 | 默认 `stride=2` 的窗口搜索本来就只有 81 个偏移，而全局 64-NN 查询更贵 | 保留 kdtree 为可选后端，默认仍 window；真正的加速来自"零拷贝平移" |

另一个**不是 bug 但要知道**的点：本实现的 RTV 有效 λ 是 `1e-4 ~ 3e-3`，而课件写的是 0.015 量级。
原因是离散化与权重归一化的细节差异；报告里要写"λ 已按本实现标定"，不要直接对数字。

---

## 12. 如何扩展

**加一个算法（3 步）**

1. 在 `algorithms/` 新建 `my_method.py`，写一个
   `def my_method(img, **params) -> np.ndarray`（输入输出都是 float32 [0,1]）；
2. 在 `algorithms/registry.py` 里加一条 `Algorithm(key=..., name=..., params=(Param(...),...), presets={...}, fn=my_method)`；
3. 跑 `tests/test_smoke.py`，然后 `run_benchmark.py` + `make_figures.py`。
   UI 和脚本会自动看到它（`ALGORITHMS` 驱动一切）。别忘了 `algorithms/__init__.py` 的导出。

**加一个指标**

在 `core/metrics.py` 里加函数 → 在 `run_benchmark.write_metrics` 的 `rows.append({...})` 加一列
→ 图里想用就在 `make_figures.py` 加一个绘图函数。

**重新标定预设**

`tune_params.py`（扫）→ `analyze_tuning.py`（选）→ 把 `summary.csv` 的值抄进 `registry.py` 的 `presets`
→ 同步 `Param.default` → 重跑 benchmark 与 figures。

---

## 13. 常见问题

**Q：为什么 RC 曾经很慢？现在呢？**
原来的瓶颈不是算法本身，而是每个邻域偏移都用 `np.ix_` 复制整张图（81 个偏移 × 3 通道）。
换成"填充一次 + 切片取视图"后，384 px 从约 12 s 降到 **2.9 s**（4.1×，输出不变），
现在比 RGF（5.0 s）还快。cKDTree 后端也实现了，但在默认 `stride=2` 下并不更快，
只在 `stride=1` 的精确搜索里有优势。

**Q：为什么合成图上 Gaussian 的 SSIM 很高？**
合成 GT 是"平滑渐变 + 大色块"，全是低频；模糊它不吃亏。真实图含中尺度细节（十字绣轮廓），
Gaussian 的结构保持掉到 0.65。**合成数据和真实数据的结论必须分开说。**

**Q：为什么 `structure_preserved` 会大于 1？**
它比的是"输出/输入在模糊后的梯度"。滤波器去掉纹理会让原本被纹理"压平"的轮廓重新变陡，
所以比值略大于 1 是正常的（RGF 实测 1.008–1.010）。

**Q：没有 GT 怎么证明效果好？**
两件事一起做：① 成对的无参考指标（去纹理↑ / 结构保持↑）；② 把 `comparison_w3_slide*.png`
并排放出来让人看。报告里明确写"无 GT 时不做绝对质量断言"。