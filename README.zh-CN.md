# ROAS 5800 作业一 · 纹理平滑（Texture Smoothing）

把三个低层视觉算法（**Rolling Guidance Filter / Relative Total Variation / Region Covariance**）
集成进一个 Gradio 界面，并在同一批图上做定量对比。

| 文档 | 内容 |
|---|---|
| `README.zh-CN.md` | 本文件：总览、实验、结果、提交 |
| `CODE_GUIDE.md` | 逐文件代码讲解（怎么读、怎么改） |
| `report/report.pdf` | 2 页报告（成品） |

截止 **2026-10-31 23:59**。

---

## 1. 交付内容与作业要求对照

| 作业要求 | 状态 | 位置 |
|---|---|---|
| 2–3 个低层视觉算法代码 | ✅ 3 个，纯 NumPy/SciPy | `algorithms/` |
| 一个 UI 代码 | ✅ Gradio，三个页签 | `app.py` |
| Report（PDF ≤ 2 页） | ✅ A4 两页 | `report/report.pdf` |
| Slides（背景/动机/算法/对比/缺点） | ⬜ 只有大纲 | `slides/outline.md` |
| 命名打包 + 邮件提交 | ⬜ 待做 | 见 §9 |

---

## 2. 快速开始

```powershell
cd D:\courses\26fall\ROAS5800\project1

# 启动界面（http://127.0.0.1:7860）
.venv\Scripts\python.exe app.py
# 深色系统下想保持浅色（截图用）：加 --force-light

# 单张图跑一个算法
.venv\Scripts\python.exe scripts\run_single.py data\reference\w3_slide056.png --algo rtv --preset medium

# 跑测试
.venv\Scripts\python.exe tests\test_smoke.py
```

依赖已装在 `.venv`（`pip install -r requirements.txt` 可在别处重建）。

---

## 3. 目录结构

```
project1/
├── app.py                  Gradio UI（单算法 / 对比 / 说明）
├── requirements.txt
├── README.zh-CN.md  README.md  CODE_GUIDE.md
├── assets/force_light.css  截图用的强制浅色主题（脚本生成）
├── algorithms/             registry + RGF + RTV + Region Covariance
├── core/                   image_io / filtering / optim / metrics / visualize
├── configs/params.py       路径与常量
├── scripts/                数据生成、benchmark、调优、出图、报告、一键重建
├── data/
│   ├── synthetic/          3 组合成图（带结构 GT）
│   ├── synthetic_large/    同名 512 px，只用于计时
│   ├── reference/          7 张课件真实图
│   └── inputs/             作者自己的图（test.jpg）
├── results/
│   ├── comparison/         metrics_*.csv、timings.csv、rc_variants*.csv、33 张结果图
│   ├── figures/            17 张报告/PPT 用图
│   ├── tuning/             52 组参数扫描 + 选档结果
│   ├── ui/                 4 张 UI 截图
│   └── single/             run_single.py 输出目录
├── report/                 report.pdf / report_fig1.png / outline.md
├── slides/outline.md
└── tests/test_smoke.py     7 个回归测试
```

---

## 4. 三个算法

| 算法 | 出处 | 一句话 | 主要缺点 |
|---|---|---|---|
| **RGF** | Zhang et al., ECCV 2014 | 高斯抹掉小结构，再用"上一轮输出"当引导做联合双边滤波，把大结构滚回来 | 单尺度：`σs` 选小了粗纹理去不掉 |
| **RTV** | Xu et al., SIGGRAPH Asia 2012 | 以"窗口总变差 / 窗口内在变差"为惩罚，用 IRLS 解稀疏线性系统 | 全局优化，强档会把结构一起抹掉 |
| **Region Covariance** | Karacan et al., SIGGRAPH Asia 2013 | 7 维特征区域的协方差作描述子，在邻域内做非局部加权平均 | 会把物件边界糊掉；σ 响应很陡 |

两两实现要点：RGF 的联合双边滤波手写（不依赖 OpenCV）；RTV 用 5 点 Laplacian + 稀疏分解，
三通道共用一次分解；RC 的窗口统计用 box filter（O(1)/像素），并提供两种搜索后端（见 §8）。

---

## 5. 实验设计

**数据**

| 集合 | 数量 | GT | 用途 |
|---|---|---|---|
| `data/synthetic` | 3 组（256 px） | ✅ 结构图 | PSNR / SSIM |
| `data/reference` | 7 张课件真实图 | ❌ | 无参考指标 + 视觉对比 |
| `data/inputs` | 1 张（手绘插画） | ❌ | 同上 |

**指标**

- 有 GT：PSNR、SSIM。
- 无 GT：`texture_removed`（高通能量被去掉的比例，越大越好）与
  `structure_preserved`（大尺度边缘的梯度比，越接近 1 越好）。两者必须成对看——
  一个什么都不做的滤波器会得到 0 / 1。

**参数调优（iso-removal）**
调优前三个"medium"档分别去掉 0.52 / 0.64 / 0.83 的纹理，根本不可比。于是扫了 **52 组**配置
（5 张图、224 px），对目标去除量 **0.40 / 0.55 / 0.75** 各取"最接近目标且结构保持最好"的一组：

| 算法 | light | medium | strong |
|---|---|---|---|
| RGF | `σs=3, σr=0.05` | `σs=3, σr=0.10` | `σs=4, σr=0.20` |
| RTV | `λ=3e-4, σ=3` | `λ=8e-4, σ=2` | `λ=2e-3, σ=3` |
| RC | `k=9, r=8, σ=0.05` | `k=11, r=8, σ=0.05` | `k=7, r=8, σ=0.15` |

（完整扫描见 `results/tuning/`，图见 `tuning_{rgf,rtv,rc}.png`。）

---

## 6. 结果（medium 档）

**A. 7 张课件真实图**（均值）

| 方法 | 去除纹理↑ | 结构保持↑ | 时间(s) |
|---|---|---|---|
| RGF | 0.521 | **0.993** | 3.51 |
| RTV | **0.541** | 0.924 | 2.45 |
| RC | 0.459 | 0.955 | **1.72** |

**B. 3 组合成图**（均值）

| 方法 | PSNR↑ | SSIM↑ |
|---|---|---|
| **RGF** | **23.26** | 0.806 |
| RTV | 22.29 | **0.846** |
| RC | 20.86 | 0.601 |

**C. 自己那张手绘插画**：RGF 0.545/0.999、RTV 0.517/0.985、RC 0.261/0.997
（`results/figures/comparison_test.png`）。肉眼上这张图 RTV 最干净，但指标给 RGF 略高的结构保持——
说明单靠指标不够，并排对比是最终依据。

**四条结论**

1. **同量去纹理时 RGF 结构保持最好**（0.993），RC 其次（0.955），RTV 最低（0.924）。
2. **强档差距最大**：RTV 掉到 0.71（轮廓被抹），RGF / RC 仍有 0.83–0.84。
3. **合成图和真实图排序会反过来**：合成图 RTV 的 SSIM 最高（0.846）、RC 最低（0.601）；
   真实图却是 RGF 最好。原因是合成 GT 是纯低频结构，越平滑越占便宜。
4. **时间**：本次 CPU 上 RC < RTV < RGF；绝对秒数随机器负载浮动，排序稳定。

---

## 7. 界面

三个页签：

1. **Single algorithm** —— 上传/示例 → 选算法与预设 → 调参 → 输出 `smoothed` 与
   `removed texture` 两张图 + 指标。
2. **Compare** —— 一键跑三个算法（固定用调优后的 medium 预设），输出 6 格对比图与结果表；
   **没有任何参数控件**。
3. **About** —— 三个算法的出处、参数默认值与范围。

界面全英文（Gradio 自带文案也被覆盖），截图时用 `--force-light` 固定浅色。
4 张截图在 `results/ui/`。

---

## 8. 验证与已知限制

| 项目 | 结果 |
|---|---|
| 单元测试 | 7 个全过（`tests/test_smoke.py`） |
| 代码编译 | 28 个 .py 全部通过 |
| 报告 | `pypdf` 校验 2 页，Poppler 渲染逐页目检 |
| 数据记录 | 99 条（27 合成 + 63 课件 + 9 自己的图） |

**算法本身的限制**（slides 的 drawbacks 页用 `failure_cases.png`）：

- **RGF 单尺度**：`σs` 是尺度选择器；9 px 的粗纹理配 `σs=2` 几乎去不掉。
- **RTV 过平滑**：`λ=4e-3` 会把结构整块抹掉。
- **RC 边界糊**：`σ=0.3` 时物件轮廓被拉糊。

**方法学上的限制**：

- 无参考指标只是 proxy，会奖励"更锐"的输出，必须配并排对比。
- RTV 的 λ 与课件量级不同（本实现 1e-4–3e-3），已按实现重新标定。
- 两个 RC 相似度模型的距离尺度差约 500 倍，σ 不可通用（Model 2 需 σ≈0.4）。

**性能优化**：RC 原来是每个邻域偏移复制整张图，改成"填充一次 + 切片取视图"后
384 px 从约 12 s 降到约 3 s（输出逐像素一致）；另提供 `backend="kdtree"` 可选后端，
但只在 stride=1 的精确搜索下有优势。

---

## 9. 提交清单

```
[ ] 把 report/report.pdf 里的 NAME / STUDENT_ID 换成自己的（改 scripts/make_report.py 顶部两个常量后重跑）
[ ] 做 slides（按 slides/outline.md，14 页）
[ ] 打包命名：studentID-yourName-HW1.zip
[ ] 压缩包内不要有 .venv/、__pycache__/
[ ] 邮件发给 RA：schen691@connect.hkust-gz.edu.cn 或 wli318@connect.hkust-gz.edu.cn
```

---

## 10. 一键重建

```powershell
# 全部：两个 benchmark + 计时 + 出图 + RC 变体 + 失败案例 + PDF
.venv\Scripts\python.exe scripts\rebuild_all.py --report

# 只重跑实验与图
.venv\Scripts\python.exe scripts\rebuild_all.py --quick

# 单项
.venv\Scripts\python.exe scripts\run_benchmark.py --folder data\reference --tag reference --max-size 256 --no-timings
.venv\Scripts\python.exe scripts\make_figures.py
.venv\Scripts\python.exe scripts\make_report.py
```

各脚本的详细说明见 `CODE_GUIDE.md` §8。