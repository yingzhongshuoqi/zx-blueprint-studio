# 《诛仙绘境》ZX Blueprint Studio — 底层拟合缺陷根因诊断与四支柱矢量重构架构设计

> **文档定位**：本文档系统性梳理 `zx-vision` 与 `zx-solver` 在 Round 3 / Round 4 实测中暴露的底层算法退化实证与四大数学/几何根因，总结原作者旧项目 (`D:\Allcodes\诛仙世界蓝图生成器`) 的可继承精华与摒弃项，并给出面向 `1280×960` 画布、`1..400` 图层、20 官方纯实色（`Transparency = 100`）、8 官方形状的全新 **纯 Rust + `wgpu` Compute Shader（RTX 4090 加速 + 核显/CPU 同构回退）四支柱重构方案**。
> **合规约束**：全程遵循《诛仙世界》官方 V1 蓝图协议；零内置 `.onnx` 模型权重、零硬编码密钥。

---

## 1. Round 3 → Round 4 定量退化实证与肉眼结构对照

### 1.1 定量指标退化总表（`eval_round3` vs `eval_round4/metrics_summary.json`）

Round 4 为强行压低多边形比例，将 `ellipse_pct` 从 Round 3 的 `26.3%–61.1%` 激进拉高到 `85.6%–100.0%`（`FineCarve` 折纸用例 `d619d6e9` 亦从 `28.4%` 拉高至 `59.4%`）。然而在**缺乏 $G^1$ 轮廓链规划与 GPU 连续梯度优化**的前提下，单纯封禁多边形不仅未能变平滑，反而导致全测试集前景保真度全面倒退：

| 测试用例 (`Case`) | 椭圆占比 (`R3 → R4`) | 颜色数 (`R3 → R4`) | 前景 PSNR vs 原图 (`R3 → R4`) | 前景 SSIM vs 原图 (`R3 → R4`) | 前景 Edge-F1@2px vs 原图 (`R3 → R4`) | 前景 PSNR vs 色稿 (`R3 → R4`) | Round 4 典型肉眼与结构退化实证 (`project.json` & 渲染预览) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `0ebf15fc_keep_smooth_master` | `56.1% → 99.2%` | `8 → 8` | `17.06 → 16.13` (`-0.93`) | `0.833 → 0.839` | `0.725 → 0.744` | `17.16 → 17.53` | 猫耳沦为块状灰杂团；大爱心云朵凸包化；`BgMode::Keep` 误触发 `die_cut_border: 15`；`roi_highlight = 0` |
| `0ebf15fc_trans_smooth_artisan` | `61.1% → 96.1%` | `7 → 7` | `16.39 → 13.34` (`-3.05`) | `0.836 → 0.814` | `0.650 → 0.595` | `15.98 → 13.29` | 透明底外缘失真，大爱心边缘被圆形椭圆啃噬，前景 ΔE2000 从 `9.58` 恶化至 `13.18` |
| `21ad9f66_keep_smooth_master` | `45.7% → 97.5%` | `8 → 9` | `14.98 → 13.84` (`-1.14`) | `0.777 → 0.733` | `0.741 → 0.671` | `17.15 → 15.79` | **`364329 (5 灰绿)` 高达 66 层**，人物外围包裹一圈宽灰豆绿脏光环；四角几何星芒畸变 |
| `4cb56b46_trans_smooth_master` | `46.4% → 99.5%` | `4 → 5` | `15.28 → 14.87` (`-0.41`) | `0.825 → 0.819` | `0.739 → 0.714` | `16.36 → 16.20` | **`364329 (5 灰绿)` 高达 122 层**（灌满白发阴影与眼白）；`poster_ornament: 26` 误锁碎块；随机碎片 163 层 |
| `d619d6e9_trans_carve_master` | `28.4% → 59.4%` | `6 → 7` | `15.56 → 13.96` (`-1.60`) | `0.821 → 0.791` | `0.764 → 0.690` | `17.04 → 16.16` | 折纸直边锐角被圆椭圆钝化；**误触发 `die_cut_border: 15` 与 `native_heart: 4`**（锁死外套）；`364329` 达 81 层 |
| `gojo_keep_smooth_master` | `26.3% → 85.6%` | `6 → 7` | `20.19 → 17.33` (`-2.86`) | `0.935 → 0.917` | `0.929 → 0.882` | `21.86 → 22.00` | 眼罩深灰褶皱面积缩水 `34%`（`9943 → 6519 px`）且被抹平；`precision_sculpt: 226` 堆满随机碎片 |
| `whale_keep_smooth_master` | `45.8% → 98.5%` | `7 → 7` | `20.03 → 19.53` (`-0.50`) | `0.913 → 0.912` | `0.892 → 0.898` | `24.40 → 25.24` | **左侧拼接灰竖条重现**；**双颊粉腮红 `roi_blush = 0` 全灭**；金属盆沿断裂、头发冒出 3 颗黑点 |

> **关键观察**：Round 4 的 `gojo` 与 `0ebf15fc_trans` 前景 PSNR 分别暴跌 **`-2.86 dB`** 与 **`-3.05 dB`**，折纸用例 `d619d6e9` 前景 Edge-F1@2px 从 `0.764` 跌至 `0.690`。这证明**仅靠在局部启发式上增减形状白名单（Round 3 放开多边形 → 轮廓刺角；Round 4 硬切椭圆 → 云朵钝化与崩塌）属于典型的“拆东墙补西墙”**，必须重构底层视觉编译与几何拟合范式。

---

## 2. 四大核心根因的数学、几何与源码级深度剖析

### 根因一：盲目“EDT 峰值贪心 + 70%–75% 随机蒙特卡洛碎片堆砌”，缺乏矢量轮廓与遮挡树分解

1. **EDT 局部内接圆贪心导致“月牙残差 → 云朵凹凸 / 糖葫芦串”**：
   - 在 `crates/zx-solver/src/vector_decomp.rs` 的 `fit_smooth_primitive` 中，每次均从当前未覆盖连通域的欧氏距离变换（Euclidean Distance Transform, EDT）最大峰值出发拟合最大内接椭圆。
   - **几何矛盾**：对于弯曲发束、月牙衣领、凹角爱心等非凸区域，最大内接椭圆 $\mathcal{E}_0$ 与原始边界 $\partial\Omega$ 在凹侧或弯弧两端必然产生**曲率不匹配的弯月形残差** $\Omega \setminus \mathcal{E}_0$。后续迭代继续在该窄弯残差的 EDT 峰值放置小圆/小椭圆 $\mathcal{E}_1, \mathcal{E}_2, \dots$ 时，两个独立最大内接圆的交界处满足一阶切线不连续（$C^0$ 尖点折入），连续叠压后形成**波浪形云朵凸包 / 糖葫芦串**（`0ebf15fc` 大爱心、`21ad9f66` 马尾、`whale` 尾鳍）。
2. **70%–75% 的预算耗散于盲目随机采样**：
   - Round 4 统计显示，Stage 3A (`pipeline.rs::add_best_solid_append`) 与 Stage 3B/4 (`pipeline.rs::insert_depth_aware_solid`) 共生成了 **`270–301` 层（占 400 层预算的 67.5%–75.3%）随机候选椭圆 (`solid_fill` / `precision_sculpt`)**。
   - 没有边界切线方向约束与多层次遮挡意识的随机椭圆搜索，在 `400` 层有限预算下既无法收敛出长弧连续曲率，又在 `d619d6e9` 等直边折纸风上直接钝化了锐角顶点与直线斜边。
3. **`seed_lineart_regions` 刚性直线段引发肘部折角与断线**：
   - `vector_decomp.rs::seed_lineart_regions` 按 PCA 主轴将连续细线等分切为 `1..=3` 段并硬编码发射 `SHAPE_RECT`（矩形直线棍）。在曲率较大的圆弧或闭合环（如 `whale` 金属盆顶环、`0ebf15fc` 猫耳、`gojo` 能量弧）上，分段直线弦近似圆弧的矢高误差（sagitta）与分段端点转角直接表现为**肘部折角、阶梯虚线与黑点缝隙**；而 `pipeline.rs::insert_paired_carved_thin_line` 仅在末尾随机补充 `8–18` 对，无法修复已固化的骨架折角。
4. **`compute_region_angularity` 误伤长弧与折纸直边**：
   - Round 3 因未区分弯曲端角与真正直边多边形，将高曲率细弧误判为 `angular`（导致 `gojo` 73.7% 硬角多边形）；Round 4 引入 `bow_curve_frac` 压低 `angularity` 时又未约束 `long_edge_score`，反把拥有显著直线段的折纸面错误降为曲线，陷入两难。

### 根因二：`5 灰绿 (364329)` 错色瘟疫与抗锯齿过渡带未解混 (`zx-vision/src/cel_compiler.rs`)

1. **错误的颜色引导规则（绿色通道反超蓝色通道）**：
   - 在 `crates/zx-vision/src/cel_compiler.rs:248-265` 中，Round 4 引入了 `allow_cool_sage_for_ice_blue` 规则：凡满足 `L* >= 74.0, b* <= -4.0, C* <= 25.0` 的浅冷蓝像素（如 `4cb56b46` 冰蓝发影 `[181, 208, 240]`、`21ad9f66` 浅天蓝描边、`d619d6e9` 浅蓝阴影），被导向 **`5 灰绿` (`[164, 202, 182]`)**，同时对 `17 象牙白` 施加 `+900` 惩罚、对 `10 碧青` 施加 `+360` 惩罚。
   - **色度学根因**：`5 灰绿 [164, 202, 182]` 的绿蓝通道差为 **`G - B = +20`**（CIELAB `a* ≈ -16.8`, `b* ≈ +5.9`，属于偏黄绿的鼠尾草豆绿），而动漫白发阴影/浅天蓝的物理特征是 **`B >= G`**（`b* < 0`）。强行将 `b* < 0` 的冷蓝映射至 `b* > 0, G > B` 的 `5 灰绿`，直接导致 `21ad9f66`（66 层）、`4cb56b46`（122 层）、`d619d6e9`（81 层）满屏泛起肮脏的灰绿光环与发块。
2. **抗锯齿过渡带未在连通域切分前执行线性解混（Edge Unmixing）**：
   - 高分辨率插画在强轮廓（如深蓝/炭黑描边 `#1F2623`）与高光亮区（如象牙白 `#EEF7F2` 或肤色）交界处天然存在 `1–3 px` 抗锯齿半混合像素：
     $$\mathbf{C}_{\text{mix}} = (1 - \alpha)\mathbf{C}_A + \alpha \mathbf{C}_B, \quad \alpha \in (0, 1)$$
   - 这段连接黑与白/浅蓝与白/粉与白的欧氏线段中点恰好穿过低饱和中灰区（如 `[115, 124, 123]` 烟灰或 `[164, 202, 182]` 灰绿）。在未解混之前直接做像素量化与连通域切分，会产生大量 `1–3 px` 细窄夹心带，既生成了刺眼的异色光环，又吞噬了大量贴纸层数。

### 根因三：`depth_planner` 白发误判 `Frame`、模切白边误触发与原生爱心/装饰件锁死

1. **白发外环满足空心包围框条件，被误判为 `SemanticGroup::Frame`**：
   - 在 `crates/zx-vision/src/depth_planner.rs:842-851` 中，判定逻辑仅检查 `!reg.is_lineart && encloses_face && reg.area >= 3_800 && touches_outer_bg_strongly && bbox_fill <= 0.38 && (rec.base_idx == 17 || is_pink_rgb)`。
   - **几何实锤**：长白发（`0ebf15fc`, `21ad9f66`, `d619d6e9`）天然呈倒 U 形包裹面部，且其包围盒填充率 `bbox_fill` 恰好落在 `0.25..0.38` 之间、色彩为 `17 象牙白`！于是整片白发主体被误判为 `SemanticGroup::Frame`，并进一步在 `pipeline.rs:3844` 触发 **`die_cut_border: 15`**——连原本明确设定 `BgMode::Keep`（保留原背景，不加模切边）的 `0ebf15fc` 和折纸用图 `d619d6e9` 都被强行塞入 15 张巨型纯白椭圆底板，挤占预算并彻底破坏轮廓！
2. **图标与装饰件误判锁死优化通道**：
   - `extract_native_hearts` 仅靠局部对称性与外接框启发式，在 `d619d6e9` 上把玫红/粉色折纸外套三角片误判为 4 层 `native_heart`，并调用保护逻辑将其优化权重清零，使外套无法在后续阶段修正形状；而在真正存在 4 颗带黑边描边双层粉白爱心的 `0ebf15fc` 上，又因 `dark_touch > 22%` 阻断导致 3 颗主爱心漏检。
   - `extract_l0_background_and_ornaments` 对与主体相连或边缘贴靠人物的碎色块缺乏严格的“四向全背景隔离”门控，在 `4cb56b46` 上误将 26 块头发/衣服边缘碎块锁定为 `poster_ornament`。

### 根因四：高语义局部特征被抹杀与 GPU 连续梯度算力闲置

1. **微弱但关键的语义特征遭多级管线“连环击杀”**：
   - **权重比例失衡**：原有 `OptCanvas` 仅给五官/腮红赋予 `4.0..18.0×` 权重，面对周边数万像素大色块时梯度被完全淹没（对比原作者 `prepare_cel_data.py` 对眼/高光赋予 `85..135×`、嘴 `66×`）。
   - **前景占比阈值误杀与 `prune_dead_layers` 剪枝**：`whale` 的 `//` 粉色腮红在居中放大后单条面积超出 `280 px` 阈值或因全画布分母占比过低被踢出 `canonical_indices`，导致 `roi_blush = 0`；`OptCanvas::from_draft` 在 `in_detail_roi` 内以原图亮度 `lum >= 136` 覆写了 `draft` 的浅棕微笑线，直接擦除 `d619d6e9` 嘴线；`global_joint_refine` 未锁定 `roi_sclera` / `roi_pupil`，导致 `4cb56b46` 眼白被涂成碧青、高光可见度归零进而被 `prune_dead_layers` 删除；`gojo` 眼罩 `18 烟灰` 褶皱也在色稿阶段缩水 `34%`（`9943 → 6519 px`）后被炭黑大椭圆吞平。
   - **`whale` 左侧拼接灰竖条**：`matting.rs` 在 `BgMode::Keep` 下仅清理极暗黑边，未检出低方差均匀拼接灰柱。
2. **GPU (`wgpu`) 仅做离散枚举、同步栅栏过重，未发挥可微连续拟合能力**：
   - 现有的 `crates/zx-solver/src/wgpu_sdf.rs` 主要提供离散候选池的 `eval_candidates_batch` 与 `eval_batch_sufficient_stats`，优化阶段仍依赖 CPU 上按离散步长尝试坐标微调（或逐贴纸提交 `GpuCanvasSession`）。不仅缺乏亚像素连续 SDF 解析梯度（无法让多张椭圆自动贴合曲线切线、无法让多边形精准对齐折纸斜边），而且每次微调都要往返同步 GPU 栅栏，造成大量 PCIe 与 `poll(Wait)` 延迟。

### 1.4 Round 6 退化复盘与紧急架构纠偏（为什么必须回归并超越 `生成器.html` 核心引擎）

- **实测对照反差**：Round 6 中 `zx-vision` 产出的 `draft_cel` 已具备极佳的边缘保持（Edge-F1 达 **`0.755..0.942`**），然而 `zx-solver` 最终出图却依然丢失面部微细节、出现大面积异色吞噬块与局部伪影，根本症结在于求解阶段偏离了经实战验证的原生拟合架构：
  1. **舍本逐末的冷启动启发式 (`vector_decomp.rs`)**：强行用“EDT 骨架链 + 局部补丁堆叠”替代原作者在 `app/本地重绘/生成器.html` 中经过千图验证的 **`simplifyStructure + portraitFeatures/smallEyeParts/faceMarks + fitSmooth + tidyContours`** 统一引擎，在非凸、交叉遮挡区域陷入局部拟合失真；
  2. **盲目 `seed_feature_rois` 制造幻觉五官**：未在 `1280×960` 原图核实真实开眼眼白、虹膜、瞳孔与高光几何，在五条悟眼罩（`bv1_gojo`）与小樱闭眼 `><`（`76f5d2fe`）上强行捏造假眼白与假瞳孔，产生严重违和感；
  3. **破坏性 `macro_block_completeness_sweep` 巨型底片吞噬主体**：在后处理阶段直接往画布盖上未考虑 Z 序遮挡关系的巨型大椭圆，粗暴吞掉帽子、虎爪、围裙与袖口边缘细节；
  4. **缺失四大决定性核心机制**：
     - 缺乏 **`loss[k][i] - min_loss`**：直接用绝对色差优化导致图层算力被色板不可消误差（如大面积渐变背景与肌理）吸干，反而抹杀原图微弱高光、腮红与花纹；
     - 缺乏 **`under(s) + refine_under(s)`**：无法往已铺设前景下方动态插层，只能硬往顶层覆压破坏既有边缘；
     - 缺乏 **`pair_gain(a, b)`**：缺乏双贴纸遮挡切割对的联合求解与交替微调，无法削出极细尖刺与月牙弧；
     - 缺乏 **`tidy_contours` (`barrierX/barrierY` MRF 光滑性)**：在原图平坦区域没有各向异性边界跃迁惩罚，致使平缓区出现锯齿台阶与多余碎边界。

---

## 3. 原作者旧项目 (`D:\Allcodes\诛仙世界蓝图生成器`) 对比：继承与摒弃

深入分析旧项目中的原生皇冠引擎（`app/本地重绘/生成器.html`）、赛璐璐管线（`output_cel/prepare_cel_data.py`、`output_cel/cel_opt.cpp`）、折纸管线（`output_handcraft/origami_kit.py`）与 V2 通用引擎设计（`v2_engine/DESIGN.md`），提炼出必须继承与必须摒弃的边界：

| 对比维度 | 旧项目精华（必须继承与升级） | 旧项目局限（必须彻底摒弃） |
| --- | --- | --- |
| **`生成器.html` 核心皇冠引擎** | `simplifyStructure` + `portraitFeatures`/`smallEyeParts`/`faceMarks` + `fitSmooth` + `tidyContours`：以原图直评 `loss[k][i] - min_loss` 死守细节、以 `under`/`refineUnder` 动态底层插层与 `pairGain` 联合削尖、以 `tidyContours` `barrierX/Y` MRF 逆序剥离压平锯齿。 | 原版运行于浏览器单线程 JS、且未接入独立 GPU 亚像素连续抛光；同时包含部分混色与宽松维度假定。新方案以 **Rust + Rayon + RTX 4090 `wgpu` 1280×960 GPU 抛光** 重写为 `smooth_engine`，并发扬“五官原图零幻觉门控”与 V1 `100%` 纯实色硬约束。 |
| **语义解剖级权重图** | `prepare_cel_data.py` 经实战验证的权重梯度：`外轮廓护城河 22×`、`嘴 66×`、`眼眶/睫毛 85..98×`、`瞳孔高光 135×`，确保 2px 五官线条不被背景和大色块吞噬。 | `prepare_cel_data.py` 针对单张芙宁娜立绘手工硬编码坐标（如 `boost_ellipse(404, 434, ...)`）。新方案由 `face_artisan` + `zx-vision` 全自动识别生成同等量级 `16..110×` 权重图并融合进原图直评权重。 |
| **纯净冷白/冰蓝色彩约束** | `cel_opt.cpp` 通过加重红蓝通道比例 (`CR=0.566, CG=0.548, CB=0.616`) 严防冷白/冰蓝发影滑向薄荷绿/灰豆绿，保障纯净冰瓷白与水神蓝。 | `cel_opt.cpp` 依赖 `MIX_PAIRS` 半透明叠色（`Transparency < 100`）调出中间色，易在游戏内切底或抗锯齿时产生糊边与透明度不合规问题。新方案严格锁定 **100% 纯实色 (`Transparency = 100`)**，通过 `loss[k][i] - min_loss` 保留层次与 `pair_gain` 精准裁切。 |
| **负空间遮挡裁剪几何** | `origami_kit.py` 与真实手绘视频（`BV1Bx2kzEEBJ` / `BV1s52gziEjT`）揭示的核心技法：利用高 Z 序纯实色图层精准切出低 Z 序图元的任意斜边、尖刺、弧线与不等腰折纸面。 | 旧版纯手写 `origami_kit.py` 需人工定义几何顶点与分层顺序。新方案通过 `under`/`refine_under` + `pair_gain` + `tidy_contours` 从算法层自动还原任意遮挡裁剪。 |
| **透明底防渗漏与边界守恒** | `v2_engine/DESIGN.md` 的 **4D 双底等价定理**（$q = \lambda_\alpha T$ 同步惩罚透明外溢与内部透孔）以及 `clamp_sticker()` 的 `0.25 px` 安全余量旋转四角校验。 | 旧版缺乏基于 GPU 的连续 SDF 梯度反向传播，仍依赖离散网格采样与多轮随机重启。新方案将 4D 透明通道直接写入 `wgpu` `eval_grad` 损失偏导。 |

---

## 4. 全新底层拟合与分解范式设计（`smooth_engine` + RTX 4090 GPU 精修）

### 4.1 架构路径与硬件调度决策
- **本机环境实测**：NVIDIA GeForce RTX 4090 Laptop GPU (16GB VRAM)、Rust `cargo 1.93.0`、`wgpu 24.0` (DX12 / Vulkan)、Node `v22.16.0`、Python `3.13.5`（未安装 `torch`/`nvcc`）。
- **技术选型决策**：在**完全保持 M1 (`zx-core`)、M2 (`zx-vision`)、M3 (`wgpu_sdf.rs` / `sdf_refine.wgsl`) 既有契约与 `ArtisanEngine` 公开 API 兼容**的前提下，在 `crates/zx-solver/src/` 新增 **`smooth_engine.rs`** 核心求解模块并接入 `pipeline.rs`，绕过 `vector_decomp.rs` 的破坏性冷启动启发式与巨型底片强盖逻辑（保留 `vector_decomp` 既有公开导出以确保工作区单测 100% 兼容）：
  1. **零外部运行时脆性**：无需依赖本地 Python/CUDA 环境，100% 保持单一绿色便携产物分发、`zx-cli` / `zx-desktop` / Web UI 原生无缝联动；
  2. **压榨 RTX 4090 并行算力**：`smooth_engine` 完成高精矢量结构求解与 MRF 光滑精修后，`Master` 档直接在 RTX 4090 上执行 **全分辨率 `1280×960` `wgpu` `eval_batch_sdf_gradients` 可微连续 SDF 亚像素抛光**（`--cpu-only` 走同构 Rayon CPU 回退）；
  3. **多档位分辨率分工**：
     - **`Master`（高精拟合档）**：高密度结构挖矿 + `1280×960` 严格五官/嘴部实测 + **`fit_smooth` ($O(H)$ 行前缀扫描线 + `under`/`refine_under` + `pair_gain` + 非破坏性 `under` 大块补全) + `tidy_contours` (`3..4` 轮 MRF 逆序剥离精修)** + **`1280×960` GPU 亚像素抛光**（不设硬性耗时上限）。
     - **`Artisan` / `Lean`（标准/极速档）**：共用同一套 `smooth_engine` 内核（`512×384` 工作网格、`unit = 2.5`），按档位缩减候选采样池、配对搜索深度与 `tidy_contours` 轮数，兼顾出图速度与画面纯净度。

### 4.2 全局四支柱流水线总览

```text
对齐后原图 (1280×960) + Matting/Draft 掩码 (zx-vision)
  │
  ▼ [支柱一: 零灰绿视觉预处理与辅助先验 (zx-vision)]
    ├─ 1.1 提供 BgMode::Keep/Transparent 掩码、0..32px 拼接灰竖条清理、中部水印清除
    ├─ 1.2 四阶冷白/冰蓝映射 & Edge Unmixing 线稿/边界权重辅助先验，彻底杜绝 5 灰绿光环
    └─ 1.3 严格保留原始 1280×960 像素供原图直评与五官实测使用（绝不用量化色稿替代原图目标）
  │
  ▼ [支柱二: smooth_engine 核心求解器 (crates/zx-solver/src/smooth_engine.rs)]
    ├─ 2.1 simplify_structure (512×384): 多尺度保边双边滤波 + <=13 色簇 + marks=1/3（仅产出干净种子/圆弧/切线/点缀）
    ├─ 2.2 1280×960 严格门控 portrait_features + small_eye_parts + face_marks（Gojo 眼罩/闭眼 >< 为 0 幻觉；<10px 用遮挡裁切）
    ├─ 2.3 原图直评实色差值损失 loss[k][i] - min_loss（BgMode::Transparent 外域不减 min_loss 且 base_loss = uncovered - min_loss > 0）
    ├─ 2.4 fit_smooth: O(H) 行前缀扫描线(6凸单区间+2非凸SDF) + under/refine_under + pair_gain + 非破坏性 under 大块补全
    └─ 2.5 tidy_contours: 原图 gradient -> barrierX/Y 抑制平缓区锯齿台阶 + 3..4 轮自顶向下逆序剥离精修 + 保护实测五官
  │
  ▼ [支柱三: RTX 4090 1280×960 GPU 可微连续 SDF 亚像素最终抛光 (wgpu_sdf + pipeline.rs)]
    ├─ 3.1 保持既有 7 个 WGSL Buffer 绑定不变，复用 eval_grad / upload_layer_context / skip_ctx_upload
    └─ 3.2 Master 档直接以 orig_1280 为 target_buf 执行图着色分批 GPU Adam 亚像素微调 + MRF/V1 护栏 + 模板/着色元数据
  │
  ▼ [支柱四: 严格边界收敛 + V1 Codec & SHA-256 逐字节校验]
    └─ Transparency = 100 · Outside = 0 · 1..400 层 · verify_codec.cjs VERIFIED OK!
```

---

### 4.3 支柱一：零光环色彩量化与精准形态识别 (`zx-vision`)

1. **四阶冷白 / 冰蓝发影 / 银灰保色相映射铁律（彻底根除 `5 灰绿` 瘟疫）**：
   - 删除 `cel_compiler.rs` 中将冷蓝推向 `5 灰绿` 的误导逻辑。当像素或色彩聚类满足 **`B >= G - 2 && L* >= 82.0 && C* <= 22.0`** 时，**严格禁止映射至 `5 灰绿` (`G - B = +20`)**，改按明度与邻接阶跃 $\Delta L^*$ 分四阶映射：
     - **极浅白 / 高光**：$L^* \ge 86.0$ 且相对邻接主发基色明度阶跃 $\Delta L^* < 8.0$ $\rightarrow$ **`17 象牙白`**；
     - **中亮冰蓝发影**：$L^* \in [74.0, 86.0)$，或即使 $L^* \ge 82.0$ 但相对邻接白发/高光存在显著阶跃 $\Delta L^* \ge 8.0$（如 `4cb56b46` 发影 `[181, 208, 240]`，$L^* \approx 83.2$ 邻接白发 $L^* \approx 97.6$，$\Delta L^* \approx 14.4$）且呈冷蓝调（$b^* \le -8.0, C^* \ge 12.0$） $\rightarrow$ 归入 **`10 碧青`**（若低饱和 $C^* < 12.0$ 则归 **`18 烟灰`**），完整保留 5–6 色清透冷调层次；
     - **较深冷影**：$L^* < 74.0$ 且 $b^* \le -10.0$ $\rightarrow$ **`11 藏蓝` / `10 碧青`**，中性冷灰归 **`18 烟灰`**；
     - **低对比度白发内部发丝分隔**（$\Delta L^* < 8.0$）：强制下放至 `lineart_mask` 细线通道承载（由 `10 碧青` 或 `18 烟灰` 的 `1–2 px` 细弧线表达）。
   - 仅当真实偏绿（$G \ge B + 2$ 且 $a^* \le -4.0$）时方允许 `5 灰绿`；中性冷金属灰（$|R-G| \le 12, G-B \le 8, L^* \in [45, 78]$，如 `whale` 金属盆）允许对比 `5 灰绿` 与 `18 烟灰`，禁止跳变为高饱和 `10 碧青`。
2. **连通域切分前的“边界双色线性解混 (Edge Unmixing)”与边界区域打标**：
   - 对被暂判为中间过渡色槽（`5 灰绿` / `18 烟灰` / `0 樱粉`）且处于高梯度边界上的像素（或面积 `< 60 px` 的边缘细碎像素），检索其 `5×5` 邻域内的两大主导内部区域色 $\mathbf{C}_A, \mathbf{C}_B$。
   - 计算当前像素 RGB 向量 $\mathbf{C}_p$ 到三维线段 $\overline{\mathbf{C}_A \mathbf{C}_B}$ 的正交投影参数 $t = \mathrm{clamp}\big(\frac{(\mathbf{C}_p - \mathbf{C}_A)\cdot(\mathbf{C}_B - \mathbf{C}_A)}{\|\mathbf{C}_B - \mathbf{C}_A\|^2}, 0, 1\big)$ 与垂距 $d_\perp$：若 $d_\perp < 22$，直接依据 $t$ 吸附至端点 $\mathbf{C}_A$（$t < 0.5$）或 $\mathbf{C}_B$（$t \ge 0.5$），或若处于线稿脊则吸附至 `lineart_rec_idx`。
   - 对解混后残余的面积 `< 80 px`、呈 `1..3 px` 窄条状且同时贴靠两个大区域的过渡碎片，在构建 `CelRegion` 时打标 **`is_boundary = true`**，并通过跨 crate 锁死契约 `CelDraft::is_boundary_region(rid)` 暴露给下游。
3. **修复 `angularity` 折纸误降与 `depth_planner` 白发 `Frame` 误判**：
   - `compute_region_angularity` 仅在 **`smooth_curve_frac >= 0.45 && long_edge_score < 0.50`** 时依据弓高平滑性下调 `angularity`，确保 `d619d6e9` 具备长直边与锐角的折纸块稳定维持高 `angularity`。
   - `depth_planner::is_white_or_pink_outer_frame` 必须同时满足：① `draft.bg_mode != BgMode::Keep`；② `reg.slot != ColorSlot::HairBase && reg.slot != ColorSlot::HairShadow`；③ 环体平均厚度 $\le 26\text{ px}$、包围人物**全部**主躯干与头部，且外缘 $\ge 85\%$ 周长直接贴靠透明背景、内缘被深色轮廓线隔开。
4. **微特征保真与脏边清理**：
   - `cel_compiler` 中 `L* ∈ [22, 65], C* < 10` 的中性深灰（如 `gojo` 眼罩褶皱）在平滑聚类中强制保簇 `18 烟灰`，禁止并入 `19 炭黑`；`BgMode::Keep` 水印检测覆盖全背景连通域内部的孤立字符行；`matting.rs` `Keep` 模式边缘清理扩展到 `0..32 px` 低列内方差拼接灰竖条；`face_artisan::FeatureRoi.weight_mul` 扩展至 **`4.0..=110.0`**。

---

### 4.4 支柱二：`smooth_engine` 核心矢量分解与 MRF 光滑拟合 (`crates/zx-solver/src/smooth_engine.rs`)

彻底绕过 `vector_decomp.rs` 的破坏性冷启动启发式与巨型底片强盖，在 `smooth_engine.rs` 实现以下 5 个高内聚核心子引擎：

1. **干净结构挖矿 (`simplify_structure` @ `W=512, H=384`, `unit = 2.5`)**：
   - 在 `visible[i]`（`BgMode::Keep` 全可见，`BgMode::Transparent` 按 `alpha >= cut`）上执行多尺度保边双边滤波（步长 `d ∈ [1, 2, 4, 8, 4, 2, 1]`），采用感知距离：
     $$\Delta(r,g,b) = \text{lum}^2 + 0.88\big((r-g)^2+(g-b)^2+(b-r)^2\big), \quad \text{lum}=0.28r+0.55g+0.17b$$
     在平滑同类大块内部渐变的同时严密锁死发梢与轮廓边界。
   - 若为天然低色数平涂图（$\le 20$ 色或抗锯齿稳定色区 $\ge 80\%$）走平涂快路径；否则执行最远点色簇初始化（$\le 13$ 色簇）+ 8 轮 K-Means + 同侧平坦块合并 + 同色相冗余中间调合并 + 画布边界渐变吸收，并提取环状对比标记 `marks = 1`（高反差细节）与 `marks = 3`（外圈 $\ge 11/16$、内圈 $\ge 12/16$ 亮像素包围的独立小暗点）。
   - **核心铁律**：`simplify_structure` 产出的 `labels` 与 `colors` **仅用于**提取干净的连通域 PCA 种子、3 点 RANSAC + 2 轮最小二乘圆弧（`curves`/`anchors`）、轮廓局部切线导向以及孤立微点缀（`accents_on_top`），**严禁用其简化模糊色块去替换像素损失中的真实原图**！

2. **`1280×960` 原尺寸严格门控五官与嘴部实测 (`portrait_features` + `small_eye_parts` + `face_marks`)**：
   - **双尺度验证、零幻觉护栏**：先在 `512×384` 以 `face_regions` 寻找对称成对眼区候选（比例 `ratio >= 0.53`、间距比 `gap ∈ [1.62, 9.0]`、倾角 `|sin| <= 0.51`，下方及中间存在连续皮肤像素 `skin >= 47 && middle >= 17`；冷光非暖肤色仅在 `clear >= 85 && ratio > 0.67` 放行并在原图复检）；随后**必须在 `1280×960` 原图**运行 4 路精细眼部测量器（`measure_iris`、`full_iris`、`reflected_eye`、`split_iris`）：
     - 仅当原图实测确认满足 `quality >= 2`（即真实存在眼白 `white` / 虹膜色环 `iris` / 暗瞳 `pupil` / 高光 `shine`，且高光外围有真实暗部围绕而非暗色布料或 `><` 闭眼折线）时，才输出官方 20 色纯实色图元（`Transparency = 100`）。**五条悟眼罩 (`bv1_gojo`) 与小樱闭眼 `><` (`76f5d2fe`) 必须输出 0 颗幻觉瞳孔/眼白！**
   - **原尺寸 `face_marks`**：在 `1280×960` 皮肤包围盒（`base >= 115`，四周 $\ge 24/32$ 射线落入连续皮肤亮度区）实测提取 `open_smile`（上唇/填充/肤色反切遮罩/下唇）、双椭圆弧弯嘴（`paired-ellipse-arc` + 校验无误触其它五官的连续皮肤遮罩）、鼻尖阴影或分离嘴角 `lips`，全部量化至官方 20 色并锁定保护属性。
   - **V1 `MIN_SIZE = 10.0` 亚尺寸微件严格约束**：官方 V1 协议强制所有独立贴纸 `size_x >= 10.0, size_y >= 10.0`（于 `1280×960` 画布下）。因此任何来自 `small_eye_parts` / `face_marks` 的 `< 10 px` 细节（如 `4 px` 瞳孔高光或 `5 px` 微笑细线），**必须**通过 `>= 10.0` 尺寸的**双层/三明治遮挡裁切（`paired-carve` 底层+上层遮罩仅露出 `4 px` 圆点或 `5 px` 细弧）**来实现；若不存在净正收益的 `>= 10.0` 遮挡组合则直接舍弃——**严禁把 `4 px` 高光直接膨胀成未遮挡的 `10×10` 巨型白块**！
   - **预算与低配额保护**：严格遵守 `--max-layers` 上限（含 `1, 8, 24` 等极端低配额时按比例降级或跳过可选装饰，保证 `1 <= layers.len() <= max_layers`）；五官按双侧同等降级原则同步缩放，绝不挤死或丢掉单一侧眼睛。

3. **直接面向原图的纯实色差值损失 (`loss[k][i] - min_loss`) 与 `BgMode::Transparent` 一致性定义**：
   - 全部 20 个官方色号 $k \in \{0..19\}$ 严格以 `Transparency = 100` 纯实色打分（禁止 `mix_pairs` 半透明叠色）。
   - 在工作画布（`512×384`, `unit = 2.5` 或 `640×480`）上建立统一误差坐标系：
     - **透明外域 (`!visible[i]`)**：直接赋 **`loss[k][i] = transparent_spill_penalty`**（**严禁减去 `min_loss`**，否则外域所有色号惩罚都会归零！），且空白画布底损 **`base_loss[i] = 0.0`**；
     - **前景/可见像素 (`visible[i]`)**：计算各色号 $k$ 与**真实对齐原图降采样像素 $I_{\text{orig}}[i]$** 的感知颜色差 $d(k, i) = \sqrt{\Delta_{\text{color}}(P_k,\; I_{\text{orig}}[i])}$，取 $m_i = \min_{k \in \{0..19\}} d(k, i)$ 并置 **`loss[k][i] = d(k, i) - m_i \ge 0`**；
     - **一致底损 `base_loss[i]`**：在 `BgMode::Keep`（已铺底色 `bg`）下置 `base_loss[i] = loss[bg][i]`；在 **`BgMode::Transparent`（无底图、`owner[i] == None`）** 下，于**同一减法坐标系**内定义未覆盖惩罚 `uncovered_cost[i] = max_k d(k, i) + margin` 并置 **`base_loss[i] = uncovered_cost[i] - m_i > 0`**！该同一 `base_loss[i]` 同步用于 `under(s)` 与 `tidy_contours` 中 `prior[i] == None` 边界情形，既保证任何未覆盖前景被匹配纯色覆盖后恒有正收益，又完整保留 `- min_loss` 抗冗余叠贴特性。
   - 叠加精细权重 `weights[i]`（融合 `zx-vision` 细线掩码、面部保护区 `zone=2`、边缘 7px 护边），1:1 保留原图的腮红、高光、发丝反光与服饰花纹梯度信号。

4. **$O(H)$ 行前缀扫描线评估与多策略拟合 (`fit_smooth`)**：
   - 维护像素顶层归属 `owner[i]: i32`（`-1` 为底图/透明空画布）、加权误差 `err[i]`、行前缀和 `current[y*S+x]`（`S = W+1`）与 20 色前缀和 `costs[k][y*S+x]`：
     - **全 8 种官方形状精确支持（严格对齐 `zx-core/src/palette.rs`）**：
       - **6 种凸单区间形状（每行 `[L[y], R[y]]` 单一水平扫描区间）**：`361360`（矩形）、`361361`（等腰三角形）、`361362`（椭圆）、`361363`（六边形）、`361364`（梯形）、`361365`（平行四边形）；
       - **2 种非凸形状（多段区间或紧致旋转包围盒内用 `eval_shape_sdf` 精确光栅化，禁止单区间误截）**：`361366`（心形）、`361367`（五角星；官方 8 形状中无四角星）。
       - 通过 Rayon 并行以 $O(H)$ 复杂度完成单候选增益打分：
         $$\text{gain}(s) = \sum_{y} \big(\text{current}[yS+R_y] - \text{current}[yS+L_y] - \text{costs}[s.k][yS+R_y] + \text{costs}[s.k][yS+L_y]\big)$$
     - **评分前硬性几何合法化（Pre-Scoring V1 Invariant）**：在 `shape()`、随机采样、`refine`、`under`、`pair_gain` 与 `tidy_contours` **打分之前**（绝不在优化结束后才强行截断尺寸！），以 `1280×960` 画布尺度强制满足 **`size_x >= 10.0`、`size_y >= 10.0`、整数 `rotation ∈ 0..=359` 及旋转四角严格落在 `[0, 1280] × [0, 960]` 内**；
     - `SolverMode::FineCarve` (`--mode carve`) 下调直线多边形相对椭圆的抑制偏置，优先胜出直边几何；`SmoothVector` 对椭圆赋予平滑加权（`1.34×`）确保弧面顺滑；
   - **多策略候选池 + 多起点精修 (`refine`)**：以 `err[i]^0.87` 加权采样高误差像素，结合同色连通水平/垂直极值框、半宽偏移条、局部轮廓切线法向窄椭圆（`90° + atan2(dy, dx)`）、多尺度旋转基元，并注入 `simplify_structure` 的 `anchors`、`curves`（含圆心落在邻色内的凹弧反切圆）与 PCA 框；对去重 Top-K 执行多轮随机退火坐标下降 + 局部坐标端点伸缩 + `±1px` `exact` 全邻域抛光；
   - **`under(s)` + `refine_under(s)` 动态底层插层**：单趟 $O(H)$ 扫描累加 `gains[owner[i] + 1] += err[i] - loss[s.k][i] * weights[i]`，线性找最佳插层深度 `pos`，仅对 `owner[i] < pos` 像素重建临时前缀表执行 `180` 步坐标下降 + `±1px` `exact` 精修并插入 `pos`，同时将 `owner[i] >= pos` 顺移 `+1`；
   - **`pair_gain(a, b)` 双层遮挡对联合优化**：联合计算 `a.gain + b.gain - hidden_gain(a ∩ b)`（`a.k != b.k`）并对 `(a, b)` 执行 `3` 轮交替 `±1px` 微调，精确削出五条悟锐利月牙尖发、细弧与负空间反切；
   - **非破坏性大块完整度补全（Non-Destructive Large-Block Completeness via `under/refine_under`）**：针对残留大面积高误差连通块（工作画布 `area >= 120 px`），生成定向填补种子后**严格通过 `under(s) + refine_under(s)`** 按遮挡层次插入对应底层，自动让出上方前景，**严禁在顶层强盖巨型地板椭圆**！

5. **`tidy_contours` MRF 光滑精修 (`tidy_contours`)**：
   - 基于原图四邻域色差构建每像素 `gradient[i]` 与各向异性平滑屏障 `barrierX[i]` / `barrierY[i]`（原图平坦区域 `g` 小时给予高边界跃迁惩罚 `w`、惩罚锯齿台阶与无依据新直边；跨越原图真实轮廓 `jump` 大时衰减屏障惩罚）。
   - 执行 `3..4` 轮自顶向下**逆序剥离重优化（Reverse-Peel Re-optimization）**：从顶层到底层依次剥离当前层 $j$（维护下方底色 `prior[]` 与上方已定稿锁死前景 `front[]`），精确计算内部像素差值 + 四邻域暴露边平滑惩罚增量，调用 `refine(..., exact=true)` 微调形状并在全图视野下剔除低增益冗余/锯齿层（对经原图验证的 `small_eye_parts` / `face_marks` 保护图层只要 `vis_px > 0` 严禁删除）。

#### 支柱三：RTX 4090 `1280×960` GPU 可微连续 SDF 亚像素最终抛光 (`wgpu_sdf.rs` + `shaders/sdf_refine.wgsl` + `pipeline.rs`)
- **WGSL Shader 架构（保持既有 7 个 Buffer 绑定与 `SdfGradResult` 契约零改动）**：
  - 保留 `main`、`eval_stats` 与 `eval_grad`（`2 KB` `wg_pair` 共享内存 $\le 4\text{ KB}$，兼容 RTX 4090 与核显；精确软覆盖率 $\alpha_{\text{cov}} = \mathrm{clamp}(0.5 - d/\epsilon, 0, 1)$、前向 RGB + `transparent_mode` 第 4 通道梯度公式、中心差分步长 $\delta_{xy}=0.25\text{ px}$、$\delta_s=\max(0.25, 0.01\max(s_x,s_y))$、角度制 $\delta_{\text{rot}}=0.5^\circ$ `deg⁻¹`、显存上下文复用 `upload_layer_context` + `skip_ctx_upload` 以及 `--cpu-only` 同构 Rayon `eval_cpu_batch_grads` 回退）。
- **`Master` 档 `1280×960` GPU 亚像素抛光与 `pipeline.rs` 集成接缝**：
  - **严格使用对齐原图 `orig_1280` 作为 GPU 抛光目标**：`smooth_engine` 输出的 `tidy_contours` 结果抬升至 `1280×960` 后，在 `Master` (`!cpu_only`) 上构建全分辨率 `GpuCanvasSession` 时，**`target_buf` 必须直接来自原始 `orig_1280`**（配合 `fg_mask`/`transparent_mode` 权重），**严禁**使用量化色稿 `CelDraft` 作为 GPU 抛光目标；
  - 仅对主求解输出的可优化图层执行互斥包围盒图着色分批 `eval_batch_sdf_gradients` 短程 `aa_eps` 退火（`2.0 → 1.0 px`）GPU Adam 微调（**严格跳过**模板边框 `locked_prefix`/`locked_suffix` 与实测五官保护索引 `protected_indices`，结合 CPU 端 MRF 平滑护栏与 `MIN_SIZE = 10.0` / `clamp_sticker` 护栏，拒绝任何破坏五官或增加锯齿的步进）；`--cpu-only` 走同构 Rayon CPU 回退；
  - **完整保留 `pipeline.rs` 既有能力**：保留全部 11 套 `TemplateKind` 预算分配与 `safe_subject_box` 裁切、极端低配额（`max_layers = 1, 8, 24`）安全降级、`DieCutBorderKind` 模切外边、`SemanticLayerMeta`（`ColorSlot` / `SemanticGroup` / `role`）自动回填以支持 0 秒换色，以及 `ArtisanEngine::refine_region`（含无残差 ROI 必须返回 `added == 0` 的不变量）。

---

## 5. 人类手绘贴纸感审美重构、大块平滑补全与前沿矢量调研吸收

### 5.1 从“唯像素 MSE 逼近”转向“真人叠贴美感”
用户实测反馈一针见血：**蓝图生成的核心目标并非在冷冰冰的像素空间做机械 MSE 拟合，而是产出像人类画师亲手“画出来、叠贴出来”的干净矢量作品**。单纯追求像素 L2 误差最小化会诱发三大反人类审美行为：
1. **以碎补大**：求解器宁愿堆砌几十个微小椭圆去蹭边缘 1px 的抗锯齿灰度，也不愿用一张完整的大贴纸平稳铺开，导致色块破碎、接缝斑驳；
2. **局部锯齿毛刺**：多边形角点或错位小椭圆只要能多吞 2px 内部颜色就能降低 MSE，结果在平滑发丝与轮廓线上留下刺眼毛刺；
3. **漏掉大块色块**：部分次显著但面积较大的色块（如披肩/暗影头发/背景过渡大块）一旦在早期分解被拆碎或截断，后续残差分裂因步长或配额受限直接漏填。

因此，新架构在“100% 纯实色（`Transparency = 100`）+ 官方 20 色 8 形状”约束下，确立**四重审美优先级**：**零漏块 ＞ 轮廓顺滑 ＞ 零碎斑 ＞ 像素级绝对一致**。

### 5.2 前沿矢量拟合研究吸收与工程化落地

结合近期计算机图形学与可微矢量渲染领域的代表性前沿成果，本工程吸收以下核心机制并转化为纯 Rust + `wgpu` 实现：

1. **CVPR 2022 LIVE (*Towards Layer-wise Image Vectorization*, Ma et al.)**：
   - **逐层拓扑与组件级初始化（Layer-wise Progression）**：反对一次性全局随机抛撒图元，主张按由底到顶的语义层级逐层构建可编辑矢量形状——与本方案支柱二的 `L0 背景 → L1..L3 主体 → 描边 → L4 五官` 结构化配额完全契合；
   - **UDF 轮廓距离引导焦点损失（Unsigned Distance-guided Focal Loss）**：传统全局 MSE 易导致色彩向区域均值坍缩而虚化边界。UDF 通过计算像素到目标轮廓的无符号距离，**放大轮廓边界与高曲率转折处的梯度权重、适度降低大色块腹地权重**，迫使每一张贴纸精确咬合目标轮廓边界而非糊在均值上；
   - **Xing 自交叉正则（Self-Crossing Loss）**：LIVE 通过几何角度正弦与 ReLU 约束防止贝塞尔控制点扭曲反折。本工程将其同构映射为 **`M_out` 角点外溢惩罚与多段椭圆链的防反折转向约束**，禁止曲线链出现自我交叉或锯齿回折。
2. **DiffVG 可微光栅化 + $G^1/G^2$ 曲线连续性与 Gestalt 良好延续律（Good Continuation）**：
   - **感知损失替代裸 L2**：DiffVG（Li et al., MIT）证明结合可微抗锯齿边界梯度与 **多尺度结构相似性（MS-SSIM）** 等感知目标，可在不破坏宏观结构的前提下获得远超 L2 的视觉观感；
   - **$G^1/G^2$ 连续性与完形良好延续律**：人类画师贴纸时遵循“顺着轮廓方向连贯延展”。当相邻椭圆或曲线弧段首尾相接时，在 Adam 梯度更新中对中轴链相邻贴纸施加切向角平滑耦合（$G^1$ 切线连续、曲率缓变 $G^2$），消除单贴纸独立优化造成的“糖葫芦台阶”。
3. **形态学平滑闭合与非破坏性 `under` 大块缺口补全**：
   - **前置结构简化过滤**：`simplify_structure` 采用多尺度保边双边滤波平滑色块内部渐变的同时严密锁死发梢与轮廓边界，仅用于提取干净种子与切线；
   - **非破坏性 `under/refine_under` 大块补全（彻底淘汰破坏性顶层巨型覆盖）**：Round 6 实证表明，往顶层盖巨型未遮挡椭圆会直接吞没帽子、虎爪与围裙。新方案直接检测工作画布上残留的高误差大连通块，生成定向种子后**严格通过 `under(s) + refine_under(s)` 动态插入对应前景下方 Z 序**（尊重 `owner[i]` 自动让出上方前景，**零破坏已有细节**），**从机制上确保零大块漏色且零误吞噬**。

### 5.3 新增“人类画感评估体系”（`HumanCraftMetrics` & `evaluate_human_craft_metrics`）

在保留原有 `PSNR`、`SSIM`、`Edge-F1@2px`、`ΔE2000`、`Silhouette IoU` 的基础上，于 `crates/zx-core/src/audit.rs` 正式落地并从 `zx-core` 导出 **`HumanCraftMetrics`** 与 **`evaluate_human_craft_metrics(orig_rgba, rendered_rgba, fg_mask, stickers, roi_mask)`**，直接对“是否像人画出来、贴出来”进行量化审计：

| 评估维度 | 对应字段 / 指标 | 核心度量逻辑与验收导向 |
| --- | --- | --- |
| **多尺度结构感知分** | `ms_ssim` (`0.0..=1.0`, `compute_ms_ssim`) | 3 尺度多分辨率结构相似性，联合评估宏观大块与局部结构一致性，防止大色块缺漏或比例跑偏。 |
| **大块完整度** | `macro_block_completeness` (`0.0..=1.0`) | 对 `orig_rgba` 前景按**容差颜色聚类**（$\Delta E$/RGB 阈值聚类，消除 JPEG 噪点与抗锯齿微梯度碎裂）提取面积 $\ge 0.4\%$ 画布（或 $\ge 280\text{ px}$ 等价尺度）的大连通域，结合不可消调色板最小误差基准评估无漏块、无空洞覆盖率。 |
| **轮廓平滑度** | `contour_smoothness` (`0.0..=1.0`, `compute_contour_smoothness`) | 基于 Sobel 梯度方向 8 邻域连续性与 $5\times 5$ 结构张量相干度，精准惩罚锯齿台阶、多边形外刺角与孤立噪点。 |
| **碎斑浪费率** | `speckle_fragmentation_ratio` (`0.0..=1.0`, 越低越干净) | 统计非 `roi_mask` 区域内小面积（$< 40\text{ px}$ 孤立像素碎斑 / 非保护微面积碎贴纸）污染占比，抑制“机器拼图糊墙感”。 |
| **综合人类画感分** | `human_craft_score` (`0.0..=100.0`) | 综合上述四项权重生成 `0..100` 总评分，驱动优化管线追求干净大气的手绘矢量质感。 |

---

## 6. 跨里程碑锁死契约与 11 组全覆盖验收基准

### 6.1 跨 crate 扩展契约总览
1. **`zx-core` (`audit.rs` / `lib.rs` / `renderer.rs` / `palette.rs`)**：保留全部既有编解码、渲染、评估与 5 项导出体检签名不变；在 `audit.rs` 实现并从 `zx-core` 导出 **`HumanCraftMetrics`** 与 **`evaluate_human_craft_metrics`**，同时提供 `compute_ms_ssim`、`compute_contour_smoothness`、`compute_silhouette_iou`、`count_opaque_solid_layers` 与官方 ID/形状校验。
2. **`zx-vision` (`cel_compiler.rs` / `face_artisan.rs`)**：新增 `CelRegion::is_boundary: bool` (`#[serde(default)]`) 与 `CelDraft::is_boundary_region(&self, rid: usize) -> bool`；`FeatureRoi.weight_mul` 扩展为 `4.0..=110.0`。
3. **`zx-solver` (`wgpu_sdf.rs` & `lib.rs`)**：导出 `SdfGradResult`（含角度制 `deg⁻¹` 的 `d_rot`），新增 `SdfAccelerator::upload_layer_context` 与 `SdfAccelerator::eval_batch_sdf_gradients`，保持 `eval_candidates_batch`、`create_canvas_session`、`eval_batch_sufficient_stats`、`select_best_solid_from_stats`、`sdf_polish_single_sticker` 全部兼容。
4. **`zx-solver` (`smooth_engine.rs` & `pipeline.rs`)**：新增 `SmoothEngineConfig`、`SmoothEngineOutput` 与 `solve_smooth_engine`，保持 `ArtisanEngine::{new, gpu_info, enumerate_devices, compile_cel_draft, generate_blueprint, refine_region}`、`QualityPreset`、`SolveOptions`、`SolveProgress` 及 `vector_decomp` 既有公开导出 100% 兼容。

### 6.2 11 组全覆盖验收目标与硬门禁
- **全量覆盖 11 组目标**：`bv1_gojo`（`gojo_ref_4x3.jpg` 对标视频 352 层）、`bv2_whale`（`whale_ref_4x3.jpg` 对标视频 380 层）、4 张主力原图（`0ebf15fc`, `21ad9f66`, `4cb56b46`, `d619d6e9`）、4 张真实客单成品（`b8e9def6` 卡比、`232e0d14` 山田凉、`d5e20ee2` 虎头帽、`76f5d2fe` 小樱）以及新增测试截图（`D:\Allcodes\诛仙世界蓝图生成器\素材\截图 2026-12-31 15-28-11.png`）。
- **硬性验收指标**：
  1. 全部输出 `1..400` 层（并严格服从 `--max-layers`）、`Transparency == 100` 占比 `100%`、`Outside == 0`、100% 通过 `node verify_codec.cjs` 且 SHA-256 逐字节一致；
  2. 传统几何/色彩指标相对 `eval_round4/metrics_summary.json` 实现全面稳定提升（新增客单与截图目标 `SSIM >= 0.90`, `Edge-F1@2px >= 0.85`）；**`HumanCraftMetrics`** 全部 11 组达成 **`macro_block_completeness >= 0.96`**、**`ms_ssim >= 0.88`**，且 `contour_smoothness` / `human_craft_score` 显著提升、`speckle_fragmentation_ratio` 显著下降；
  3. RTX 4090 GPU 与 `--cpu-only` 双路径均实测通过，独立只读视觉评审 5 项硬性标准（1:1 剪影结构、轮廓平滑度、局部精细细节、超越参考视频、人类画感与大块完整度）全部通过，且全仓零违规版本字样、零内置 `.onnx` 模型、零硬编码密钥。
