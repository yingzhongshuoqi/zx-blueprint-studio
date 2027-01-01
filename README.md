# 《诛仙绘境》ZX Blueprint Studio (v1.1.0)

面向《诛仙世界》个人主页 V1 `.info` 贴纸蓝图的**独立原生 Rust 桌面创作工坊**。  
彻底抛弃传统像素贪心堆叠思路，完整实现**客单画师赛璐璐转译 + 语义分层遮挡免抠 + 跨显卡解析 SDF 联合贴边 + 60fps 矢量交互编辑**，零 Python / 零 Node 依赖，双击即用。

---

## v1.1.0 核心升级亮点

- **`smooth_engine` 实心遮挡与轮廓平滑引擎全面升级**：落地 `Outline-Under-Fill` 底框先行、`arc_paired_carve` 连续切向月牙反切（突破 `MIN_SIZE >= 10` 限制雕出 2~3px 弯弧睫毛与微笑唇弧）、`10px` 平行四边形斜笔触及 `tidy_contours` 曲率平滑精修，全链路禁用五角星与嘴部心形畸变。
- **高精面部精雕与同形混色栈 (`SameShapeColorStack`)**：`Master` 档默认启用 `1280×960` 原生面部 ROI 精雕通道、2~3 层同形叠色柔肤混色栈与同心缩圈软腮红（CLI/UI 均支持 `--tone-stack` 按需启用或 `--solid-only` 强制 100% 纯实色输出）；同步优化白肌/白发解耦与防面部灰绿脏块策略。
- **DirectML ONNX 模型目录自动寻址**：支持 `ZX_MODELS_DIR` 环境变量、便携包同级 `models/` 及开发态上级目录 `models/` 自动探测加载 `isnet_anime.onnx` / `hrnet_anime_face.onnx`，无模型时无缝回退纯 Rust 双重眼嘴校验。
- **`wgpu` GPU/CPU 亚像素 SDF 对齐与体检提纯升级**：新增亚像素边界带宽平滑正则（GPU/CPU 梯度相对误差 `< 1e-4`），`audit` 5 项体检与 `purify` 提纯器精准识别并保护合法同形混色栈与同心软腮红。

---

## 核心亮点

- **双求解引擎（光滑矢量叠层默认 + 精细几何雕刻按需切换）**：
  - **光滑矢量叠层 (`--mode smooth`，默认)**：按连通纯色块执行中轴平滑覆盖与「同形放大垫底」统一粗描边，达标即停绝不硬凑 400 层，卡比/小樱类扁平矢量图自然收敛于 60~160 层，零多余废层、轮廓丝滑平整！
  - **模切贴纸外描边 (`--die-cut white | double`)**：一键生成卡比/山田凉同款纯白粗描边或双层彩白模切粗边。
  - **精细几何雕刻 (`--mode carve`)**：面向复杂折纸/厚涂插画的高精度细节还原。
- **✨ 扁平矢量底图助手（零包体膨胀）**：内置 3 套黄金中文提示词（支持附带《诛仙世界》官方 20 色色卡约束一键复制去豆包/即梦免费生图），同时支持 OpenAI / Gemini / 硅基流动 / 豆包方舟 API 一键图生图直连与对比应用。
- **画师赛璐璐转译引擎 (`CelDraft`)**：CIELAB 保边双边滤波与碎斑吞并、冷暖线稿自动判定、官方 20 色离散调色配方（内置白言言经典肤色「象牙白 + 28% 樱粉」共享罩色层），杜绝抗锯齿脏边与星形杂刺。
- **语义 Z 轴分层与「你盖我、我盖你」矢量分解**：自动排出后发 → 服饰 → 脸底 → 五官微线 → 共享肤色罩色 → 眼睛 → 前发刘海 → 装饰的严格层序；支持「垫底切线」匀称勾线与负空间凹曲线精准裁切。
- **跨显卡硬件加速 (`wgpu` DX12 / Vulkan + DirectML)**：在 WGSL Compute Shader 中实现全部 8 形状解析 SDF 联合贴边优化，无缝兼容 NVIDIA / AMD / Intel 独显与核显，并内置完全同构的 Rayon CPU 多核回退。
- **开箱即用 + 国内高速三档 AI 模型中心**：不下载任何模型也可纯 Rust 离线运行；内置 ModelScope / HF-Mirror 国内双镜像测速断点续传，提供「轻量档 / 中等档（推荐）/ 高级档」一键增强与本机 ONNX 导入。
- **客单全流程工具箱**：
  - 主页 1280×960 实战构图台（带真实左右主页 UI 安全避让参考叠层）
  - **0 秒一键语义换色**（发色/肤色/瞳色/服饰/线稿一键出同款异色蓝图）
  - **截断救星 · 11 套客单画框与背景模板**（波点底、拍立得、日漫分镜、国风花窗、折扇云纹等）
  - **60fps Canvas 矢量交互编辑 + 局部框选毫秒级精修**
  - **双蓝图 / 情侣合图工坊**（按视觉面积自动分配 400 层预算）
  - **已有 `.info` 逆向体检、一键瘦身与去纯色底变透底**
  - **逐层构建回放器 + 纯 Rust 一键导出 8 秒解压 GIF**
  - **导出前 5 项防翻车体检绿灯 + 自动定位游戏蓝图目录**

---

## 工作区架构

```text
zx-blueprint-studio/
├── Cargo.toml                 # Rust Workspace (opt-level=3, lto=thin)
├── crates/
│   ├── zx-core/               # 官方 20 色/8 形状 SDF、V1 .info 编解码、2x 渲染与 GIF、11 模板、合图、提纯、5 项体检
│   ├── zx-ai/                 # 国内双镜像三档模型中心、DirectML ONNX 推理封装、OpenAI 兼容 VLM 策划客户端
│   ├── zx-vision/             # 抠图与封闭空腔镂空、CelDraft 赛璐璐色稿编译、Z 轴拓扑分层、五官解剖专精
│   ├── zx-solver/             # 确定性矢量分解、垫底切线、共享罩色优化、wgpu DX12/Vulkan 解析 SDF 联合精修
│   ├── zx-cli/                # 伴随命令行工具（批处理、自动化压测与脚本集成）
│   └── zx-desktop/            # 零黑框原生 Windows WebView2 桌面壳 + 进程内 Axum REST/SSE 服务
├── ui/                        # 零 CDN 零构建离线前端工坊（rust-embed 内嵌）
├── scripts/
│   └── package_portable.ps1   # Windows x64 绿色便携包打包脚本（~35-45MB，零模型权重）
└── .github/workflows/
    └── release-windows.yml    # 推送 v* Tag 自动编译发布 GitHub Release
```

---

## 本地构建与运行

需要 Rust 1.85+ (`x86_64-pc-windows-msvc`)：

```powershell
# 1. 运行全工作区单元测试
cargo test --workspace

# 2. 启动原生桌面端（无黑框窗口）
cargo run --release -p zx-desktop

# 3. 无头服务模式（用于自动化测试或浏览器访问）
cargo run --release -p zx-desktop -- --headless --port 18888

# 4. 打包 Windows 绿色便携版 (.zip)
./scripts/package_portable.ps1 -Version 1.1.0
```

---

## 伴随 CLI 用法 (`zx-cli`)

```powershell
# 查看可用 GPU (DX12/Vulkan) 与 DirectML/CPU 加速环境
zx-cli devices

# 列出 3 套豆包/即梦扁平矢量黄金提示词模板
zx-cli prompts

# 生成光滑矢量贴纸蓝图（默认 smooth 模式，支持 --die-cut none|white|double 与 --outline-width）
zx-cli generate "立绘.png" --mode smooth --die-cut double --outline-width 3.5 --preset artisan --template transparent --out "成品.info"

# 高精档默认开启同形叠色混色栈与同心软腮红（也可加 --solid-only 强制 100% 纯实色，或在 artisan 档加 --tone-stack 手动启用）
zx-cli generate "立绘.png" --mode smooth --preset master --template transparent --out "高精成品.info"

# 复杂折纸/厚涂图可切换精细几何雕刻模式
zx-cli generate "折纸立绘.jpg" --mode carve --preset artisan --template transparent --out "精雕成品.info"

# 仅生成 20 色画师赛璐璐色稿预审图
zx-cli draft "立绘.png" --out "draft.png"

# 已有 .info 一键瘦身并去纯色底变透底
zx-cli purify "原蓝图.info" --strip-bg --out "透底瘦身.info"

# 双人 / 情侣蓝图合图
zx-cli compose "主体A.info" "主体B.info" --template polka_dots --out "双人合图.info"

# 导出 8 秒逐层构建解压 GIF
zx-cli gif "成品.info" --bg white --out "逐层解压.gif"

# 5 项防翻车体检与 V1 官方 Codec 校验
zx-cli audit "成品.info"
zx-cli verify "成品.info"
```

---

## 隐私与安全声明

- 全部图像分割、赛璐璐编译、矢量分解、SDF 精修与 `.info` 编解码 100% 在本地执行。
- 仓库与发行版便携包**不包含任何 `.onnx` 权重文件或个人 API Key**；模型与 VLM 配置均按用户确认保存在本地运行目录。
