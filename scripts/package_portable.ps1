#Requires -Version 5.1
<#
.SYNOPSIS
  打包《诛仙绘境》ZX Blueprint Studio Windows x64 绿色便携版（~35-45MB，零内置模型权重）。
.DESCRIPTION
  1. 执行 `cargo build --release --workspace` 编译零黑框独立桌面端 `zx-desktop.exe` 与伴随命令行 `zx-cli.exe`。
  2. 收集或按需拉取官方 `onnxruntime.dll` 与 `DirectML.dll`（供模型中心 DirectML 跨 N/A/核显加速）。
  3. 生成 `README_使用说明.txt` 与空 `models/` 占位说明（绝不打包 `.onnx` 权重或 `user_config.json`）。
  4. 输出便携目录 `dist/ZX-Blueprint-Studio-win64/` 与压缩包 `dist/ZX-Blueprint-Studio-win64-portable.zip`。
#>
[CmdletBinding()]
param(
    [string]$Version = "1.1.0",
    [switch]$SkipBuild,
    [switch]$SkipRuntimeFetch
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistRoot = Join-Path $RepoRoot "dist"
$StageName = "ZX-Blueprint-Studio-v$Version-win64"
$StageDir = Join-Path $DistRoot $StageName
$ZipPath = Join-Path $DistRoot "$StageName-portable.zip"
$RuntimeCache = Join-Path $RepoRoot "target\runtime_dlls"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  《诛仙绘境》ZX Blueprint Studio v$Version 绿色便携打包器" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

Push-Location $RepoRoot
try {
    if (-not $SkipBuild) {
        Write-Host "[1/4] 编译 Release 二进制 (zx-desktop + zx-cli)..." -ForegroundColor Green
        cargo build --release --workspace
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release 失败 (exit=$LASTEXITCODE)" }
    } else {
        Write-Host "[1/4] 跳过编译（复用已有 target/release 产物）..." -ForegroundColor Yellow
    }

    $DesktopExe = Join-Path $RepoRoot "target\release\zx-desktop.exe"
    $CliExe = Join-Path $RepoRoot "target\release\zx-cli.exe"
    if (-not (Test-Path $DesktopExe)) { throw "未找到 $DesktopExe" }
    if (-not (Test-Path $CliExe)) { throw "未找到 $CliExe" }

    Write-Host "[2/4] 组装便携目录: $StageDir" -ForegroundColor Green
    if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
    New-Item -ItemType Directory -Path $StageDir -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $StageDir "models") -Force | Out-Null

    Copy-Item $DesktopExe (Join-Path $StageDir "ZXBlueprintStudio.exe")
    Copy-Item $CliExe (Join-Path $StageDir "zx-cli.exe")

    # 收集 onnxruntime.dll 与 DirectML.dll（优先本地缓存/target，其次可选官方 NuGet）
    Write-Host "[3/4] 收集 ONNX Runtime + DirectML 运行库..." -ForegroundColor Green
    New-Item -ItemType Directory -Path $RuntimeCache -Force | Out-Null

    $OrtDll = Join-Path $RuntimeCache "onnxruntime.dll"
    $DmlDll = Join-Path $RuntimeCache "DirectML.dll"

    # 若 target/release 或本机缓存中已存在则直接复用
    foreach ($searchRoot in @((Join-Path $RepoRoot "target\release"), (Join-Path $RepoRoot "target\release\deps"))) {
        if (-not (Test-Path $OrtDll) -and (Test-Path (Join-Path $searchRoot "onnxruntime.dll"))) {
            Copy-Item (Join-Path $searchRoot "onnxruntime.dll") $OrtDll
        }
        if (-not (Test-Path $DmlDll) -and (Test-Path (Join-Path $searchRoot "DirectML.dll"))) {
            Copy-Item (Join-Path $searchRoot "DirectML.dll") $DmlDll
        }
    }

    # 若缺失且未指定 -SkipRuntimeFetch，从官方 NuGet 获取 Microsoft.ML.OnnxRuntime.DirectML 与 Microsoft.AI.DirectML
    if ((-not $SkipRuntimeFetch) -and ((-not (Test-Path $OrtDll)) -or (-not (Test-Path $DmlDll)))) {
        try {
            $tmpPkg = Join-Path $RuntimeCache "_nuget_tmp"
            if (Test-Path $tmpPkg) { Remove-Item -Recurse -Force $tmpPkg }
            New-Item -ItemType Directory -Path $tmpPkg -Force | Out-Null

            if (-not (Test-Path $OrtDll)) {
                $ortNupkg = Join-Path $tmpPkg "ort_dml.zip"
                Write-Host "  -> 下载官方 Microsoft.ML.OnnxRuntime.DirectML (1.20.1)..." -ForegroundColor DarkCyan
                Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.20.1" -OutFile $ortNupkg -TimeoutSec 60
                Expand-Archive -Path $ortNupkg -DestinationPath (Join-Path $tmpPkg "ort") -Force
                $foundOrt = Get-ChildItem (Join-Path $tmpPkg "ort") -Recurse -Filter "onnxruntime.dll" | Where-Object { $_.FullName -match "win-x64" } | Select-Object -First 1
                if ($foundOrt) { Copy-Item $foundOrt.FullName $OrtDll }
            }
            if (-not (Test-Path $DmlDll)) {
                $dmlNupkg = Join-Path $tmpPkg "directml.zip"
                Write-Host "  -> 下载官方 Microsoft.AI.DirectML (1.15.4)..." -ForegroundColor DarkCyan
                Invoke-WebRequest -Uri "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/1.15.4" -OutFile $dmlNupkg -TimeoutSec 60
                Expand-Archive -Path $dmlNupkg -DestinationPath (Join-Path $tmpPkg "dml") -Force
                $foundDml = Get-ChildItem (Join-Path $tmpPkg "dml") -Recurse -Filter "DirectML.dll" | Where-Object { $_.FullName -match "x64-win" } | Select-Object -First 1
                if ($foundDml) { Copy-Item $foundDml.FullName $DmlDll }
            }
            Remove-Item -Recurse -Force $tmpPkg -ErrorAction SilentlyContinue
        } catch {
            Write-Warning "自动拉取 DirectML/ONNXRuntime 运行库失败（将保留纯 Rust 兜底运行模式）: $_"
        }
    }

    if (Test-Path $OrtDll) { Copy-Item $OrtDll (Join-Path $StageDir "onnxruntime.dll") }
    if (Test-Path $DmlDll) { Copy-Item $DmlDll (Join-Path $StageDir "DirectML.dll") }

    # 写入用户友好的中文使用说明
    $ReadmeTxt = @"
《诛仙绘境》ZX Blueprint Studio v$Version — Windows x64 绿色便携版
================================================================

一、快速上手（免安装、零 Python/Node 依赖）
1. 将本压缩包完整解压至任意本地目录（勿在压缩包内直接运行）。
2. 双击「ZXBlueprintStudio.exe」（《诛仙绘境》）即可启动原生桌面窗口，无黑框弹窗。
3. 拖入任意角色立绘 / 截图 / 二次元插画（支持 Ctrl+V 粘贴），默认采用「光滑矢量叠层」
   达标即停绝不硬凑 400 层，通过右侧 5 项体检绿灯后点击「导出 .info」即可导入《诛仙世界》个人主页！

【最佳实践：豆包提示词 + 光滑矢量模式（卡比/小樱级极净蓝图）】
- 若原图是复杂厚涂、写实或细碎渐变图，点击顶部「✨ 扁平矢量底图助手」：
  1) 一键复制内置 3 套黄金提示词（默认附带《诛仙世界》官方 20 色色卡约束），发给豆包/即梦生成扁平矢量底图；
  2) 或在「API 一键图生图直连」配置自己的 Key 直接重绘并应用；
  3) 拖回本软件开启「光滑矢量叠层」+ 可选「纯白/双层彩白模切粗边」，60~160 层即出超平整商业级蓝图！

二、国内高速 AI 模型中心（可选增强）
- 本绿色包默认不含大体积 .onnx 模型权重，开箱即用纯 Rust 算法引擎。
- 点击右上角「模型中心」，可一键按需下载「轻量档 / 中等档（推荐）/ 高级档」，
  自动通过 ModelScope / HF-Mirror 国内高速镜像断点续传至本目录 models/ 文件夹。
- 也支持在「高级管理」中直接导入本机已有的 .onnx 模型文件。

三、命令行伴随工具（批量处理 / 自动化评测）
  zx-cli.exe devices
  zx-cli.exe generate "立绘.png" --preset artisan --template transparent --out "输出.info"
  zx-cli.exe draft    "立绘.png" --out "色稿预览.png"
  zx-cli.exe purify   "旧蓝图.info" --strip-bg --out "透底瘦身版.info"
  zx-cli.exe compose  "左.info" "右.info" --out "情侣合图.info"
  zx-cli.exe gif      "蓝图.info" --out "逐层解压8秒.gif"
  zx-cli.exe verify   "蓝图.info"

四、安全与隐私
- 所有图像处理与蓝图生成均在本机完成。
- 如使用「AI画师策划」功能，API Key 仅保存于本目录 user_config.json，绝不上传至第三方统计服务。
- 导入游戏前建议先备份原有个人主页蓝图。
"@
    Set-Content -Path (Join-Path $StageDir "README_使用说明.txt") -Value $ReadmeTxt -Encoding UTF8

    # 严格核查：零 .onnx 模型、零个人密钥
    $leaked = Get-ChildItem $StageDir -Recurse | Where-Object { $_.Extension -eq ".onnx" -or $_.Name -eq "user_config.json" }
    if ($leaked) {
        throw "安全校验失败：打包目录包含禁止入包文件：$($leaked.FullName -join ', ')"
    }

    Write-Host "[4/4] 压缩便携包: $ZipPath" -ForegroundColor Green
    if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
    Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal

    $dirBytes = (Get-ChildItem $StageDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $zipBytes = (Get-Item $ZipPath).Length
    Write-Host ""
    Write-Host "打包完成！" -ForegroundColor Green
    Write-Host ("  便携目录 : {0} ({1:N2} MB)" -f $StageDir, ($dirBytes / 1MB))
    Write-Host ("  压缩归档 : {0} ({1:N2} MB)" -f $ZipPath, ($zipBytes / 1MB))
    Write-Host "  目录清单 :"
    Get-ChildItem $StageDir | ForEach-Object {
        $sz = if ($_.PSIsContainer) { "<DIR>" } else { "{0:N2} MB" -f ($_.Length / 1MB) }
        Write-Host ("    - {0,-24} {1}" -f $_.Name, $sz)
    }
} finally {
    Pop-Location
}
