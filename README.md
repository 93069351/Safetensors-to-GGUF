# Safetensors → GGUF 转换器

一个 Windows 桌面的 **safetensors → GGUF** 图形化转换工具：把 HuggingFace 模型一键转成 llama.cpp 可直接加载的 GGUF，并支持量化压缩、批量排队转换与可选的 GPU（CUDA）后端。

作者：**By忧伤沙漏-QQ:986822925**

## 下载（Windows 免安装）

现成程序在 Releases 页：[v1.2.0 单文件版](https://github.com/93069351/Safetensors2GGUF/releases/latest) → `Safetensors2GGUF-v1.2.0.exe`（153.5 MiB）

- 免安装、免 Python：首次运行自动解压到 `%LOCALAPPDATA%\Safetensors2GGUF\v1.2.0`（约 90 秒 / 623 MB），之后秒开
- SHA256：`FF5405AC67AB74A2D7A91DC81355F49D8E3959367F5C7A8E918C4D0CEACBFF0C`
- 未做代码签名，SmartScreen 提示时选「更多信息 → 仍要运行」

![单模型转换](preview/单模型转换.png)

## 功能

- **格式转换**：F16 / BF16（纯格式转换，不量化）
- **量化压缩**：Q8_0 / Q6_K / Q5_K_M / Q5_K_S / Q4_K_M / Q4_K_S / Q3_K_M / Q3_K_S / Q2_K，附体积与精度说明
- **量化可选**：`只转换格式` / `转换 + 量化` 两段切换，档位随时可换；中间 F16 文件可选保留
- **批量排队**：一次加入多个模型（多选 / 扫描父目录 / 拖拽），统一档位后逐个串行转换，实时状态与日志，可随时停止
- **计算引擎**：CPU（内置）/ GPU（CUDA），CUDA 组件按需下载（约 350 MB）到 `runtime\gpu`，未安装自动回退 CPU
- **界面**：深色 / 浅色双主题（记住选择）、底部按钮栏常驻、进度条 + 实时日志、拖拽入窗
- **离线**：模型不出本机，转换与量化全部本地执行

![批量排队](preview/批量排队.png)

## 实现方式

后端完全基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) 官方工具链，本仓库只做界面与流程封装：

| 阶段 | 使用的工具 |
| --- | --- |
| safetensors → GGUF | `convert_hf_to_gguf.py`（llama.cpp `conversion/` 包，依赖 PyTorch） |
| 量化 | `llama-quantize.exe`（预编译二进制，K-quant 系列） |
| 界面 | PySide6（Qt 6）+ QSS 自绘，无第三方 UI 框架 |

运行环境为便携 Python 3.12（torch 2.11 CPU / transformers / sentencepiece / safetensors / numpy），用 PyInstaller 打包成桌面程序；发布版进一步把「界面 + Python + PyTorch + llama.cpp」压成单个自解压 exe（首次启动释放到 `%LOCALAPPDATA%`，约 161 MB）。

## 目录结构

```
.
├── src/
│   ├── main.py            # PySide6 界面、批量队列、GPU 组件安装器、主题
│   ├── pipeline.py        # 转换/量化流水线、运行环境定位、CLI 入口
│   ├── version_info.txt   # exe 版本资源（作者/版权信息）
│   └── assets/            # 图标、主题箭头等资源
├── docs/
│   ├── 使用说明.txt
│   └── 功能说明.md         # v1.2.0 详细说明（含 GPU 实测结论、FAQ）
└── preview/               # 界面截图
```

## 使用

1. 01 选择模型：选 HuggingFace 权重目录（含 `config.json` + `*.safetensors` + 分词器）或单个 `.safetensors`；
2. 02 选择输出路径与处理方式（F16/BF16 或量化档位，推荐 Q4_K_M）；
3. 03 点「开始转换」，进度与日志实时输出。

批量页：`添加模型目录…` 多选 / `扫描父目录…` 自动发现 / 拖拽加入 → 选统一输出目录与档位 → `开始队列`。

### 命令行

```bat
Safetensors2GGUF.exe --cli "--input" "D:\models\Qwen2.5-7B" "--output" "D:\gguf\qwen-q4.gguf" "--fmt" "Q4_K_M"
```

可选参数：`--fmt`、`--threads`、`--keep-intermediate`、`--engine cpu|cuda`、`--info-only`。

## 实测数据

测试模型：mini-llama（hidden 768 / 4 层 / vocab 32000，86.9M 参数，165.8 MB bf16）

| 项目 | 结果 |
| --- | --- |
| F16 转换 | 166.6 MB，39 张量，约 11–26 s |
| Q4_K_M | 55.0 MB（原权重 33%），5.2254 BPW，无 fallback |
| 批量队列（2 个模型） | 24.4 s 完成，两个产物各 57,662,944 字节 |
| GPU（CUDA）引擎 | Q4_K_M 16.2 s / 55.0 MB（与 CPU 版结果一致） |
| 单文件版复跑 | F16 174,726,112 字节、Q4_K_M 57,662,944 字节 |

## 关于 GPU（CUDA）

转换阶段是 PyTorch 逐张量读盘 + 写 GGUF，量化阶段的 K-quant 计算跑在 CPU，瓶颈都在磁盘/内存带宽。实测同一模型同一档位：**CPU 12.8–25 s，CUDA 16.2 s，产物完全一致**。

因此 GPU 组件做成可选：选择「GPU（CUDA）」时按需下载官方 CUDA 构建并安装到 `runtime\gpu`，量化命令确实由 CUDA 版 `llama-quantize` 执行；不装则自动回退 CPU。这份组件真正的价值在之后用 llama.cpp 做 GPU 推理。

## 构建说明

本仓库不含打包产物（exe 超过 GitHub 单文件 100 MB 限制）。若要自行构建：

1. 准备便携 Python 3.12，安装 `torch(cpu)`、`transformers`、`sentencepiece`、`safetensors`、`numpy`、`protobuf>=5`；
2. 下载 llama.cpp 预编译包，把 `llama-quantize.exe` 及依赖 DLL、`convert_hf_to_gguf.py`、`conversion/`、`gguf-py/` 放进 `runtime\llama`；
3. 用 PyInstaller 打包 `src\main.py`（`--windowed --onedir`，附带 `assets`）；
4. 把 `runtime` 放到 exe 同级目录即可运行（`pipeline.py` 会自动定位）。

## 许可

本工具为个人作品，后端遵循 llama.cpp 的上游许可；界面与封装代码可自由参考，转载请注明作者。
