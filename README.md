# ComfyUI-TELA-Bridge

把本机 [TELA](https://github.com/sfumato-ai/tela) C++/CUDA CLI（pi-H3 / MiniMax-H3）接入 ComfyUI 的桥接节点包。

TELA 在独立进程里完成推理与 DWD 解码；本桥接把 ComfyUI 的原生图（模型、CLIP、VAE、LoRA、提示词、参考素材、采样参数）反查为 `tela render` 命令行参数，再把产出的 mp4 解码回 ComfyUI 的 `IMAGE + AUDIO` 张量。权重不重复下载或复制，TELA 通过 `COMFYUI_MODELS` 读取同一份 ComfyUI 模型目录。

> 本仓库只含桥接插件源码，不含 TELA 可执行文件与模型权重；需自行安装 TELA CLI（已在 v0.6.1 验证）。

## 节点

| 节点 | 说明 |
|---|---|
| **TELA 极简采样器 (单采)** `TelaPiH3Render` | `SamplerCustomAdvanced` 同款 5 输入、0 widget；从隐藏 `PROMPT`/`UNIQUE_ID` 反查全部参数，可选 `decode_mode`、`tela_exe` 输入 |
| **TELA 极简采样器 (二采 SelfLift)** `TelaPiH3TwoStageSampler` | 输入签名与 `H3SelfLiftDualStageSampler` 一致，可直接顶替参考流二采；执行真两段潜空间放大（低采 → `--latent-upscaler` → 高采细化，保留 DWD 解码），步数按实际总步数自动校准 2step / 4step 适配器 |
| **TELA 实时预览 (生成中)** `TelaLivePreview` | 解码 TELA 的 Kitty 预览流；支持 `preview_fps` (1–24)、`preview_frames`、`preview_width`/`preview_height`（0=跟随节点大小，可拖拽缩放） |
| **TELA 停止开关** `TelaStopSwitch` | 写入/清除 `STOP.txt` 强制中止运行中的 `tela.exe`；ComfyUI 停止按钮亦可直接中断 |

另注册 `pi-H3 Adapter (2 or 4 steps)` 兼容节点，以及一组内部零显存 shadow loader：采样前自动把上游加载器与 pi-H3 节点替换为同名输出类型的轻量壳，避免 ComfyUI 侧与 TELA 进程重复占用显存。

## 核心能力

- **零 widget 设计**：所有模型 / 提示词 / 参考媒体 / 采样参数来自原生 ComfyUI 节点，采样器可直接放进现有 H3 / pi-H3 工作流替换原采样器。
- **单采 + 二采**：单采走 `tela render` 标准 pi-H3 路径；二采走真两段 SelfLift，`--steps` 自动由总步数与低采步数推导，并按实际步数选择 2step / 4step 适配器。
- **显存隔离**：shadow handler 在加载时替换上游节点（设置 `TELA_BRIDGE_NATIVE_LOADERS=0` 可关闭，改用真实 ComfyUI 加载器）；步骤失败时对 `CreateProcessW 87` 自动重试。
- **生成中实时预览**：后端解码 Kitty 预览帧，前端 `web/tela_live_preview.js` 推送到预览节点，节点可自由拖大。
- **停止控制**：ComfyUI 停止按钮 / `TelaStopSwitch` 均可立刻结束渲染子进程。预览帧由后端通过 ComfyUI 自带的 `tela_live_preview` 事件推送到前端节点。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Rinclewoo/ComfyUI-TELA-Bridge.git
```

1. 安装官方 TELA CLI（Windows `tela.exe` / Linux `tela`，建议 v0.6.1+），确保 `ffmpeg` / `ffprobe` 位于 TELA 可执行文件同目录或 `PATH`。
2. 让桥接找到 TELA：设置环境变量 `TELA_EXE` 指向可执行文件，或把 `tela` 加入 `PATH`，或安装到常见目录（`~/.tela/bin`、`D:\TELA\bin`、`C:\TELA\bin`、`/opt/tela/bin` 等）。也可在采样器 `tela_exe` 输入上临时覆盖。
3. 重启 ComfyUI，浏览器 Ctrl+F5 刷新加载 `web/` 前端脚本。

依赖：`torch`、`numpy`、`Pillow`、`folder_paths`（均为 ComfyUI 自带），无需额外 pip 安装。

## 环境变量

| 变量 | 说明 |
|---|---|
| `TELA_EXE` / `TELA_BIN` | 显式指定 TELA 可执行文件（或所在目录），优先级最高 |
| `COMFYUI_MODELS` | 覆盖 ComfyUI 模型目录，默认使用 `folder_paths.models_dir` |
| `TELA_MODELS` | TELA 模型根目录，默认 `~/.tela/models` |
| `TELA_CACHE` | 缓存与临时交换目录，默认 `~/.cache/tela`；`STOP.txt` 位于 `<TELA_CACHE>/tela_bridge/STOP.txt` |
| `TELA_OUTPUT_DIR` | 输出目录，默认 `<tela-root>/output`，否则 `~/tela-output` |
| `TELA_FFMPEG` / `TELA_FFPROBE` | 覆盖 `ffmpeg` / `ffprobe` 路径 |
| `TELA_BRIDGE_NATIVE_LOADERS=0` | 关闭上游 shadow loader 替换（ComfyUI 侧将真实加载权重） |

## 许可

MIT，见 [LICENSE](LICENSE)。TELA CLI 为第三方二进制，须遵守其自身许可与第三方声明。
