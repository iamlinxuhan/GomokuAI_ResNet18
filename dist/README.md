# 五子棋 AI 训练与对弈包

Windows x64 · 第 72 轮对弈模型 · 第 96 轮训练断点

普通电脑推荐 [CPU 便携版](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-CPU.zip)。完整解压到本机可写目录后，双击 `GomokuAI.exe`。程序自带 Python 和 PyTorch，可以离线使用。请保留同目录下的 `app` 和 `runtime`。

| 选择 | 下载 | 适用场景 |
| --- | --- | --- |
| CPU 便携版 | [ZIP，223 MB](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-CPU.zip) | Intel 或 AMD 处理器，内置 PyTorch 2.11.0 CPU 版 |
| 自动选择版 | [Windows 下载与合并工具](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/Get-GomokuAuto.cmd) · [查看脚本](Get-GomokuAuto.cmd) | 还原 4.10 GB ZIP，启动时依次试算 NVIDIA CUDA 12.8、Intel XPU、CPU |
| 源码与完整训练档案 | [ZIP，78.1 MB](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI_ResNet18-selfplay.zip) | 开发、复核对局或从第 96 轮续训，按包内 README 配置依赖 |

三个原包由[贡献者分叉的 Release](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/tag/selfplay-r72-20261228)托管。本目录只保存下载说明、工具和 [SHA-256 校验值](SHA256SUMS.txt)。如需带权重的源码，请选择表内的源码 ZIP。GitHub 自动生成的 `Source code` 只对应分发说明所在提交。

## 使用自动选择版

1. 在可写目录中保存 `Get-GomokuAuto.cmd`，双击运行。工具只从上面的固定版本下载缺少的分卷，核对 SHA-256，再生成 `GomokuAI-Windows-Auto.zip`。不会运行下载的程序或安装驱动。
2. 网络中断时可再次双击。已通过校验的分卷会被复用。已有文件校验失败时，先移走提示的文件再重试。分卷、ZIP 和解压内容合计约 15.6 GB，建议预留 18 GB 空间。
3. 也可以手动下载 8 个分卷到同一目录，保持原文件名，然后运行工具，或用支持分卷的解压工具打开 `.001`。分卷按文件名顺序拼接即可恢复原始 ZIP。

[001](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.001) · [002](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.002) · [003](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.003) · [004](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.004) · [005](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.005) · [006](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.006) · [007](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.007) · [008](https://github.com/ZXC668293/GomokuAI_ResNet18/releases/download/selfplay-r72-20261228/GomokuAI-Windows-Auto.zip.008)

已在 AMD CPU 和 NVIDIA RTX 4060 Laptop 上测试训练，并验证无可用显卡时的 CPU 回退。Intel XPU 运行库已打包，尚无 Intel 显卡实机训练结果。显卡加速仍需合适的硬件和驱动。参见 [PyTorch 的 Intel GPU 支持说明](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)。

## 开始训练

- 先打开 `完整训练计划.html`。第 2 节介绍日常训练，第 3 节介绍 C++ 示范及陪练，第 4 节记录本次 96 轮训练方法。`自对弈实测.html` 可以重放 7,200 局独立对战。
- 便携版选「持续自对弈训练」，建议先用 2 个 CPU 线程试跑 1 轮。以第 72 轮权重起步，本地轮次从 0 算起。退出前点「保存并停止」，存档写入 EXE 旁的 `models`。迁移前请先备份两边的目录。
- 要延续第 96 轮的经验池和优化器，请使用源码包。主线已完成 42,313 局、61,240 次更新，24 次换色考核中有 7 次晋级。第 96 轮未达到晋级线，默认对弈仍用第 72 轮。
- `C++陪练.cmd` 使用独立分支。`高等级对战.cmd` 由使用者自行启动，按换色对保存进度。不同设备、开局和搜索预算的结果应分别比较。

## 校验

在下载目录中打开 PowerShell，将文件名换成要验证的文件，并与 [SHA256SUMS.txt](SHA256SUMS.txt) 中对应的一行比较。

```powershell
Get-FileHash -LiteralPath .\GomokuAI-Windows-CPU.zip -Algorithm SHA256
```

也可在 Windows 命令提示符中运行 `certutil -hashfile GomokuAI-Windows-CPU.zip SHA256`。

Windows 启动器未做代码签名。可在完整解压后运行 `.\GomokuTrain.exe --check`，查看同目录的 `device_check.json`。
