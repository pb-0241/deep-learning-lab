# FireGuard AI — 智能火灾与烟雾检测系统

FireGuard AI 是一个基于 YOLO11 的火焰与烟雾目标检测课程设计项目。系统使用 PyQt5 构建桌面界面，结合 OpenCV 读取和处理图片、视频及摄像头画面，并提供连续帧预警、检测记录和结果回放等功能。

> 本项目用于课程设计与技术演示，不替代经过认证的火灾报警系统或专业消防设备。

## 1. 核心功能

| 模块 | 功能 |
|---|---|
| 图片检测 | 选择本地图片，识别 Fire / Smoke 并显示检测框与置信度 |
| 视频检测 | 对本地视频逐帧执行检测，并保存带检测标注的视频 |
| 视频回放 | 回放已经生成并保存在本地的视频检测结果 |
| 摄像头检测 | 调用本机摄像头进行实时火焰与烟雾检测 |
| 智能预警 | 根据连续多帧检测结果触发软件预警，降低单帧误检造成的干扰 |
| 历史记录 | 保存检测任务信息和结果文件路径，便于查询与追溯 |
| 模型实验室 | 展示模型文件信息、检测类别和训练验证指标 |
| 系统设置 | 配置置信度阈值、IoU 阈值、摄像头编号和预警帧数等参数 |
| 摄像头录像 | 当前版本提供录像相关操作；请以实际设备验收结果为准 |

检测类别：

- `Fire`：火焰
- `Smoke`：烟雾

检测框数量、逐帧累计数量与实际火灾事件数量并不相同。模型输出及软件预警仅供辅助观察，不能作为现场消防安全决策的唯一依据。

## 2. 技术栈

- Python 3.9
- YOLO11n / Ultralytics
- PyTorch
- PyQt5
- OpenCV
- CSV / JSON

### 开发环境参考

| 组件 | 开发环境版本 |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.0.0 + CUDA 11.8 |
| Ultralytics | 8.4.102 |
| PyQt5 | 5.15.11 |
| OpenCV | 4.8.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB） |

以上为开发时使用的环境配置。其他电脑需要根据操作系统、显卡驱动和硬件情况调整 PyTorch 安装方式。

## 3. 项目目录

```text
FireGuard-AI/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── ui/
│   └── main_window.py
├── detection/
│   ├── video_detector.py
│   ├── alert_manager.py
│   ├── history_manager.py
│   └── config_manager.py
├── models/
│   └── fireguard_best.pt
├── config/
│   └── settings.json
├── records/       # 运行时生成检测记录；个人 CSV 不提交
├── results/       # 运行时生成检测结果；结果文件不提交
├── screenshots/   # 项目实际运行截图
└── demo/          # 最终项目演示视频
```

## 4. 模型信息

- 模型：YOLO11n
- 权重文件：`models/fireguard_best.pt`
- 类别：`Fire`、`Smoke`

所选 `fire_smoke_train-5` 权重此前验证结果：

| 指标 | 数值 |
|---|---:|
| Precision | 67.92% |
| Recall | 52.21% |
| mAP@0.5 | 57.36% |
| mAP@0.5:0.95 | 33.37% |

以上是特定验证集上的目标检测评估指标，不是日常应用中的分类准确率。实际效果会受场景、光照、目标尺寸、遮挡和阈值设置影响。

## 5. 环境安装

### 5.1 安装 Python 环境

推荐使用 Conda 创建独立环境：

```bash
conda create -n fireguard python=3.9 -y
conda activate fireguard
```

也可以使用已经安装好的 Python 3.9 环境。

### 5.2 安装依赖

在项目根目录（即包含 `main.py` 和 `requirements.txt` 的目录）执行：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` 中的 PyTorch 版本按 CUDA 11.8 开发环境配置。若使用 CPU 或其他 CUDA 环境，请根据本机情况调整 PyTorch 与 Torchvision 的安装版本，并确认其与 Ultralytics 兼容。

## 6. 模型文件

运行前确认以下文件存在：

```text
models/fireguard_best.pt
```

本仓库计划随项目提供该权重文件。若模型文件通过其他渠道单独分发，请将其放入 `models/` 目录，并确认模型及训练数据相关许可允许相应用途。

## 7. 启动项目

先在终端进入下载或克隆后的项目根目录，然后执行：

```bash
conda activate fireguard
python main.py
```

如果使用普通 Python 环境，则激活对应环境后执行：

```bash
python main.py
```

项目文件和模型使用相对于项目目录的路径。运行时生成的检测图片、视频和记录会保存在项目目录下的 `results/` 与 `records/` 文件夹中。

## 8. 演示材料

最终演示视频：

```text
demo/FireGuard_AI_Final_Demo.mp4
```

可在 GitHub 仓库中打开 `demo/` 目录查看演示文件。演示视频较大，仓库使用 Git LFS 管理时，需要安装并配置 Git LFS 后再克隆完整视频。

系统截图可放入 `screenshots/` 目录。请只提交真实运行截图，不要使用示意图替代实际界面。

## 9. 注意事项

- 首次启动前确认模型权重文件存在，且依赖安装成功。
- 摄像头编号通常为 `0`；若电脑有多个摄像头，可能需要调整设置。
- 置信度阈值越低，通常保留的候选检测框越多，但误检可能增加；阈值越高，漏检风险可能增加。
- 视频检测和摄像头录像会占用计算资源与磁盘空间，请确保有足够可用空间。
- 公开上传前，请检查截图、录像和 CSV 记录中是否包含个人路径、隐私画面或其他敏感信息。
- 上传模型、数据集和第三方素材前，请确认相应许可证及分发条件。

## 10. 致谢

本项目使用 Ultralytics YOLO、PyTorch、OpenCV 和 PyQt5 等开源技术。请遵守相关项目的许可证和使用条款。

---

**Project:** FireGuard AI  
**Purpose:** AI-based fire and smoke detection demonstration  
**Model:** YOLO11n  
**Classes:** Fire / Smoke
