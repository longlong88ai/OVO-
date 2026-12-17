# OVO 室内语义建图、物品分割与三维定位

面向机器狗室内巡检的阶段实验代码。包括 OVO 开放词汇语义建图、YOLO 二维实例分割、RGB-D 反投影提取独立物品点云、跨帧融合、三维定位和包围盒地图。

## 代码组成

| 文件或目录 | 功能 |
|---|---|
| `external/OVO` | **上游 OVO Git submodule**，锁定实际使用的 commit `e0d16f7a459ea5451540c50ac264b00aca3aeb85`，含上游代码和 SAM2 / Perception Encoder 的递归依赖 |
| `tools/run_ovo_replica.py` | 使用此次实验配置运行 Replica 的 OVO、segment、eval |
| `tools/export_ovo_results.py` | 从可信本地 OVO 检查点导出彩色 PLY、文字查询和物体中心；导出官方逐点预测在参考网格上的语义 PLY |
| `tools/prepare_go2w_bag.py` | 将三份 ROS2 bag 的 RGB、深度和 odom 按时间配对、转换为 Replica 格式 |
| `tools/office2_segment_2d.py` | YOLO11n-seg 实例分割、逐帧叠加图、二值 Mask、类别与置信度 |
| `tools/office2_extract_objects_3d.py` | 原始深度反投影、连续深度表面过滤、世界坐标变换、单帧物品 PLY |
| `tools/office2_map_conference_table.py` | 会议桌关联、体素融合、AABB、地图及反投影视觉验证 |
| `tools/office2_map_furniture.py` | 椅子、转角沙发跨帧关联、已复核的组件合并、室内家具地图 |
| `tools/pack_office2_handoff.py` | 校验地图与物品的坐标、框范围和颜色后生成交接 ZIP |
| `tools/prepare_assets.py`、`configs/assets.json` | 下载或离线导入并校验模型权重，准备 Replica 数据 |
| `tools/run_rgbd_objects.py`、`tools/map_objects_generic.py` | 根据其他 RGB-D 场景自动分割、反投影、跨帧关联及地图输出 |
| `scripts/setup_env.sh`、`scripts/run_demo.sh` | 新电脑环境安装与一键示例 |
| `configs/` | Replica 室内相机与 OVO 场景配置 |

上游 OVO 的代码、许可及论文来源见 [tberriel/OVO](https://github.com/tberriel/OVO)。本仓库通过子模块获取对应版本，不复制第三方权重。YOLO 权重与 Ultralytics 依赖按各自许可使用。

## 快速开始（Ubuntu 或 Windows WSL2）

面向新同事的入口。推荐 Python 3.11、Git、curl 和 NVIDIA CUDA 可用的 GPU。本机验证使用 RTX 4080 SUPER 16 GB 显存；OVO 20 帧测试峰值显存约 10.8 GiB，建议 16 GB 显存。首次在线安装需下载约 8 GB 模型、12.4 GB Replica 原始压缩包（选取场景解压）、Python 环境和依赖，建议预留约 40 GB 以上磁盘空间。

```bash
git clone --recurse-submodules https://github.com/longlong88ai/OVO-.git
cd OVO-
bash scripts/setup_env.sh --profile all
.venv_ovo/bin/python tools/prepare_assets.py --profile all --download-replica --scenes office2
bash scripts/run_demo.sh --scene office2 --mode all
```

默认示例先执行 OVO 的 20 帧流程，然后做 RGB-D 物品识别、多帧融合和候选房间地图。生成结果位于 pointcloud_results/demo_<scene>_<time>/，完整帧序列 OVO 可加 `--full-ovo`。如需要等价于已人工复核的 office2 七件家具地图，按照第 4 节的固定流程运行。

在同一个安装好的电脑上测试其他房间：

```bash
.venv_ovo/bin/python tools/prepare_assets.py --profile data --download-replica --scenes room0
bash scripts/run_demo.sh --scene room0 --mode all
# 只测物品识别和3D定位（无需运行 OVO）
bash scripts/run_demo.sh --scene room0 --mode rgbd --stride 50
```

本次在新整理的工程目录中实际运行 room0 的 20 帧 OVO 建图、40 帧 YOLO 分割及三维物品融合，并确认得到 6 个自动候选（4 把椅子、2 张沙发）。自动结果仍需人工检查。

## 1. 环境安装

`scripts/setup_env.sh` 自动建立两个独立 Python 3.11 环境。OVO 和 YOLO 使用 PyTorch 2.5.1、torchvision 0.20.1 的 CUDA 12.1 wheel；依赖版本详见 requirements 文件。OVO 在本次实验中使用 vanilla 路径，从 Replica 读取位姿。SAM2 和 Perception Encoder 按 Git 子模块固定版本使用源码，运行脚本自动设置 PYTHONPATH；SigLIP 推理无需安装 Perception Encoder 的全量评测/训练额外依赖。

若 Python 3.11 不在 PATH，可以指定解释器：

```bash
bash scripts/setup_env.sh --profile all --python /path/to/python3.11
```

仅运行 RGB-D/YOLO 工作时可建立轻量环境（YOLO 有 CPU 回退，OVO 建图仍需满足 GPU 条件）：

```bash
bash scripts/setup_env.sh --profile yolo
.venv_yolo/bin/python tools/prepare_assets.py --profile yolo --download-replica --scenes office2
bash scripts/run_demo.sh --scene office2 --mode rgbd
```

如只运行 YOLO 且没有 NVIDIA GPU，可给 setup_env.sh 指定 `--torch-index https://download.pytorch.org/whl/cpu`。已有 CUDA 环境也可以通过 OVO_PYTHON、YOLO_PYTHON 环境变量指定自己的 Python 解释器路径。

## 2. 权重、数据自动下载与离线导入

[configs/assets.json](configs/assets.json) 固定了实际测试过的模型下载地址、版本和 SHA-256 校验值：

| 权重 | 大小（约） | 来源 |
|---|---:|---|
| YOLO11n-seg v8.3.0 | 6.2 MB | Ultralytics 官方 release |
| SAM2.1 Hiera Large | 898 MB | Meta 官方下载 |
| OVO 特征融合 model.pt | 3.60 GB | OVO 官方 Google Drive |
| SigLIP-384 + tokenizer | 3.51 GB | Hugging Face 固定 revision |

`prepare_assets.py` 会检查已有模型、从官方来源下载缺失文件并验证 SHA-256。SigLIP 使用项目内的固定版本缓存，后续 OVO 自动离线读取该缓存。GitHub 普通 Git 不能直接存储这些大模型（[文件大小限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)），且各权重遵循上游分发条件，因此仅提交下载及校验代码。原始实测数据、模型文件与运行输出不进入 Git 历史。

已有 Replica 数据时可替代下载：

```bash
.venv_ovo/bin/python tools/prepare_assets.py --profile all --replica-dir /path/to/Replica --scenes office2 room0
# 或从已有压缩包提取选定场景
.venv_ovo/bin/python tools/prepare_assets.py --profile all --replica-zip /path/to/Replica.zip --scenes office2 room0
```

若某台电脑访问 Google Drive/Hugging Face 较困难，可在有完整权重的电脑上导出便携目录，再复制到同事电脑：

```bash
.venv_ovo/bin/python tools/prepare_assets.py --profile all --verify-only --export-assets /path/to/ovo_weights
# 在接收端导入该目录，按 SHA-256 核对
.venv_ovo/bin/python tools/prepare_assets.py --profile all --asset-dir /path/to/ovo_weights --replica-dir /path/to/Replica
```

也可以把未完成的某个模型从官方地址下载至同一个目录，文件名为 yolo11n-seg.pt、sam2.1_hiera_large.pt、model.pt，SigLIP 采用 siglip/ 下的对应文件。Google Drive 下载限额或网络受限时，请从 OVO 官方数据说明中的链接取得 model.pt，再通过 --asset-dir 导入。原始数据的获取、许可及权重链接见 [OVO 数据说明](https://github.com/tberriel/OVO/tree/e0d16f7a459ea5451540c50ac264b00aca3aeb85/data/input)。

数据准备脚本会核对 RGB 与深度帧号、traj.txt 的 4×4 位姿行、参考网格与官方标签。期望目录结构如下。

```text
OVO-/
  external/OVO/data/input/
    Datasets/Replica/
      office2/results/frame000000.jpg
      office2/results/depth000000.png
      office2/traj.txt
      office2_mesh.ply
      semantic_gt/
    sam_ckpts/sam2.1_hiera_large.pt
    weights_predictor/base/{model.pt,hparams.yaml}
  models/yolo11n-seg.pt
  .cache/huggingface/   # 已校验 SigLIP 缓存
  configs/
  tools/
  pointcloud_results/   # 本地生成，Git 忽略
```

验证权重和指定场景：

```bash
.venv_ovo/bin/python tools/prepare_assets.py --profile all --verify-only --prepare-replica --scenes office2
```

## 3. OVO 语义建图和文字查询

```bash
source .venv_ovo/bin/activate
# 先使用 20 帧检查
python tools/run_ovo_replica.py --scene office2 --experiment office2_smoke20 --frame-limit 20 --run
# 完整运行并对参考网格预测与评估
python tools/run_ovo_replica.py --scene office2 --experiment office2_full --run --segment --eval
```

全序列默认配置为 resize_ratio=0.5、downscale_res=4、map_every=10。输入包含 RGB、深度和相机位姿。输出位于 `external/OVO/data/output/Replica/office2_full/`，其中 `office2/ovo_map.ckpt` 是 OVO 的地图模型，`replica/office2.txt` 为官方参考网格预测标签，`instance_pred/` 为实例掩码。

```bash
python tools/export_ovo_results.py \
  --scene-dir external/OVO/data/output/Replica/office2_full/office2 \
  --mesh external/OVO/data/input/Datasets/Replica/office2_mesh.ply \
  --labels external/OVO/data/output/Replica/office2_full/replica/office2.txt \
  --queries chair table sofa monitor wall floor \
  --output pointcloud_results/ovo_office2_export
```

输出重建地图彩色 PLY、语义参考网格 PLY 和 text_queries.json。语义 PLY 在 Replica 参考网格上着色，不等同于独立重建的网格。相似度分数不是准确率。

还可用 `--scene office1`、`room0`、`room1` 分别运行。场景评估结果详见 [实验记录](docs/experiments.md)。

### Go2W bag 临时流程验证

在已配置 ROS2 的环境中运行导出脚本，使用实际 bag 目录及名称。以下为本次临时假设下的验证方法。深度尺度、相机外参、RGB-D 对齐和尚未核实的时间关系均需要实测标定。

```bash
source /opt/ros/humble/setup.bash
python3 tools/prepare_go2w_bag.py --bag-root /path/to/lidar_bag_exports \
  --stem YOUR_BAG_NAME --scene go2w_bag_full_provisional --offset-seconds 0 \
  --frames 0 --depth-scale 1000 --max-depth-m 5 --assume-forward-optical
```

若已获得真实相机到机体外参，可使用 `--camera-to-base camera_to_base.txt` 替代临时假设。用 `configs/replica/go2w_bag_full_provisional.yaml` 设置相机内参与深度尺度，按实际设备参数修改后运行 OVO：

```bash
source .venv_ovo/bin/activate
python tools/run_ovo_replica.py --scene go2w_bag_full_provisional --experiment go2w_full --run
```

这类序列没有 Replica 真值标签与网格，适合使用 checkpoint 导出功能检查流程。不能运行 Replica 的参考网格评估。

## 4. office2 物品识别、3D 提取和静态地图

以下四个步骤分别复现实验中的二维分割、独立物品点云、会议桌关联与完整家具地图。脚本均会拒绝覆写既有结果目录；重新运行时请使用新的工作目录或先备份之前的结果。

```bash
source .venv_yolo/bin/activate
python tools/office2_segment_2d.py --stride 25 --confidence 0.35 \
  --output pointcloud_results/office2_instance_2d
python tools/office2_extract_objects_3d.py \
  --output pointcloud_results/office2_object_clouds
python tools/office2_map_conference_table.py \
  --output pointcloud_results/office2_table_001
python tools/office2_map_furniture.py \
  --output pointcloud_results/office2_furniture_map
python tools/pack_office2_handoff.py \
  --output pointcloud_results/office2_static_map_handoff.zip
```

物品识别流程：

1. YOLO11n-seg 输出原图尺寸的实例掩码、类别、检测框和置信度。
2. 对齐每帧的深度图与 mask。原始分辨率 1200×680，fx=fy=600，cx=599.5，cy=339.5，深度原值除以 6553.5 得到米。通过针孔模型反投影，过滤无效深度与相邻像素深度突变。
3. 使用 Replica traj.txt 中的相机到世界矩阵转换，按实例输出独立 RGB PLY。
4. 会议桌用第 225、375 帧作参照；距离阈值 5 cm，最低重叠比例 80%。对其余椅子和沙发建立跨帧点云近邻关联组，结合 RGB 原图复核组件。
5. 以 2 cm 体素融合，计算 AABB 的中心、最小和最大角及尺寸、每个物品编号、颜色。输出世界坐标统一的 PLY、物品 CSV/JSON、地图图像和交接 ZIP。

注意：`office2_map_conference_table.py` 和 `office2_map_furniture.py` 的参照帧及人工复核组件和排除列表针对本次 office2 抽样（每 25 帧、阈值 0.35、YOLO11n-seg）。更换房间、采样或权重后需要重新审核关联关系与参照帧。此代码保留实际验证的处理逻辑，不能将固定参照帧直接用于新房间。

最终地图 `room_furniture_map.ply` 可用 CloudCompare 打开，`objects.json` 中记录物品名称、中心 XYZ、AABB 范围和来源帧。坐标为 Replica office2 世界坐标，单位米。包围盒描述已观测表面；转角沙发的 AABB 会覆盖内侧空区。静态实验尚未满足机器狗真实环境的安全避障验证。

仓库仅提交代码、配置和复现说明；原始机器狗数据、Replica 原始图像、运行产物、环境缓存和模型权重保留在本地。

## 5. 自己的 RGB-D 数据或其他室内场景

除固定的 office2 实验外，通用入口可以处理具有已标定、同步 RGB-D 图像和位姿的其他数据，不使用 office2 的固定参照帧。输入场景需要遵循 Replica 文件命名约定，并提供相机内参、深度原值比例及每帧 camera-to-world 位姿。可由 Go2W bag 转换工具准备初始目录，真实数据必须使用实际标定和尺度。

```bash
source .venv_yolo/bin/activate
python tools/run_rgbd_objects.py   --scene-dir /path/to/scene   --camera-config /path/to/camera.yaml   --mesh /path/to/room_mesh.ply   --stride 25   --coordinate-system "scene world"   --output pointcloud_results/custom_scene
```

`--mesh` 是可选的同一世界坐标系背景 PLY；未提供时仍会导出独立物品与包围盒。camera.yaml 参考 configs/office2_camera.yaml，其中 H、W、fx、fy、cx、cy、depth_scale 必须为当前数据实际值。

自动关联用 2.5 cm 采样、4.5 cm 近邻距离，要求同类观测至少两帧并按 2 cm 体素融合。对重复的同类局部组件，如果较小组件至少 90% 的点与较大组件距离在 5 cm 内，则合并其来源观测重新融合。输出 objects.json、objects.csv、独立 PLY、彩色房间地图及预览。未形成充分多帧证据的观测记录为 unresolved_groups，不应被当成自由空间。物品数量与类别仍是待复核的模型候选；遮挡、漏检及相邻家具误合并需要检查。
