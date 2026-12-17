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
| `configs/` | Replica 室内相机与 OVO 场景配置 |

上游 OVO 的代码、许可及论文来源见 [tberriel/OVO](https://github.com/tberriel/OVO)。本仓库通过子模块获取对应版本，不复制第三方权重。YOLO 权重与 Ultralytics 依赖按各自许可使用。

## 1. 克隆与环境

```bash
git clone --recurse-submodules https://github.com/longlong88ai/OVO-.git
cd OVO-
# 如果已普通克隆
git submodule update --init --recursive
```

本次实验环境为 Ubuntu、Python 3.11、PyTorch 2.5.1 / torchvision 0.20.1、RTX 4080 SUPER。先按本机的 NVIDIA 驱动选择 PyTorch CUDA wheel，示例使用 CUDA 12.1。OVO 与 YOLO 环境可隔离，避免影响原有环境。

```bash
python3.11 -m venv .venv_ovo
source .venv_ovo/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-ovo.txt
python -m pip install -e external/OVO/thirdParty/segment-anything-2 --no-build-isolation
python -m pip install -e external/OVO/thirdParty/perception_models --no-deps
python -c 'import torch; print(torch.cuda.is_available())'
```

安装 OVO 时如遇 SAM2 CUDA 扩展问题，以该子模块的安装文档为准。Gaussian-SLAM/ORB-SLAM 的额外依赖未在本次结果中使用。实验选用 OVO 的 vanilla 建图路径和 Replica 提供的相机位姿。

YOLO 独立环境示例：

```bash
python3.11 -m venv .venv_yolo
source .venv_yolo/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-office2.txt
mkdir -p models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt -o models/yolo11n-seg.pt
```

## 2. 数据与权重准备

- 将 Replica 数据集下载并解压至 `external/OVO/data/input/Datasets/Replica/`（包含 office2/results、office2/traj.txt、office2_mesh.ply 等）。Replica 获取和许可请参考 [OVO 数据说明](https://github.com/tberriel/OVO/tree/e0d16f7a459ea5451540c50ac264b00aca3aeb85/data/input)。
- 在 Replica 目录中将 `semantic_gt` 链接到 OVO 自带的 `../../replica_semantic_gt`（使用绝对路径或正确相对路径）。该标签仅用于官方评估。
- 将 SAM2.1 Hiera Large 权重放入 `external/OVO/data/input/sam_ckpts/sam2.1_hiera_large.pt`，将特征融合权重 `model.pt` 放入 `external/OVO/data/input/weights_predictor/base/`。后者的 hparams.yaml 由上游仓库提供。
- SigLIP-384 权重在首次运行时通过上游模型接口下载。对应权重位置与下载链接见上游数据说明。

期望目录结构：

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
  configs/
  tools/
  pointcloud_results/  # 本地生成，Git 忽略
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
