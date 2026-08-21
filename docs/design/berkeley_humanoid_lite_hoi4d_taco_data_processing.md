# Berkeley Humanoid Lite：HOI4D + TACO 数据下载与预处理方法

> 执行日期：2026-08-19
>
> 数据用途：非商业科研
>
> 数据根目录：`/data/kk/berkeley_ego_data`
>
> 对应设计：`docs/design/berkeley_humanoid_lite_hoi4d_taco_human_ego_design.md`

## 1. 本次实际完成范围

本次完成了 D0–D2 中当前官方入口允许完成的部分：

```text
官方许可与项目页
  → 官方 HTTP 归档/云盘文件清单
  → 大小和存储门禁
  → .part 可恢复下载
  → SHA256 与归档安全检查
  → 临时目录解压和逐成员验证
  → TACO 真实 schema 解析
  → canonical event
  → FixedHand Reach/Push 可行性过滤
  → 原子发布、确定性复跑和报告
```

实际结果是：TACO V1 的 2212 条第一视角可用序列全部完成预处理，但没有一条显式语义满足当前
FixedHand Reach/Push 门禁，因此 scenario catalog 为空。HOI4D action annotations、camera parameters 和 hand pose
的官方 OneDrive 入口在当前环境均返回 HTTP 403；同时公开 `release.txt` 只观察到 H1–H4，而设计要求恰好九位
参与者后才能冻结 7/1/1 split，因此 HOI4D 没有进入 canonical processing。

没有下载 RGB-D、allocentric video、marker-removed video、点云或 segmentation，没有运行 Isaac、RLInf、π0.5、
WBC、MuJoCo 或机器人硬件。

## 2. 目录和关键产物

```text
/data/kk/berkeley_ego_data/
├── raw/
│   ├── hoi4d/
│   │   ├── HOI4D-Instructions-main.tar.gz
│   │   ├── HOI4D_ActionSeg-main.tar.gz
│   │   └── instructions/
│   └── taco/
│       ├── TACO-Instructions-master.tar.gz
│       ├── Egocentric_Camera_Parameters.zip
│       ├── Hand_Poses.zip
│       ├── Object_Poses.zip
│       ├── Object_Models.zip
│       ├── instructions/
│       ├── egocentric_camera_parameters/
│       ├── hand_poses/
│       ├── object_poses/
│       └── object_models/
├── manifests/
│   ├── checksums/downloaded_sha256.txt
│   ├── licenses/
│   ├── sources/taco.json
│   ├── splits/hoi4d_split_registry_v1.json
│   └── download_inventory.json
├── derived/scenario_catalog/human_v1/
│   ├── canonical_events.jsonl
│   ├── rejected_events.jsonl
│   ├── scenario_catalog.jsonl
│   ├── ego4d_video_uids.txt
│   ├── egoexo_take_uids.txt
│   ├── taco_sequence_uids.txt
│   └── processing_report.json
└── reports/
    ├── download_report.json
    ├── source_schema_inventory.json
    ├── review_sample_v1.jsonl
    └── human_data_processing_report.md
```

数据目录当前占用约 42.90 GB，其中包含压缩包和经验证的解压内容。源码仓库没有存放数据集正文。

## 3. 许可与来源固定

使用的官方入口：

- HOI4D 项目页：<https://hoi4d.github.io/>
- HOI4D instructions：<https://github.com/leolyliu/HOI4D-Instructions>
- HOI4D ActionSeg：<https://github.com/hoi4d/HOI4D_ActionSeg>
- HOI4D 数据许可：CC BY-NC 4.0
- TACO 项目页：<https://taco2024.github.io/>
- TACO instructions：<https://github.com/leolyliu/TACO-Instructions>
- TACO 数据许可：CC BY 4.0

许可文本、项目页快照和对应 SHA256 已保存到 `manifests/licenses/`。GitHub 仓库内的软件许可证不能替代数据页面
声明的数据许可证。HOI4D 只能用于当前已确认的非商业科研；用途改变时必须停止使用相关数据及派生物并重新审查许可。

## 4. 下载流程

### 4.1 存储门禁

下载前读取远端 `Content-Length`。本次四个 TACO D1 文件合计约 15.71 GB，最大包为 Hand Poses
15,231,790,511 bytes，小于 20 GB pose/model 单包上限；开始时可用空间约 1.2 TB，满足至少保留 100 GB 且高于
声明下载量 1.5 倍的门禁。

实际声明大小：

| 文件 | bytes | 是否下载 |
|---|---:|---|
| Egocentric_Camera_Parameters.zip | 18,689,683 | 是 |
| Hand_Poses.zip | 15,231,790,511 | 是 |
| Object_Poses.zip | 34,340,303 | 是 |
| Object_Models.zip | 424,209,827 | 是 |
| RGB/depth/allocentric media | 未进入 D1 | 否 |

### 4.2 获取当前官方链接

Dropbox/OneDrive 的分享查询参数和短期重定向会变化，因此不写入 source record、日志或仓库。操作者从 TACO 官方
项目页的 Dataset V1 进入共享目录，分别复制 Camera Parameters、Hand Poses、Object Poses、Object Models 的当前
官方下载链接，仅在当前 shell 中设置：

```bash
export TACO_COMPONENT_URL='从官方 TACO V1 共享目录复制的当前组件下载链接'
```

不得把这个变量、cookie、`rlkey` 或重定向后的签名 URL 写入 manifest。持久清单只保留去除查询字符串的官方路径。

### 4.3 可恢复下载

每个组件采用同一流程；最终文件存在时先核对大小和 hash，不直接覆盖：

```bash
curl --fail --location \
  --retry 8 --retry-all-errors --retry-delay 3 \
  --continue-at - \
  --output /data/kk/berkeley_ego_data/raw/taco/Hand_Poses.zip.part \
  "${TACO_COMPONENT_URL}"

test "$(stat -c %s /data/kk/berkeley_ego_data/raw/taco/Hand_Poses.zip.part)" = 15231790511
mv /data/kk/berkeley_ego_data/raw/taco/Hand_Poses.zip.part \
  /data/kk/berkeley_ego_data/raw/taco/Hand_Poses.zip
```

Instructions 使用 HTTP 归档而不是 Git：

```bash
curl --fail --location --retry 3 \
  --output /data/kk/berkeley_ego_data/raw/taco/TACO-Instructions-master.tar.gz.part \
  https://github.com/leolyliu/TACO-Instructions/archive/refs/heads/master.tar.gz
```

本次没有执行任何 Git 命令。

### 4.4 校验和

四个核心包的 SHA256：

| 文件 | SHA256 |
|---|---|
| Egocentric_Camera_Parameters.zip | `6e03b9e54d2de0e04bb968a8ec49de65e6737b44bf9b86d6dd3f27a756c01245` |
| Hand_Poses.zip | `db649d185ae818e63e9f14577067c1318d0751d35b213de8a06688637a1ece51` |
| Object_Poses.zip | `39c0478395529b550fd218fdbcb9d0c866282c4dfc0d5bac1116461b85e91b64` |
| Object_Models.zip | `7b5209c7e856246cf20b379a599d756d18e8bbbbf7820bf9fe48a334f9a06cfe` |

完整清单位于 `/data/kk/berkeley_ego_data/manifests/checksums/downloaded_sha256.txt`。

## 5. 归档安全检查与解压

解压前使用 Python 标准库读取 central directory/member table，并拒绝：绝对路径、`..`、符号链接、规范化重名、
超出文件数或展开大小门限。核心逻辑如下：

```python
from pathlib import PurePosixPath

for info in archive.infolist():
    path = PurePosixPath(info.filename)
    mode = (info.external_attr >> 16) & 0o170000
    if path.is_absolute() or ".." in path.parts or mode == 0o120000:
        raise ValueError(info.filename)
```

安全检查结果：路径穿越 0、绝对路径 0、符号链接 0、规范化重名 0。Hand Poses 共 11,737 个成员，展开
25,701,586,224 bytes；首次解压只写临时目录，随后逐成员核对存在性和展开后字节数，11,737/11,737 全部匹配后才
原子改名为 `raw/taco/hand_poses`。

解压后计数：

| 内容 | 数量 |
|---|---:|
| left_hand.pkl | 2317 |
| right_hand.pkl | 2317 |
| 左右 hand shape pkl | 4634 |
| tool object pose | 2317 |
| target object pose | 2317 |
| egocentric extrinsic | 2317 |
| egocentric intrinsic | 2317 |
| object mesh | 206 |

下载的 pickle 没有被任意反序列化。当前语义处理只读取官方文本清单和 NPY header；手部 pickle 只由官方格式说明和
`pickletools` 静态检查确认存在 `hand_pose`、`hand_trans` 字段。几何 Reach 阶段在取得 MANO 模型许可并建立隔离的
安全处理环境前保持关闭。

## 6. TACO 真实 schema

官方清单实际格式：

```text
(action, tool, target) sequence_name
```

例如 `(stir, spoon, bowl) 20231105_019`。验证结果：

- overall 2317 条，行唯一；
- egocentric-available 2212 条，是 overall 的严格子集；
- 151 种 triplet；
- sequence name 在 V1 中全局唯一；
- split 文件以 `sequence_name,split` 表示，2317 条与 overall 一一匹配；
- split 只允许 `train/test_1/test_2/test_3/test_4`；
- tool/target pose 均为 `(frames, 4, 4)`，30 FPS，同一 sequence 帧数必须相同。

处理器只选择 2212 条第一视角可用记录。`source_uid` 为 `triplet/sequence_name`，`split_group` 保持同一 source UID，
`official_split` 单独保留。`event_id` 为 `taco:` 加 source UID 的 SHA256 前 16 位及 `:sequence`。时长由经过校验的
object-pose NPY shape 除以 30 得出，不加载数组正文。

## 7. 运行预处理

真实 source record：

```text
/data/kk/berkeley_ego_data/manifests/sources/taco.json
```

从仓库根目录执行的实际命令：

```bash
.venv/bin/python scripts/vla/build_scenario_catalog.py \
  --taco-root /data/kk/berkeley_ego_data/raw/taco \
  --source-record /data/kk/berkeley_ego_data/manifests/sources/taco.json \
  --mapping configs/vla/ego_semantic_mapping_v1.json \
  --output-dir /data/kk/berkeley_ego_data/derived/scenario_catalog/human_v1
```

处理器执行以下 fail-closed 检查：

1. overall、ego 和 split 行格式及唯一性；
2. ego 必须是 overall 的精确子集；
3. overall sequence 与 split membership 必须完全一致；
4. 每个 sequence 必须恰有一个 tool pose 和一个 target pose；
5. 两个 NPY header 的 shape 必须完全相同且为 `(frames, 4, 4)`；
6. source record、许可快照、mapping 和 output directory 必须有效；
7. 已存在的 output directory 一律拒绝覆盖；
8. 所有文件先在同级临时目录生成，成功后原子发布。

## 8. 输出与本次计数

| 指标 | 数量 |
|---|---:|
| canonical events | 2212 |
| accepted Reach/Push | 0 |
| rejected events | 2212 |
| requires_tool | 260 |
| unsupported_liquid | 157 |
| unknown_verb | 1795 |
| scenarios | 0 |

所有 TACO action 均不属于当前显式 Reach/Push 词表。不能把 `put in`、`hit`、`dust`、`stir` 等动作缩减或伪装成
Push；也不能仅凭 sequence 开始阶段自动生成 Reach。空的 `scenario_catalog.jsonl` 和
`taco_sequence_uids.txt` 是正确的严格过滤结果。

主要输出 hash：

- canonical events：`06a60da3139932679041ca3553dea2e429f31064db5d664b5049b9eced667f9c`
- rejected events：`cc8cf18a5584194a64f1c768e8d99f02331c62c51e3e69f0fc0bc44eff275123`
- scenario catalog：`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`

在独立 `/tmp` output 再运行一次，六个输出 SHA256 全部相同。

另按固定 salt `berkeley_taco_review_v1:` 对 `official_split × rejection_reason` 分层，每层最多选五条，生成 73 条
人工复核样本到 `reports/review_sample_v1.jsonl`。该文件 SHA256 为
`5fa845c4c37d15b15e579513c46bf1681273762bea66a033632bdb767bc9d23f`；全部记录明确标记
`review_status=pending`，因此没有宣称人工 precision 门禁已通过。

## 9. HOI4D 阻塞处理

HOI4D project、instructions、ActionSeg 和 CC BY-NC 4.0 已保存；Annotations、Camera Parameters、Hand Pose 三个
官方 OneDrive 入口经 HEAD 和普通 GET 均返回 HTTP 403。由于官方未发布可用于验证镜像的 content hash，本次没有
使用第三方镜像。

公开 `release.txt` 含 2971 条序列，但只有 H1–H4：H1=1021、H2=695、H3=531、H4=724。设计要求恰好九名
participant 才能基于固定 salt 生成 7/1/1 split，因此
`manifests/splits/hoi4d_split_registry_v1.json` 的状态为 `blocked`，三个 split 为空。没有基于四人子集擅自改变设计。

解除阻塞的恢复步骤：

1. 从可访问的官方 HOI4D annotations 入口取得数据；
2. 校验归档并确认真实 `action/color.json` shape；
3. 确认 release/annotation 中恰有九个 participant；
4. 再实现并测试 HOI4D adapter，冻结 7/1/1 registry；
5. 与 TACO 重新运行统一处理器和人工抽检。

## 10. 质量门禁和后续动作

已通过：下载大小、SHA256、归档安全、TACO membership、split 一致性、NPY shape、事件计数、原子发布、输出 hash
确定性和 29 项 focused tests。

未通过且不得绕过：

- HOI4D action annotation 可用性；
- HOI4D 九 participant split；
- MANO 模型许可与模型文件；
- geometry Reach 人工 precision ≥90%；
- accepted event 人工语义 precision；
- 非空 Reach/Push scenario catalog。

因此当前产物可用于审计 TACO 数据覆盖和拒收分布，但不可作为 π0.5/RLInf VLA 训练集。下一阶段应优先解除
HOI4D 下载阻塞；如果选择 TACO 几何 Reach 路线，则先由操作者合法取得 MANO 模型，再在不信任 pickle 的隔离流程
中产生 palm/object distance，并执行人工精度门禁。
