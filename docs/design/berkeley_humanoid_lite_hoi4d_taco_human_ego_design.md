# Berkeley Humanoid Lite：HOI4D + TACO 人类 Ego 数据替代设计

> 状态：设计已确认并执行到人类数据 D2；TACO 完成，HOI4D 因官方入口 403 和参与者门禁阻塞
>
> 日期：2026-08-17
>
> 适用范围：非商业科研
>
> 上位设计：`docs/design/berkeley_humanoid_lite_pi05_ego_vla_design.md`
>
> 数据操作文档：`docs/design/berkeley_humanoid_lite_hoi4d_taco_data_processing.md`
>
> 实施报告：`docs/design/berkeley_humanoid_lite_hoi4d_taco_processing_report.md`

## 1. 决策摘要

当前项目尚未取得 Ego4D/Ego-Exo4D 数据权限。Phase 1 不继续被该权限阻塞，正式采用路线 A：

- HOI4D 作为主要人类 Ego 语义数据源。
- TACO V1 作为对象几何、组合泛化和第一视角变化的补充数据源。
- Ego4D/Ego-Exo4D 保留为以后可选的数据源，不再是 Phase 1 的退出前提。
- 人类数据只提供任务语义、对象分布、场景先验和可选 pre-contact 几何，不提供 Berkeley Humanoid
  的 10D/13D 动作监督。
- 机器人动作仍由 Isaac 中的规则器、规划器、脚本专家或控制器生成。
- 第一阶段仍只编译 FixedHand Reach/Push；抓取、工具、双手协作、柔性体、液体和开合机构继续拒收。

该变更替换上位设计中“Ego4D/Ego-Exo4D 是首期必需公开人类数据”的选择，不改变 WBC、π0.5、RLInf、
Isaac 机器人 Ego 或部署架构。

## 2. 选择依据

### 2.1 HOI4D

HOI4D 官方资料给出的能力包括：

- 2.4M RGB-D 第一视角帧、4000 个序列、9 名参与者、800 个物体实例、16 个对象类别。
- 逐帧动作分割、3D 手部姿态、类别级物体位姿、CAD 模型、相机参数和场景数据。
- 动作标注包含事件、开始时间和结束时间，适合直接转换为 canonical event。
- 数据按 camera/human/category/instance/scene/layout/task 组织，可构造稳定 source UID 和 participant split。
- 数据许可为 CC BY-NC 4.0。

项目已确认仅用于非商业科研，因此 NonCommercial 条款在当前用途下可接受。若未来用途变化，HOI4D 派生数据、
模型和 artifact 必须停止进入商业流程，除非另行取得权利人的许可。

### 2.2 TACO

TACO V1 官方资料给出的能力包括：

- 2317 个双手操作序列和 151 种 action/tool/object 组合。
- 其中 2212 个序列具有完整第一视角模态。
- 第一视角 RGB-D、手部姿态、物体位姿、对象模型、相机参数和自动 2D segmentation。
- 官方 train/test split 覆盖同分布、几何、交互和组合泛化设置。
- 数据说明仓库标注为 CC BY 4.0。

TACO 的数据分布偏双手、抓取和工具操作，因此不作为首期唯一来源。首期只使用可表达为 Reach/Push 的刚体对象
和动作，其余样本保留稳定拒收原因，供未来能力扩展重新编译。

### 2.3 未选择的路线

| 路线 | 未采用原因 |
|---|---|
| 继续等待 Ego4D 权限 | 不确定等待时间会阻塞 Phase 1；已有替代数据满足当前任务发现需要 |
| 仅 HOI4D | 对象、语言和组合变化不足，缺少 TACO 的组合泛化桶 |
| 仅 TACO | 大量数据超出 FixedHand Reach/Push 能力，有效样本率和动作时间边界较弱 |
| 下载两套完整 RGB-D | 没有必要，增加数百 GB 存储、隐私和处理成本 |

## 3. 系统边界

```text
HOI4D annotations / selected RGB-D ─┐
                                    ├─ source-specific parser
TACO lists / triplets / poses ──────┘
                    ↓
          Canonical Event Schema
                    ↓
       Existing Feasibility Filter
                    ↓
        Reach/Push Scenario Catalog
                    ↓
         Isaac Scene Compilation
                    ↓
       Robot Expert 10D Actions
                    ↓
          LeRobot → RLInf π0.5
```

### 3.1 本阶段负责

- 获取并校验 HOI4D/TACO metadata、annotations、索引和必要 pose 数据。
- 将真实数据 schema 转换为现有 canonical event。
- 生成拒收记录、Reach/Push scenario catalog、source UID 清单和可复现报告。
- 完成 source/task/split 分层人工抽检。

### 3.2 本阶段不负责

- 不下载无筛选的全量 RGB-D、多机位、点云或 segmentation mask。
- 不把人体手部姿态、物体位姿、RGB、depth 或 MANO 参数变成 Berkeley Humanoid action。
- 不编译 Isaac 场景，不采集机器人 LeRobot 数据，不启动 RLInf/π0.5 训练。
- 不运行 WBC、MuJoCo、真实机器人、CAN、IMU、电机或遥操作命令。
- 不实现抓取、工具、双手、液体、柔性体和关节物体的新机器人能力。

## 4. 目录与数据生命周期

数据不放入源码仓库，使用独立数据根目录：

```text
/data/kk/berkeley_ego_data/
├── raw/
│   ├── hoi4d/
│   └── taco/
├── manifests/
│   ├── licenses/
│   ├── sources/
│   ├── checksums/
│   └── splits/
├── derived/
│   ├── canonical_events/
│   └── scenario_catalog/
├── media/
│   └── selected/
└── reports/
```

生命周期：

```text
license snapshot
  → remote inventory
  → metadata/annotation download
  → archive validation
  → immutable raw extraction
  → source vocabulary inventory
  → canonical processing
  → human review
  → accepted UID list
  → optional selected media/pose download
```

`raw/` 只追加、不原地修改；派生输出使用版本目录，不覆盖已有结果。删除原始数据时仍保留 source record、许可快照、
校验和、删除时间和受影响的 artifact 列表。

## 5. 下载策略

### 5.1 阶段 D0：许可与远端清单

下载前必须完成：

1. 保存 HOI4D CC BY-NC 4.0 和 TACO CC BY 4.0 的本地快照。
2. 保存官方项目页、官方 instruction repository、下载 URL 和访问时间。
3. 枚举远端文件名、声明大小和可用的校验和。
4. 检查本地剩余空间；至少保留待下载声明大小的 1.5 倍和 100 GB 安全余量两者中的较大值。
5. 为每个文件预先确定最终路径和 `.part` 临时路径。

代码仓库的 MIT 等软件许可证不能替代数据页面声明的数据许可证。

### 5.2 阶段 D1：metadata/annotation first

HOI4D 首批只获取：

- official definitions 和 task definitions；
- release index；
- action annotations；
- camera parameters；
- 能够独立下载时的 hand pose/object pose 索引或 annotation。

TACO 首批只获取：

- `v1_overall_data_sequences.txt`；
- `v1_egocentric_data_available_sequences.txt`；
- `v1_overall_data_train_test_split.txt`；
- triplet/sequence 目录索引；
- 能够独立下载时的 object poses、object models、hand poses 和 egocentric camera parameters。

完整 pose/model 归档只有在可独立下载且声明大小不超过 20 GB 时进入 D1；否则 D1 只取索引、schema 和官方样例，
完整内容推迟到 accepted UID 产生后的 D3。

首批不获取 HOI4D 全量 RGB/depth、3D scene、2D/3D segmentation，也不获取 TACO allocentric、
marker-removed、全量第一视角 RGB/depth。

### 5.3 阶段 D2：语义处理与白名单

处理 D1 内容并输出：

- `canonical_events.jsonl`；
- `rejected_events.jsonl`；
- `scenario_catalog.jsonl`；
- `hoi4d_sequence_uids.txt`；
- `taco_sequence_uids.txt`；
- `processing_report.json`；
- 人工抽检表。

只有 D2 质量门禁通过后，才能进入 D3。

### 5.4 阶段 D3：选择性媒体

- 优先只下载 accepted source UID 对应的第一视角 RGB。
- pre-contact Reach 需要几何验证时，再获取对应 hand pose、object pose、object mesh 和 depth。
- 不下载音频，不提取人脸、声音或其他生物特征。
- 单批媒体声明大小硬上限为 200 GB。
- 如果官方 OneDrive/Dropbox 只提供不可拆分的大归档，先读取归档声明大小；超过 200 GB 时停止，不能为了
  “选择性下载”自动取回整个归档。需要全量归档时必须另行获得用户明确批准。

官方链接优先。只有官方链接不可用，且第三方镜像能够核对相同文件清单、许可证和内容校验和时，才允许使用镜像。

### 5.5 下载实现原则

- 优先使用平台原生或已安装的可恢复下载能力，不先写自定义 downloader。
- 不使用 Git 命令或 `git clone`；官方 instruction 内容通过发布归档或明确的 raw/download URL 获取。
- 下载使用 `.part`；长度与 hash 通过后原子改名。
- HTTP 重定向后的最终 URL、ETag、Last-Modified 和 Content-Length 写入 source report，但不把临时签名参数写入仓库。
- 已完成且 hash 一致的文件跳过；同名但 hash 不同的文件立即失败。
- 失败重试保持同一个 `.part`，不能产生多个不明副本。

## 6. Source Record

每个数据源建立独立记录。HOI4D 示例：

```json
{
  "source": "hoi4d",
  "dataset_version": "official_release_observed_2026-08-17",
  "license_snapshot": "../licenses/hoi4d-cc-by-nc-4.0-2026-08-17.html",
  "downloaded_at_utc": "2026-08-17T00:00:00Z",
  "benchmarks": ["action_segmentation", "object_pose", "hand_pose"],
  "splits": ["train", "validation", "acceptance"],
  "cli_version": "direct-official-download",
  "usage_scope": "noncommercial_research"
}
```

TACO 示例：

```json
{
  "source": "taco",
  "dataset_version": "v1",
  "license_snapshot": "../licenses/taco-cc-by-4.0-2026-08-17.html",
  "downloaded_at_utc": "2026-08-17T00:00:00Z",
  "benchmarks": ["triplet", "object_pose", "hand_pose"],
  "splits": ["train", "test_1", "test_2", "test_3", "test_4"],
  "cli_version": "direct-official-download",
  "usage_scope": "noncommercial_research"
}
```

实际运行时必须用真实观察到的 release/version 和下载时间替换示例值。source record 不包含 cookie、访问 token、
临时签名 URL、密码或云盘凭据。

## 7. Source Adapter 合同

保持 `scripts/vla/build_scenario_catalog.py` 现有 canonical event 和输出合同，只增加两个输入适配器。首期不引入
parser 注册表、插件系统或抽象基类。

CLI 增加两个可选输入：

```text
--hoi4d-root PATH
--taco-root PATH
```

规则：

- 至少提供一个受支持的人类 annotation 输入；现有 Ego4D/Ego-Exo4D 参数继续兼容。
- 每个实际输入 source 必须恰好匹配一个重复提供的 `--source-record`，多余和缺失都失败。
- `--mapping`、`--output-dir`、原子发布和 processing report 语义保持不变。
- root walker 只读取设计中列出的文件类型和相对路径，未知文件不被自动解释成 annotation。

### 7.1 HOI4D adapter

输入：

- release index；
- `definitions/task/task_definitions.csv`；
- 每个 sequence 的 `action/color.json`；
- 可选 hand/object pose 和 calibration。

标识规则：

- `source = "hoi4d"`；
- `source_uid = 完整相对 sequence path`；
- `split_group = participant ID（H*）`；
- `event_id = "hoi4d:" + sha256(source_uid)[:16] + ":" + event_index`。

parser 必须验证：

- sequence path 能无歧义解析 camera/human/category/instance/scene/layout/task；
- duration、event、startTime、endTime 字段结构与真实下载 schema 一致；
- 时间有限、`0 <= start < end <= duration`；
- category ID 能映射到官方对象定义；
- 同一个 sequence 内 event index 和时间片段不重复。

### 7.2 TACO adapter

输入：

- official sequence list；
- egocentric availability list；
- official train/test split；
- triplet/sequence 目录索引；
- 可选 hand/object pose 和 camera parameters。

标识规则：

- `source = "taco"`；
- `source_uid = triplet/sequence`；
- `split_group = source_uid`；
- `event_id = "taco:" + sha256(source_uid)[:16] + ":sequence"`。

TACO 标题使用 tool-action-object 术语，而官方目录示例形如 `(stir, spoon, bowl)`。实现必须从真实目录和官方
data list 验证实际字段顺序，不能依据论文标题猜测。无法无歧义解析的 triplet 以 `source_invalid` 拒收。

parser 还必须验证：

- source UID 同时出现在 overall list、egocentric-available list 和恰好一个 split；
- sequence 名称在 triplet 内唯一；
- pose/calibration 如存在，其帧数和时间基准一致；
- tool 与 target object 角色不混淆。

## 8. Canonical Event 与语义映射

现有字段保持不变：

```text
event_id, source, source_uid, split_group,
start_s, end_s,
verb_raw, verb_canonical,
object_raw, object_canonical,
goal_text, preconditions, postconditions,
hand_object_contact, confidence,
license_ref, source_valid
```

规则：

1. 官方结构化标签优先。
2. 确定性词表和几何规则其次。
3. 本阶段不运行 VLM 自动标注。
4. 没有经过校准的置信度时保持 `null`。
5. mapping V1 文件不可原地修改。只有真实词表表明现有 aliases 不足时才建立 V2，并完整重跑受影响 split。

对象首期只接受能用现有 cylinder/cube 等简单刚体近似的便携对象。tool 角色、关节对象、刀剪、家具、柔性体、
液体和需要精细抓取的对象不进入 scenario catalog。

## 9. Reach 与 Push 生成规则

### 9.1 Push

Push 只来自：

- 官方动作标签明确表达 push/slide/move-object；或
- 版本化词表能够无歧义映射到 push。

如果原任务还要求抓取、使用工具、开合机构或双手协作，即使包含物体位移也必须拒收，不能截掉关键语义伪装成
Push。

### 9.2 Reach

Reach 可以来自显式 reach/touch/approach 标签，也可以来自满足全部条件的确定性 pre-contact 片段：

- hand pose、object pose、object mesh 和时间同步信息齐全；
- 目标是被支持的刚体对象；
- 计算 palm center 到变换后 object mesh surface 的距离；
- 片段时长为 0.25–2.0 秒且至少 8 个有效样本；
- 至少 75% 的相邻距离变化为下降；
- 净距离下降至少 0.10 米；
- 终点表面距离不大于 0.08 米，片段在首次接触之前结束；
- 任一 hand/object position 单帧跳变不超过 0.10 米；
- 所有单位已由 calibration 验证为米。

阈值写入 mapping/config 版本和 processing report。任何条件不满足时，以
`invalid_precontact_geometry` 拒收。人工抽检精度低于 90% 时关闭整个几何派生路径，只保留显式 Reach。

几何片段仍只表示“人手接近某类对象”的任务语义，不能作为 Berkeley Humanoid 轨迹或动作标签。

## 10. Feasibility Filter

沿用现有稳定原因，并增加几何专用原因：

```text
source_invalid
requires_grasp
requires_tool
unsupported_liquid
unsupported_articulation
unsupported_deformable
unknown_verb
unknown_object
invalid_precontact_geometry
```

当多个原因同时匹配时，优先级为：

```text
source_invalid
→ invalid_precontact_geometry
→ requires_tool / requires_grasp
→ unsupported_liquid / articulation / deformable
→ unknown_verb / unknown_object
```

rejects 必须保留原始 source UID、raw label 和 reason code，以便未来能力扩展时重编译。

## 11. Split 设计

### 11.1 HOI4D

HOI4D 按 participant 隔离。下载 release index 后，在读取动作词表和 accepted 统计之前执行：

1. 收集 release 中全部 participant ID。
2. 计算 `sha256("berkeley_hoi4d_split_v1:" + participant_id)`。
3. 按 hash 升序排列。
4. 前 7 名为 train，第 8 名为 validation，第 9 名为 acceptance。
5. 把实际 ID 和输入 release SHA256 固化到 `manifests/splits/hoi4d_split_registry_v1.json`。

如果 release 中参与者不是恰好 9 名，流程失败并要求重新审查 split 设计，不能自动改变比例。

### 11.2 TACO

保留官方泛化 split：

| 官方 split | 项目角色 |
|---|---|
| train | train |
| test_1 | validation / 同分布 |
| test_2 | acceptance / geometry OOD |
| test_3 | acceptance / interaction OOD |
| test_4 | acceptance / compound OOD |

一个 source UID 必须只属于一个官方 split。同一 source event 的所有语言、颜色、纹理、质量或物理参数变体必须
继承原 split_group；validation/acceptance 数据不得用于扩展 mapping aliases、计算归一化统计或选择阈值。

## 12. 原子性、安全与错误处理

### 12.1 下载

- 使用 `.part` 临时文件；hash 和大小验证完成后原子重命名。
- 同名最终文件存在且 hash 匹配时跳过；不匹配时失败，不覆盖。
- 远端无 Content-Length 时，先做小文件测试；媒体仍受 200 GB 单批上限约束。
- 下载工具不得在日志打印 cookie、token、签名 URL 查询参数或云盘凭据。

### 12.2 归档

解压前扫描全部成员并拒绝：

- 绝对路径；
- 路径中的 `..`；
- 逃逸目标目录的 symlink/hardlink；
- 规范化后重复的目标路径；
- 声明解压大小超过磁盘预算；
- 文件数量或压缩比超过安全阈值。

先解压到同级临时目录，验证文件清单后再原子发布。原始归档在完成 SHA256 记录前不能删除。

### 12.3 处理

- 未知 schema、非法时间、非有限 pose、重复 event ID、缺失 source record 或许可快照时整体失败。
- `accepted + rejected` 必须等于 parsed 数量。
- 输出目录已存在时拒绝运行。
- 任一失败都不能留下看似完整的正式输出目录。

## 13. 质量门禁

自动门禁：

| 指标 | 要求 |
|---|---:|
| parsed 记账 | accepted + rejected = parsed |
| duplicate event ID | 0 |
| split leakage | 0 |
| non-finite time/pose | 0 |
| source → event → scenario 可追溯 | 100% |
| 输出 hash 确定性 | 同输入连续两次完全一致 |
| 未声明 credential 字段 | 0 |

人工抽检：

- 每个 source × task 至少 20 条 accepted；不足 20 时全检。
- 每个 rejection reason 至少 10 条；不足 10 时全检。
- accepted precision 必须达到 95%。
- 几何派生 Reach precision 必须达到 90%，否则关闭几何派生。
- 审核修改只能形成 mapping/config 变更并重跑，不能直接编辑生成 JSONL。

## 14. 测试设计

### 14.1 单元与契约测试

- HOI4D 官方结构形状：目录解析、action interval、participant split、对象定义。
- TACO 官方结构形状：triplet 顺序、egocentric availability、official split、角色解析。
- malformed schema、反向/非有限时间、缺失 UID、重复 split、pose 不同步和单位未知。
- Reach 几何规则的阈值边界和失败原因。
- 现有 Reach/Push mapping、scenario、provenance 和 atomic output 回归。

### 14.2 集成测试

- 下载后以少量真实 annotation 运行 real-data smoke。
- 对同一输入运行两次，比较所有输出 SHA256。
- 抽取真实 accepted/rejected 样本生成审核表。
- 验证 source record、license snapshot、下载 manifest 与 processing report 的 hash 链。

### 14.3 本阶段不运行的验证

- Isaac scene/runtime；
- 机器人专家采集；
- RLInf/π0.5 训练；
- MuJoCo；
- 真实硬件。

这些验证在 scenario catalog 和人工审核通过后的下一阶段执行。

## 15. 最小实现范围

预计只修改或创建：

```text
scripts/vla/build_scenario_catalog.py
tests/vla/test_build_scenario_catalog.py
configs/vla/ego_semantic_mapping_v2.json       # 仅真实词表需要时
docs/design/berkeley_humanoid_lite_human_ego_data_processing.md
docs/design/berkeley_humanoid_lite_hoi4d_taco_human_ego_design.md
```

不先创建 parser framework、自定义下载服务、数据库或数据编排平台。若现有单文件 parser 在实现后难以维护，再按真实
复杂度拆分 source-specific module，不提前抽象。

## 16. 实施顺序与退出条件

### Phase A：许可与远端清单

- 保存许可快照和官方 URL。
- 获取远端文件清单、大小和可用 hash。
- 退出：许可、空间预算和下载范围可审计。

### Phase B：annotation download

- 下载 metadata、annotations、lists 和必要的小型 pose/index 文件。
- 完成 archive 安全检查和 SHA256。
- 退出：真实 schema 可读取，原始内容完整且不在源码仓库。

### Phase C：parser 与 mapping

- 用真实 schema 驱动测试实现两个 adapter。
- 先输出动作/对象词表，再决定是否建立 mapping V2。
- 退出：全部 annotation 能被 accepted/rejected 完整记账。

### Phase D：scenario 与人工抽检

- 编译 Reach/Push catalog。
- 完成 source/task/split 分层审核和确定性验证。
- 退出：accepted precision、Reach precision、traceability、split 和 hash 门禁全部通过。

### Phase E：选择性媒体

- 根据 accepted UID 获取允许范围内的第一视角 RGB/必要 pose/depth。
- 退出：媒体 hash、UID、许可和 source event 一一对应；总量不超过获批预算。

达到 Phase D 即完成“人类数据处理”。Phase E 只在人工视觉复核或 pre-contact 几何确有需要时执行，不是启动
Isaac 机器人 Ego 生成的强制前提。

## 17. 风险与停止条件

| 风险 | 门禁/停止条件 |
|---|---|
| HOI4D 非商业限制 | 用途变为商业时立即停止使用并隔离相关 artifact |
| 官方云盘只能全量归档 | 归档超过 200 GB 时停止，另行审批 |
| TACO 有效 Reach/Push 太少 | 保留 rejects；TACO 不阻塞 HOI4D 主线 |
| 动作/对象词表与预期不同 | 不猜字段；真实 inventory 后版本化 mapping |
| pre-contact 几何误判 | precision <90% 时关闭该路径 |
| participant split 不能形成 7/1/1 | 停止并重新审查，不自动放宽隔离 |
| 人类 Ego 对 acceptance 无提升 | 停止扩充人类媒体，保留机器人 Ego 主线 |

## 18. 外部依据

- HOI4D 项目页：https://hoi4d.github.io/
- HOI4D 官方数据说明：https://github.com/leolyliu/HOI4D-Instructions
- HOI4D CC BY-NC 4.0：https://creativecommons.org/licenses/by-nc/4.0/
- TACO 项目页：https://taco2024.github.io/
- TACO 官方数据说明：https://github.com/leolyliu/TACO-Instructions
- TACO CC BY 4.0：https://creativecommons.org/licenses/by/4.0/

## 19. 最终决定

Phase 1 以 HOI4D 为主要人类 Ego 数据源，以 TACO V1 为补充。先完成许可快照、annotation-first 下载、真实 schema
inventory、canonical event 和 Reach/Push scenario catalog；媒体严格按 accepted UID 和 200 GB 单批预算取用。
Ego4D 权限不再阻塞当前阶段，但以后取得权限时可通过现有 adapter 边界作为第三个来源加入。
