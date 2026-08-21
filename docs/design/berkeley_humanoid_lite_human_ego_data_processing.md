# Berkeley Humanoid Lite 人类 Ego 数据处理操作手册

> 2026-08-19 更新：Ego4D 权限已经取得，v2.1 的 FHO/GoalStep annotation-first 下载和预处理已经完成。
> 实际 Ego4D 命令与处理逻辑见
> `docs/design/berkeley_humanoid_lite_ego4d_data_processing.md`，结果见
> `docs/design/berkeley_humanoid_lite_ego4d_processing_report.md`。HOI4D + TACO 路线仍保留为补充数据源。

> 日期：2026-08-16
>
> 对应设计：`docs/design/berkeley_humanoid_lite_pi05_ego_vla_design.md`
>
> 实施范围：Phase 0–1，截止到 human Ego annotation → canonical events → feasibility filtering → scenario catalog

## 1. 历史兼容路线与边界

本阶段已经提供可执行的人类 Ego 语义处理链：

```text
Ego4D FHO / GoalStep + Ego-Exo4D keystep
  → 官方 schema 校验
  → 确定性语义映射
  → canonical_events.jsonl
  → Reach/Push 可实现性过滤
  ├─ rejected_events.jsonl
  └─ scenario_catalog.jsonl
       + UID 白名单
       + processing_report.json / SHA256
```

实现文件：

| 文件 | 作用 |
|---|---|
| `scripts/vla/build_scenario_catalog.py` | 官方 annotation 解析、过滤、场景编译和原子发布 CLI |
| `configs/vla/ego_semantic_mapping_v1.json` | 版本化 verb/object/拒收规则与仿真资产参数 |
| `tests/vla/test_build_scenario_catalog.py` | 官方结构夹具、错误输入、血缘、原子写入和 CLI 测试 |

当前处理器支持：

- Ego4D `fho_main.json`。
- Ego4D GoalStep train/validation JSON；只选择层级树的叶子 step/substep，避免父子步骤重复。
- Ego-Exo4D keystep JSON；保留 `take_uid` 作为 split group。
- taskgraph 所需的 keystep taxonomy/vocabulary 会随官方 annotation 保留，但不被伪造成逐步机器人动作。
- relations annotation 用于后续人工对象核验，不读取 segmentation mask，也不进入 π0.5 动作监督。

当前真实实施没有使用 Ego4D/Ego-Exo4D 输入。Ego4D 权限曾验证失败，现阶段由 HOI4D + TACO 路线替代；
本节只说明处理器仍保留的兼容接口，不能视为本次已下载或已处理 Ego4D 数据的证据。

本阶段不生成任何 Berkeley Humanoid 关节 action，不运行 Isaac、不生成 LeRobot 数据、不启动 RLInf 训练，也不执行硬件命令。

## 2. 数据与许可门禁

开始下载前必须同时满足：

1. 已接受 Ego4D/Ego-Exo4D 对应许可。
2. 已获得仍有效的 AWS 凭据并配置独立 profile；官方 FAQ 提示 Ego4D 凭据可能需要定期重新激活。
3. 已确定内部数据负责人、原始媒体访问范围和删除策略。
4. 已保存许可页面或协议的本地快照。
5. 数据盘有足够容量；禁止把完整原始视频写入源码仓库。

官方依据：

- [Ego4D Start Here](https://ego4d-data.org/docs/start-here/)
- [Ego4D CLI](https://ego4d-data.org/docs/CLI/)
- [Ego4D annotation schemas](https://ego4d-data.org/docs/data/annotations-schemas/)
- [Ego4D GoalStep format](https://github.com/facebookresearch/ego4d-goalstep)
- [Ego-Exo4D downloader](https://docs.ego-exo4d-data.org/download/)
- [Ego-Exo4D keystep](https://docs.ego-exo4d-data.org/annotations/keystep/)
- [Ego-Exo4D relations](https://docs.ego-exo4d-data.org/annotations/relations/)

数据最小化规则：

- 不提取人脸、声音或其他生物识别特征。
- 不把原始人类视频复制进机器人 LeRobot 数据集。
- 不在 source record、日志、处理报告或仓库中写 AWS access key、secret、token 或密码。
- 处理器会拒绝 source record 中名称含 `access_key`、`credential`、`password`、`secret`、`token` 的字段。
- 是否允许发布派生 JSONL 取决于对应数据许可；公开可下载不等于允许再分发。

## 3. 数据目录

在独立数据盘选择根目录。不要使用 `$HOME` 作为数据根变量：

```bash
export BERKELEY_EGO_DATA_ROOT=/data/berkeley_ego

mkdir -p "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/manifests/licenses"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/derived/canonical_events"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/derived/clip_cache"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/robot/lerobot_v3"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/robot/rejects"
mkdir -p "${BERKELEY_EGO_DATA_ROOT}/robot/reports"
```

最终目录：

```text
${BERKELEY_EGO_DATA_ROOT}/
├── raw/
│   ├── ego4d/
│   └── egoexo4d/
├── manifests/
│   ├── licenses/
│   └── source_snapshots/
├── derived/
│   ├── canonical_events/
│   ├── scenario_catalog/
│   └── clip_cache/
└── robot/
    ├── lerobot_v3/
    ├── rejects/
    └── reports/
```

原始媒体目录应使用最小文件权限。源码仓库只保存处理器、配置、测试和文档。

## 4. 安装官方下载工具

建议使用独立 Python 3.11 环境，避免修改 Berkeley Humanoid Lite 的 Isaac/RLInf 锁定环境：

```bash
python3.11 -m venv /data/venvs/berkeley-ego-download
source /data/venvs/berkeley-ego-download/bin/activate
python -m pip install --upgrade pip
python -m pip install "ego4d>=1.7.1" awscli
ego4d --help
egoexo --help
aws --version
```

配置 profile 时由操作者在交互终端输入凭据：

```bash
aws configure --profile ego4d
```

不得把交互输入转成脚本、环境示例或文档内容。检查 profile 时不要打印 secret。

## 5. Annotation-first 下载

### 5.1 Ego4D FHO 与 GoalStep

先取 metadata 和 annotations，不取视频：

```bash
ego4d \
  --output_directory "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d" \
  --datasets annotations \
  --metadata \
  --benchmarks FHO goalstep \
  --aws_profile_name ego4d
```

不同 CLI 版本可能同时接受 `--dataset`/`--datasets` 和 `--benchmark`/`--benchmarks` 的不同形式。以当前安装版本的 `ego4d --help` 为准，并把实际命令和版本记录在 source record。不要为了匹配本文而降级已工作的官方 CLI。

处理器需要定位：

```text
fho_main.json
goalstep_train.json
goalstep_valid.json
```

可用以下只读命令定位：

```bash
find "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d" -type f \
  \( -name 'fho_main.json' -o -name 'goalstep_train.json' -o -name 'goalstep_valid.json' \) \
  -print
```

GoalStep train 和 validation 必须分开处理或在下游保留原 split；不要先合并再随机切分。

### 5.2 Ego-Exo4D keystep、taskgraph 与 relations

官方 annotations 约为 10GB，而完整 takes 可超过 10TB；先只取 metadata/annotations：

```bash
egoexo \
  -o "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d" \
  --parts metadata annotations \
  --benchmarks keystep relations taskgraph \
  --views ego \
  --splits train val \
  --s3_profile ego4d
```

处理器消费 keystep JSON。keystep 中的 taxonomy/vocabulary 提供 taskgraph 的层级语义；relations 的 `object_names` 和 ego mask 可用于人工确认对象，但 V1 不解码 mask，也不把 bbox/mask 转换为机器人动作。

定位文件：

```bash
find "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d" -type f \
  \( -iname '*keystep*.json' -o -iname '*relation*.json' \) \
  -print
```

如果 train/val keystep 分文件，分别运行处理器并使用各自 source record；不要合并后随机切分。

## 6. Source Record

每个数据源建立一个 JSON source record。它不包含凭据，只包含可审计信息。

Ego4D 示例：

```json
{
  "source": "ego4d",
  "dataset_version": "v2.1",
  "license_snapshot": "../licenses/ego4d-2026-08-16.html",
  "downloaded_at_utc": "2026-08-16T00:00:00Z",
  "benchmarks": ["FHO", "goalstep"],
  "splits": ["train"],
  "cli_version": "ego4d 1.7.1"
}
```

Ego-Exo4D 示例：

```json
{
  "source": "egoexo4d",
  "dataset_version": "v2",
  "license_snapshot": "../licenses/egoexo4d-2026-08-16.html",
  "downloaded_at_utc": "2026-08-16T00:00:00Z",
  "benchmarks": ["keystep", "relations", "taskgraph"],
  "splits": ["train"],
  "cli_version": "ego4d 1.7.1"
}
```

推荐位置：

```text
${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/ego4d_train.json
${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/egoexo4d_train.json
```

字段门禁：

| 字段 | 要求 |
|---|---|
| `source` | 只能是 `ego4d` 或 `egoexo4d` |
| `dataset_version` | 非空，记录总体 release；组件自己的 annotation version 单独进入处理报告 |
| `license_snapshot` | 相对 source record 文件或绝对路径，文件必须存在 |
| `downloaded_at_utc` | 带时区的 ISO-8601 |
| `benchmarks` | 非空字符串数组 |
| `splits` | 非空字符串数组 |
| `cli_version` | 实际使用版本，不写预计版本 |

处理报告会记录 source record SHA256 与 license snapshot SHA256。

一个合法组合可能是总体 Ego4D release 为 v2.1，而 `fho_main.json` 组件仍标记 v2.0。处理器不会把两者错误地视为同一版本字段；但 source record 的 `benchmarks` 必须覆盖本次实际输入的 `FHO`、`goalstep` 或 `keystep`。

## 7. 版本化语义映射

默认映射：

```text
configs/vla/ego_semantic_mapping_v1.json
```

V1 支持：

| 类别 | 内容 |
|---|---|
| task | `reach`、`push` |
| object | `cylindrical_container`、`rigid_block` |
| asset | cylinder、cube |
| 拒收 | grasp、tool、liquid、articulation、deformable、unknown verb/object |

匹配规则：

1. FHO `structured_verb` 优先。
2. 然后使用 narration/step 文本做最长 alias、单词边界匹配。
3. GoalStep 只取叶子节点，父 step 不重复生成事件。
4. 不运行 VLM 自动标注；`confidence` 固定为 `null`。
5. 未知语义进入 rejects，不能为了提高接受率自动归为 Reach/Push。

修改映射时必须改版本，并重新处理全部受影响的 source split。禁止在保持 `berkeley_ego_semantics_v1` 名称不变时改变语义。

## 8. 运行处理器

从仓库根目录执行。下例按 train split：

```bash
python scripts/vla/build_scenario_catalog.py \
  --ego4d-fho "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d/<resolved-path>/fho_main.json" \
  --ego4d-goalstep "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d/<resolved-path>/goalstep_train.json" \
  --egoexo-keystep "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d/<resolved-path>/keystep_train.json" \
  --source-record "${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/ego4d_train.json" \
  --source-record "${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/egoexo4d_train.json" \
  --mapping configs/vla/ego_semantic_mapping_v1.json \
  --output-dir "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1"
```

`<resolved-path>` 是路径占位标记，必须替换为上一节 `find` 得到的真实路径，不能原样执行。

只处理 Ego4D：

```bash
python scripts/vla/build_scenario_catalog.py \
  --ego4d-fho "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d/<resolved-path>/fho_main.json" \
  --ego4d-goalstep "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d/<resolved-path>/goalstep_train.json" \
  --source-record "${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/ego4d_train.json" \
  --output-dir "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/ego4d_train_v1"
```

只处理 Ego-Exo4D：

```bash
python scripts/vla/build_scenario_catalog.py \
  --egoexo-keystep "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d/<resolved-path>/keystep_train.json" \
  --source-record "${BERKELEY_EGO_DATA_ROOT}/manifests/source_snapshots/egoexo4d_train.json" \
  --output-dir "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/egoexo_train_v1"
```

处理器拒绝覆盖任何已有 `--output-dir`。新结果先写入同级临时目录，所有 JSONL、UID 和 hash 完成后才原子重命名为正式目录；异常时只删除本次临时目录，不碰已有数据。

## 9. 输出文件

每次成功运行输出：

```text
<output-dir>/
├── canonical_events.jsonl
├── rejected_events.jsonl
├── scenario_catalog.jsonl
├── ego4d_video_uids.txt
├── egoexo_take_uids.txt
└── processing_report.json
```

### 9.1 canonical_events.jsonl

包含接受与拒收前的全部标准事件：

```json
{
  "event_id": "ego4d:video_uid:annotation_uid",
  "source": "ego4d",
  "source_uid": "video_uid",
  "split_group": "video_uid",
  "start_s": 12.4,
  "end_s": 14.85,
  "verb_raw": "push",
  "verb_canonical": "push",
  "object_raw": "cup",
  "object_canonical": "cylindrical_container",
  "goal_text": "push the cup to the target region",
  "preconditions": ["object_on_table", "target_visible"],
  "postconditions": ["object_in_target_region"],
  "hand_object_contact": true,
  "confidence": null,
  "license_ref": "../licenses/ego4d-2026-08-16.html",
  "source_valid": true
}
```

Ego4D 以 `video_uid` 分组，Ego-Exo4D 以 `take_uid` 分组。同一 source group 后续不得跨 train/validation/acceptance。

### 9.2 rejected_events.jsonl

在 canonical event 上增加 `rejection_reason`：

```text
source_invalid
requires_grasp
requires_tool
unsupported_liquid
unsupported_articulation
unsupported_deformable
unknown_verb
unknown_object
```

rejects 必须保留，不能静默丢弃。扩展机器人能力时可用稳定 reason code 重编译，而无需重新解析原 annotation。

### 9.3 scenario_catalog.jsonl

只包含固定基座 Reach/Push：

```json
{
  "scenario_id": "push_cylinder_<12-char-sha256-prefix>",
  "task_family": "push",
  "instruction_templates": [
    "push the cup to the target region",
    "move the red cylinder into the target region"
  ],
  "objects": [
    {
      "role": "target_object",
      "asset_family": "cylinder",
      "color": "red",
      "scale_range": [0.9, 1.1],
      "mass_range_kg": [0.1, 0.35],
      "friction_range": [0.4, 1.0]
    }
  ],
  "initialization": {
    "object_xy_region": [[0.35, -0.2], [0.6, 0.2]],
    "goal_xy_region": [[0.45, -0.25], [0.75, 0.25]],
    "minimum_separation_m": 0.15
  },
  "success": {
    "type": "object_in_region",
    "tolerance_m": 0.06,
    "hold_steps": 5
  },
  "provenance": {
    "source_event_ids": ["ego4d:video_uid:annotation_uid"],
    "split_group": "video_uid",
    "compiler_version": "berkeley_ego_semantics_v1"
  }
}
```

scenario ID 由 event ID 的 SHA256 确定性生成。同一输入、source record 和 mapping 应产生相同结果。

### 9.4 UID 白名单

只包含至少产生一个已接受 Reach/Push scenario 的 source UID：

- `ego4d_video_uids.txt`
- `egoexo_take_uids.txt`

这些文件用于 annotation-first 之后的精确视频下载。只产生 rejects 的视频/take 不进入白名单。

### 9.5 processing_report.json

包含：

- mapping version 与 SHA256。
- 每个 annotation 输入的绝对路径、输入类型、组件 annotation version 和 SHA256。
- source record、source record SHA256、license snapshot SHA256。
- canonical/accepted/rejected/scenario 数量。
- 按 source、task、rejection reason 的计数。
- 五个非报告输出文件的 SHA256。

报告不包含 AWS 凭据，也不包含原始视频内容。

## 10. 质量检查

### 10.1 自动检查

处理器已经强制：

- 顶层容器与官方 schema 关键字段类型正确。
- 时间是有限数值、`start >= 0`、`end > start`。
- source record 完整、带时区、许可快照存在。
- 输入 source 与 source record 一一对应，无多余 record。
- event ID 非空且全局唯一。
- scenario 的 split group 与 source event 一致。
- mapping 版本只能是 `berkeley_ego_semantics_v1`。
- 输出目录不存在，防止覆盖。
- credentials 不进入 source record。
- 输出按 event/scenario ID 稳定排序并绑定 SHA256。

### 10.2 统计门禁

每个 split 处理后检查：

```bash
python -m json.tool \
  "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1/processing_report.json"

wc -l \
  "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1/canonical_events.jsonl" \
  "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1/rejected_events.jsonl" \
  "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1/scenario_catalog.jsonl"
```

必须解释以下异常：

- `canonical_events == 0`：通常是文件选错或 schema 版本不支持。
- `accepted_events == 0`：可能是真实数据不含 Reach/Push，也可能是 mapping 太窄；不能直接扩大映射绕过。
- 某一 task 完全缺失：检查 source 分布，不能用另一任务替代。
- `unknown_verb/object` 占比很高：先人工抽样，再决定是否版本化扩展 mapping。
- `source_invalid` 激增：检查是否把 test/rejected annotation 当作有效输入。

### 10.3 人工分层抽检

每个 source × task × split 至少抽检：

- 接受事件 20 条；不足 20 时检查全部。
- 每个 rejection reason 10 条；不足 10 时检查全部。
- GoalStep 父子层级 10 个 goal，确认只保留叶子且时间正确。
- Ego-Exo4D 10 个 take，确认 `take_uid`、step description 与 taxonomy 一致。

人工审核表最少记录：

```text
event_id
reviewer
reviewed_at_utc
decision: accept | reject | mapping_change_candidate
reason
source_timestamp_checked
mapping_version
```

人工修改不能直接编辑生成 JSONL。应形成 mapping 变更提案，升级版本后重新运行，保证可重放。

## 11. UID-filtered 视频下载

只有在 annotation 处理和人工抽检通过后才取视频。

### 11.1 Ego4D clips

```bash
ego4d \
  --output_directory "${BERKELEY_EGO_DATA_ROOT}/raw/ego4d" \
  --datasets clips \
  --video_uid_file \
  "${BERKELEY_EGO_DATA_ROOT}/derived/scenario_catalog/train_v1/ego4d_video_uids.txt" \
  --aws_profile_name ego4d
```

如果 GoalStep 需要 grouped/full-scale video，按官方 GoalStep release 的当前 CLI 参数下载，但 UID 范围仍以处理输出为准。

### 11.2 Ego-Exo4D 448p ego video

`egoexo --uids` 接受 UID 参数，而不是 UID 文件。先核对数量，再把白名单分小批执行；不要用未经检查的 shell substitution 处理超大清单。单批示例：

```bash
egoexo \
  -o "${BERKELEY_EGO_DATA_ROOT}/raw/egoexo4d" \
  --parts downscaled_takes/448 \
  --views ego \
  --uids <reviewed_take_uid_1> <reviewed_take_uid_2> \
  --s3_profile ego4d
```

视频仅用于人工审核、后续视觉场景统计或必要的 clip cache；它们仍不提供 Berkeley 关节动作标签。

## 12. Split 与泄漏控制

处理时遵循 source 官方 split，后续再建立机器人场景 split：

- Ego4D：同一 `video_uid` 的 FHO/GoalStep 事件不能跨 split。
- Ego-Exo4D：同一 `take_uid` 不能跨 split。
- 同一 event 的全部 scenario 变体必须保留相同 `split_group`。
- prompt 改写、颜色、纹理或对象参数变体不能让 source group 跨 split。
- validation/acceptance 的 source group 不得用于 mapping 统计或训练归一化。

如果不同 annotation 文件包含相同 event ID，处理器会拒绝运行；不要通过删除 ID 后缀绕过，应先确认重复来源和 split。

## 13. 失败恢复与重跑

处理器不覆盖旧输出。重跑步骤：

1. 保留旧目录及其 `processing_report.json`。
2. 使用新目录名，如 `train_v2_candidate`。
3. 运行新 mapping/source 输入。
4. 对比 counts、reasons 和 SHA256。
5. 人工抽检变化事件。
6. 验收后由数据负责人更新“当前版本”引用；不要删除旧版本来伪装原地升级。

失败时：

- 输入/schema/source record 错误：正式输出目录不会创建。
- 进程中断：同级 `.output-name.<random>` 临时目录通常会被清理；若操作系统强杀留下临时目录，只能在确认不是其他运行实例后人工移走。
- 输出目录已存在：选择新版本名，不能删除或覆盖未知目录。
- hash 不一致：停止下游编译，重新确认输入和文件完整性。

## 14. 测试与本地验证

聚焦测试：

```bash
uv run --frozen --with pytest \
  python -m pytest tests/vla/test_build_scenario_catalog.py -v
```

语法检查：

```bash
python -m compileall -q scripts/vla/build_scenario_catalog.py
```

CLI 帮助：

```bash
python scripts/vla/build_scenario_catalog.py --help
```

测试覆盖：

- V1 mapping 版本门禁。
- 官方 FHO 主文件结构。
- GoalStep 三层层级与叶子选择。
- 官方 keystep annotations/taxonomy 结构。
- 非有限/反向时间范围。
- Reach/Push 接受与所有稳定拒收原因。
- deterministic scenario/provenance。
- duplicate event ID 与 split group。
- source record、许可快照和 credential 拒收。
- 原子输出、UID 白名单、SHA256 和真实 CLI 子进程。

### 14.1 当前验证快照（2026-08-16）

- 聚焦处理器测试：25/25 通过。
- 既有 source split 泄漏测试：3/3 通过。
- `test_rlinf_lerobot_dataset.py` 在宿主环境不可运行，因为当前环境未安装 `rlinf`；应在后续 RLInf 数据环境中验证。
- `test_rlinf_contract_manifest.py` 不能用宿主依赖栈验证：宿主为 `isaaclab-rl 0.4.7`，仓库合同要求
  rsl-rl 5 对应的 `RslRlMLPModelCfg`。按仓库环境边界，应在 `isaac-lab-template` 容器中验证，不能为本阶段修改锁文件。
- Python compile、mapping JSON、CLI help、120 列代码检查、尾随空白和 Markdown fence 检查均通过。

这些环境限制不影响 annotation → canonical event → scenario catalog 的纯标准库处理链，但在 Phase 2 开始前必须补齐
RLInf/Isaac 权威环境验证。

## 15. 向 Isaac 场景编译阶段交接

本阶段的正式交付物只有：

```text
scenario_catalog.jsonl
canonical_events.jsonl
rejected_events.jsonl
processing_report.json
人工抽检记录
对应 source record 与 license snapshot
```

下游 Isaac 编译器开始前必须确认：

1. `processing_report.json` 的所有 output SHA256 与文件一致。
2. mapping version 已冻结。
3. train/validation/acceptance source group 不重叠。
4. Reach/Push 分别有足够场景，不用 aggregate 掩盖缺失任务。
5. 人工抽检完成并可追溯。
6. 下游只读取 `scenario_catalog.jsonl`，不从人类视频生成 10D action。

下一阶段才会把 scenario 参数编译到现有 FixedHand Reach/Push Isaac task，由规则器/规划器生成机器人 Ego action，并写入 LeRobot v3。该阶段不属于本文已执行范围。

## 16. 完成检查表

### 数据负责人

- [ ] Ego4D/Ego-Exo4D 许可有效。
- [ ] AWS profile 已在交互终端配置且未写入仓库。
- [ ] license snapshot 文件存在。
- [ ] source record 字段完整且无 credential。
- [ ] annotation-first 下载完成。
- [ ] train/val 输入路径已核实。

### 处理执行人

- [ ] 处理器使用冻结 mapping version。
- [ ] 每个 split 使用独立新输出目录。
- [ ] processing report counts 已检查。
- [ ] rejects 原因分布已检查。
- [ ] UID 白名单只含 accepted source groups。
- [ ] 自动测试与语法检查通过。

### 审核人

- [ ] source × task × split 分层抽检完成。
- [ ] GoalStep 叶子层级与时间检查完成。
- [ ] taskgraph/taxonomy 与 keystep 对齐检查完成。
- [ ] relations object names 只用于核验，没有变成 action label。
- [ ] 无 human-to-robot 伪动作字段。
- [ ] 允许交接 Isaac scenario compilation。
