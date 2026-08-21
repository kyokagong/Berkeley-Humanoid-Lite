# Berkeley Humanoid Lite：Ego4D 数据下载与预处理方法

> 状态：已执行并验证
>
> 执行日期：2026-08-19
>
> 数据版本：Ego4D v2.1；FHO annotation v2.0；GoalStep annotation v1.0
>
> 范围：metadata + FHO/GoalStep annotations，以及精准筛选的 FHO clips；不含机器人动作或 RLInf 训练

## 1. 目的与边界

本流程实现设计中的“人类 Ego annotation → canonical events → 可实现性过滤 → Reach/Push scenario
catalog”。Ego4D 只提供任务语义、对象和步骤先验，不能被当作 Berkeley Humanoid Lite 的关节动作监督。

第一阶段不下载媒体；第二阶段只下载 35 个已接受事件涉及的 28 个 `clips`，再裁剪为 35 个短边 540 的
事件片段。没有做人手轨迹到机器人 10D/13D action 的映射；没有运行 Isaac、规则器专家、LeRobot、
π0.5、RLInf、WBC 或真机。数据根目录固定为
`/data/kk/berkeley_ego_data`，不把受许可约束的数据放入源码仓库。

## 2. 安全启用凭据

项目根目录 `.env` 只包含 `AWS_ACCESS_KEY_ID` 和 `AWS_SECRET_ACCESS_KEY`，权限必须为 `600`：

```bash
chmod 600 .env
```

Ego4D CLI 1.7.3 要求 profile 名称。实际执行时 source `.env`，再创建权限为 `600` 的临时 profile；命令
退出时由 `trap` 删除。密钥不得出现在参数、日志、source record、checksum 或本文档中。

```bash
set +x
umask 077
set -a
. ./.env
set +a

ego_credentials_file=$(mktemp /tmp/ego4d-credentials.XXXXXX)
ego_config_file=$(mktemp /tmp/ego4d-config.XXXXXX)
trap 'rm -f "$ego_credentials_file" "$ego_config_file"' EXIT

printf '[ego4d]\naws_access_key_id=%s\naws_secret_access_key=%s\n' \
  "$AWS_ACCESS_KEY_ID" "$AWS_SECRET_ACCESS_KEY" > "$ego_credentials_file"
printf '[profile ego4d]\nregion=us-west-1\noutput=json\n' > "$ego_config_file"

unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
export AWS_SHARED_CREDENTIALS_FILE="$ego_credentials_file"
export AWS_CONFIG_FILE="$ego_config_file"
export AWS_DEFAULT_REGION=us-west-1
```

认证只检查成功/失败，不打印账户、ARN 或凭据：

```bash
/root/.local/bin/aws sts get-caller-identity --region us-west-1 >/dev/null
```

批准信息只给出到期日期 `2026-09-02`，source record 因此使用 `access_expires_on`，不推断时区和秒级
时刻。密钥曾出现在会话消息中，本次工作结束后应轮换。

## 3. Annotation-first 下载

实际环境：`.venv/bin/ego4d` 1.7.3、AWS CLI 2.36.24、区域 `us-west-1`。下载前可用空间为
1,189,367,169,024 bytes。

```bash
.venv/bin/ego4d \
  --output_directory /data/kk/berkeley_ego_data/raw/ego4d \
  --datasets annotations \
  --metadata \
  --benchmarks FHO goalstep \
  --version v2_1 \
  --aws_profile_name ego4d \
  --yes
```

CLI 显示 17 个 S3 annotation 对象、约 2.25 GB，并执行对象版本检查与下载后完整性检查。本地最终有
20 个文件，因为还包括 `ego4d.json`、`manifest.csv` 和 `manifest.ver`。CLI 的本地目录名是
`v2/annotations`，但 GoalStep 对象来自 v2.1 release；版本应以 source record 和 manifest 为准。

关键输入：

```text
/data/kk/berkeley_ego_data/raw/ego4d/ego4d.json
/data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/fho_main.json
/data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/goalstep_train.json
/data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/goalstep_val.json
/data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/manifest.csv
/data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/manifest.ver
```

`goalstep_trainval.json` 和 unannotated test 随官方包保存但不进入处理。实际检查表明 trainval 文件不是
train/val 顶层 video 列表的简单并集，不能代替官方 split 文件。

## 4. 许可、来源与 checksum

```text
/data/kk/berkeley_ego_data/manifests/licenses/Ego4D-Licenses-Draft-2026-08-19.pdf
/data/kk/berkeley_ego_data/manifests/licenses/ego4d-start-here-2026-08-19.html
/data/kk/berkeley_ego_data/manifests/sources/ego4d_v2_1.json
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_v2_1_downloaded_sha256.txt
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_v2_1_provenance_sha256.txt
```

source record 记录 source、release、许可快照、下载时间、benchmark、split、CLI、非商业研究用途、到期日期和
annotation-only 范围。处理器会拒绝名称包含 `access_key`、`credential`、`password`、`secret` 或
`token` 的 source-record 字段。

```bash
cd /data/kk/berkeley_ego_data
sha256sum -c manifests/checksums/ego4d_v2_1_downloaded_sha256.txt
```

## 5. 真实 schema 与解析

### 5.1 FHO v2.0

顶层是 `version/date/description/metadata/videos`。每个 video 有 `video_uid` 和
`annotated_intervals[]`，每个 interval 有 `narrated_actions[]`。

事件 ID：

```text
有 action.uid：ego4d:<video_uid>:<action_uid>
缺 action.uid：ego4d:<video_uid>:<interval_index>:<action_index>
```

不能使用 `narration_annotation_uid`：它标识一组 narration，在真实 FHO 中被大量动作共享。最终唯一性门禁
仍保留，任何重复 ID 都使整次原子发布失败。有效性要求 `is_valid_action` 为真，且 `is_rejected` 和
`is_invalid_annotation` 不为真。

### 5.2 GoalStep v1.0

真实文件顶层是 `version/split/videos`。解析器也兼容早期裸列表/`annotations` 包装，但当前官方数据读取
`videos`。递归遍历 `segments`，只输出叶子 substep，避免 goal、step、substep 重复。

叶子有效性要求 goal 和 leaf 的 `is_procedural` 均为真，并且 `is_relevant != irrelevant`。train 和 val
分别运行；实际 video UID 为 583/134，交集为 0。报告保留官方 `version` 和 `split`。

## 6. Canonical event 与筛选

每个事件保存：`event_id`、`source/source_uid`、`split_group`、`start_s/end_s`、原始与规范化动词/对象、
`goal_text`、前置/后置条件、`source_valid` 和 `license_ref`。`split_group` 固定为 video UID，避免同一视频
跨下游 split。时间必须有限、非负且 `end_s > start_s`。

映射文件为 `configs/vla/ego_semantic_mapping_v1.json`，版本 `berkeley_ego_semantics_v1`。V1 只接受：

- Reach：`reach/touch/reach for/move hand to`；
- Push：`push/slide`；
- 对象：cylindrical container（bottle/cup/mug/can）或 rigid block（block/cube）。

过滤顺序：官方无效 → grasp → tool → liquid → articulation → deformable → unknown verb → unknown object。
完整拒收事件写入 `rejected_events.jsonl` 并带 `rejection_reason`，只有通过全部门禁的事件进入 catalog 和
媒体 UID 白名单。

Reach 场景保存末端接近目标的 success 语义；Push 保存对象进入目标区的 success 语义。场景同时包含资产
族、颜色、尺度/质量/摩擦范围、初始化区域和 tolerance。它是 Isaac 场景规格，不是 π0.5 action 数据。

## 7. 实际预处理命令

```bash
.venv/bin/python scripts/vla/build_scenario_catalog.py \
  --ego4d-fho /data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/fho_main.json \
  --source-record /data/kk/berkeley_ego_data/manifests/sources/ego4d_v2_1.json \
  --mapping configs/vla/ego_semantic_mapping_v1.json \
  --output /data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_fho_v1

.venv/bin/python scripts/vla/build_scenario_catalog.py \
  --ego4d-goalstep /data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/goalstep_train.json \
  --source-record /data/kk/berkeley_ego_data/manifests/sources/ego4d_v2_1.json \
  --mapping configs/vla/ego_semantic_mapping_v1.json \
  --output /data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_goalstep_train_v1

.venv/bin/python scripts/vla/build_scenario_catalog.py \
  --ego4d-goalstep /data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/goalstep_val.json \
  --source-record /data/kk/berkeley_ego_data/manifests/sources/ego4d_v2_1.json \
  --mapping configs/vla/ego_semantic_mapping_v1.json \
  --output /data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_goalstep_val_v1
```

处理器拒绝覆盖已有目录，并在相同父目录构建临时目录；所有文件与哈希成功后才原子 rename。每个输出目录
包含 canonical/rejected/scenario JSONL、三种 UID 清单和 `processing_report.json`。

本次只有 FHO 产生 35 个场景和 27 个唯一 video UID。媒体阶段进一步解析得到 28 个唯一 canonical
`clip_uid`，并以该白名单为下载上限。

官方参考：

- [Ego4D Start Here](https://ego4d-data.org/docs/start-here/)
- [Ego4D CLI](https://ego4d-data.org/docs/CLI/)
- [Ego4D v2.1 update](https://ego4d-data.org/docs/updates/)
- [Ego4D annotation schemas](https://ego4d-data.org/docs/data/annotations-schemas/)
- [FHO overview](https://ego4d-data.org/docs/tutorials/FHO_Overview/)
- [GoalStep schema](https://github.com/facebookresearch/ego4d-goalstep)

## 8. `clips_540ss` 可用性与等价路径

执行日期的 Ego4D v2.1 CLI 数据集清单包含 `clips`、`video_540ss` 和 `clip_256ss`，但没有网站文档中提到的
`clips_540ss`。`video_540ss` 是整段长视频，下载它会显著扩大范围；`clip_256ss` 又低于本项目指定的 540
短边。因此采用等价且更精确的路径：只下载 28 个原始 canonical `clips`，按 FHO action 的 clip-relative
时间裁剪，再在本地统一短边 540。文档和目录均称为“本地 540 事件片段”，不冒充官方 `clips_540ss` 产品。

35 个 accepted action 来自 27 个原视频，但分布在 28 个 clip 中。下载白名单是：

```text
/data/kk/berkeley_ego_data/manifests/media/ego4d_fho_reach_push_clip_uids_v1.txt
```

下载前官方 CLI 估算 28 个 `clips` 为 1.0153 GiB（约 1.09 GB）。实际 28 个 MP4 加官方
`manifest.csv/manifest.ver` 共 1,095,517,555 bytes。

## 9. 精准媒体下载

复用第 2 节的临时 AWS profile，不把凭据写入命令或报告：

```bash
.venv/bin/ego4d \
  --output_directory /data/kk/berkeley_ego_data/raw/ego4d \
  --datasets clips \
  --benchmarks FHO \
  --video_uid_file /data/kk/berkeley_ego_data/manifests/media/ego4d_fho_reach_push_clip_uids_v1.txt \
  --version v2_1 \
  --aws_profile_name ego4d \
  --no-metadata \
  --yes
```

尽管 CLI 参数名为 `video_uid_file`，`clips` manifest 的可下载 UID 是 canonical clip UID。本次输出恰为
白名单中的 28 个 MP4；官方下载器的对象版本与下载后 integrity check 均通过。原始媒体保存在：

```text
/data/kk/berkeley_ego_data/raw/ego4d/v2/clips
```

媒体阶段新增审计文件：

```text
/data/kk/berkeley_ego_data/manifests/sources/ego4d_fho_clips_v2_1.json
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_fho_reach_push_clips_v1_sha256.txt
```

source record 只记录 release、benchmark、选择清单、下载时间、许可快照、非商业用途和访问到期日，不含
AWS 凭据。SHA256 清单覆盖 28 个 MP4 和两个官方 manifest 文件。

## 10. 事件到 clip 的精确关联

`scripts/vla/build_ego4d_event_clips.py` 同时读取 `fho_main.json` 和已冻结的
`scenario_catalog.jsonl`，只处理 catalog 中的 35 个 event ID。关联规则与 annotation 处理器保持一致：

```text
action.uid 存在：ego4d:<video_uid>:<action.uid>
action.uid 缺失：ego4d:<video_uid>:<interval_index>:<action_index>
```

每个 scenario 必须且只能有一个源事件；每个事件必须恰好在 FHO 中命中一次；`scenario_id`、event ID 和
输出文件名均不得重复。裁剪使用 `annotated_intervals[].clip_uid`、action 的 `clip_start_sec` 和
`clip_end_sec`。这里不能使用 `start_sec/end_sec`，后者是原始长视频时间，直接用于 canonical clip 会发生
时间错位。时间必须为有限非负数、`end > start`，并且结束时间不得超过 ffprobe 读到的源 clip 时长。

## 11. 540 预处理参数与命令

```bash
.venv/bin/python scripts/vla/build_ego4d_event_clips.py \
  --fho /data/kk/berkeley_ego_data/raw/ego4d/v2/annotations/fho_main.json \
  --scenarios /data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_fho_v1/scenario_catalog.jsonl \
  --clips-root /data/kk/berkeley_ego_data/raw/ego4d/v2/clips \
  --source-record /data/kk/berkeley_ego_data/manifests/sources/ego4d_fho_clips_v2_1.json \
  --output /data/kk/berkeley_ego_data/derived/ego4d_fho_event_clips_540_v1
```

每个事件执行等价的 ffmpeg 操作：

```bash
ffmpeg -v error -ss <clip_start_sec> -i <clip_uid>.mp4 -t <duration> \
  -map 0:v:0 -an -vf scale=-2:540 \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 \
  -map_metadata -1 -movflags +faststart <scenario_id>.mp4
```

竖屏输入使用 `scale=540:-2`；横屏输入使用 `scale=-2:540`。保持宽高比，计算边自动取偶数。删除音频是
数据最小化措施，也避免把未设计的 audio modality 混入 π0.5 MVP；删除容器 metadata 避免无关环境信息。
单线程 H.264 编码配合排序后的场景顺序用于稳定复现，而不是追求吞吐。

发布采用同父目录临时目录：只有 35 段全部通过，manifest/report 写完后才原子 rename。输出目录已存在时
脚本拒绝覆盖，防止误删或混合旧数据。

## 12. 输出合同与验证

正式输出：

```text
/data/kk/berkeley_ego_data/derived/ego4d_fho_event_clips_540_v1/
├── clips/<scenario_id>.mp4          # 35 个
├── event_clip_manifest.jsonl        # event/scenario/时间/尺寸/时长/bytes/SHA256
└── processing_report.json           # 输入血缘、变换参数、统计和 manifest hash
```

每段发布前由 ffprobe 验证：恰好一个视频流、短边 540、时长为正、与 annotation 请求时长误差不超过
0.2 秒。正式结果只有 720×540 和 960×540；35 段总时长 275.867 秒、总大小 92,874,133 bytes，最大时长
误差 0.000334 秒。最终清单：

```text
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_fho_event_clips_540_v1_sha256.txt
```

在独立 `/tmp` 目录完整复跑后，`event_clip_manifest.jsonl` 字节级一致，35 个输出 SHA256、总时长和总
bytes 全部一致。

## 13. 训练使用边界

这些片段可以用于视觉/语言表征、任务检索、阶段识别或作为机器人轨迹的语义条件，但仍没有 Berkeley
Humanoid 的 observation/action。不能把人手像素运动直接作为 WBC 目标，也不能单独转换成 LeRobot action
episode 后交给 RLInf。下一步必须人工查看 35 段是否真的对应可实现的 Reach/Push，并与 Isaac 规则器生成的
机器人 Ego observation/action 通过 scenario ID 配对；真正的 π0.5 SFT 主监督仍来自机器人执行数据。
