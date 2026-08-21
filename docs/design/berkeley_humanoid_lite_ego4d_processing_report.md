# Berkeley Humanoid Lite：Ego4D 下载与预处理报告

> 报告日期：2026-08-19
>
> 结果：annotations 与精准 FHO clips 下载成功；35 个本地 540 事件片段处理成功；确定性复跑通过
>
> 用途：非商业研究；人类 Ego 任务语义，不是机器人 action supervision

## 1. 结论

Ego4D v2.1 metadata、FHO 和 GoalStep annotations 已由官方 CLI 下载到独立数据盘。官方下载器完成 S3
对象版本和完整性检查，本地 SHA256 清单二次复核通过。

| 输出 | Canonical | Accepted/Scenario | Rejected | 唯一媒体 UID |
|---|---:|---:|---:|---:|
| FHO v2.0 | 155,369 | 35 | 155,334 | 27 |
| GoalStep train v1.0 | 27,600 | 0 | 27,600 | 0 |
| GoalStep val v1.0 | 6,732 | 0 | 6,732 | 0 |
| 合计 | 189,701 | 35 | 189,666 | 27 |

FHO 的 35 个场景为 Reach 29、Push 6，接受率约 0.022527%。低接受率是严格 V1 任务边界的结果，不是
下载或解析失败。

## 2. 下载与血缘

下载根目录：`/data/kk/berkeley_ego_data/raw/ego4d`。

- 文件数：20；总计 2,509,515,394 bytes；
- `ego4d.json`：89,177,220 bytes；
- `fho_main.json`：2,071,598,501 bytes；
- `goalstep_train.json`：13,572,187 bytes；
- `goalstep_val.json`：3,339,877 bytes；
- 其余为 FHO 派生 benchmark annotations、taxonomy、GoalStep trainval/test 和官方 manifest；
- 本节统计的是 annotation 阶段，当时未下载视频、clips、音频或 raw components；媒体阶段见下一节。

审计文件：

```text
/data/kk/berkeley_ego_data/manifests/licenses/Ego4D-Licenses-Draft-2026-08-19.pdf
/data/kk/berkeley_ego_data/manifests/licenses/ego4d-start-here-2026-08-19.html
/data/kk/berkeley_ego_data/manifests/sources/ego4d_v2_1.json
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_v2_1_downloaded_sha256.txt
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_v2_1_provenance_sha256.txt
```

原始文件 SHA256 清单自身的 SHA256：

```text
139f191f0434e5559ed2e1af6cd7e7af7c4ed88226e8adf7328562920ed93b91
```

source record 保存 v2.1、FHO/GoalStep、train/val、CLI 1.7.3、非商业研究、annotation-only 和
`access_expires_on=2026-09-02`，不含任何凭据。FHO report 记录 annotation 2.0；GoalStep report 记录
annotation 1.0 与 official split。

## 3. 精准媒体下载与 540 处理结果

当前 Ego4D v2.1 CLI 不暴露名为 `clips_540ss` 的数据集，因此没有扩大到 `video_540ss` 长视频；实际采用
28 个原始 canonical `clips` 加本地精确裁剪/短边 540 转码。

| 指标 | 结果 |
|---|---:|
| Accepted event | 35 |
| Reach / Push | 29 / 6 |
| 唯一原视频 UID | 27 |
| 唯一源 clip UID | 28 |
| 原始 MP4 | 28 |
| 原始目录总大小（含两个官方 manifest） | 1,095,517,555 bytes |
| 输出 MP4 | 35 |
| 请求总时长 | 275.866667 s |
| 实际总时长 | 275.867000 s |
| 输出总大小 | 92,874,133 bytes |
| 输出尺寸 | 720×540、960×540 |
| 单段时长范围 | 4.867–8.000 s |
| 最大时长绝对误差 | 0.000334 s |
| 唯一输出 SHA256 | 35 |

正式目录：

```text
/data/kk/berkeley_ego_data/raw/ego4d/v2/clips
/data/kk/berkeley_ego_data/derived/ego4d_fho_event_clips_540_v1
```

审计文件：

```text
/data/kk/berkeley_ego_data/manifests/media/ego4d_fho_reach_push_clip_uids_v1.txt
/data/kk/berkeley_ego_data/manifests/sources/ego4d_fho_clips_v2_1.json
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_fho_reach_push_clips_v1_sha256.txt
/data/kk/berkeley_ego_data/manifests/checksums/ego4d_fho_event_clips_540_v1_sha256.txt
```

关键 SHA256：

```text
原始媒体 checksum 清单  d2029f2e75aa72b2e8d93ce4e7ee433d417447f0a0c4de47ecebe6f2360a7e9d
处理后 checksum 清单    b30adbfc1a673b74f53c906246eee438e1633709d7a2907d72037d253bb7325f
event_clip_manifest      ceaa1f909ed30e6bcebaf4b6c1e655de71ad3d77310bb6149e959a82704ddb33
```

处理参数为 clip-relative 精确时间、保持宽高比的短边 540、H.264 CRF 18、`yuv420p`、移除音频与
metadata。逐段 ffprobe 验证和最终 SHA256 复核均通过。

## 4. FHO annotation 结果

| 指标 | 数量 |
|---|---:|
| Canonical events | 155,369 |
| Accepted Reach | 29 |
| Accepted Push | 6 |
| Rejected | 155,334 |
| Scenario catalog | 35 |
| 唯一 accepted video UID | 27 |

拒收原因：

| 原因 | 数量 |
|---|---:|
| `unknown_verb` | 80,736 |
| `source_invalid` | 32,790 |
| `requires_grasp` | 25,759 |
| `requires_tool` | 6,912 |
| `unsupported_articulation` | 4,243 |
| `unknown_object` | 2,692 |
| `unsupported_liquid` | 2,009 |
| `unsupported_deformable` | 193 |

正式目录：

```text
/data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_fho_v1
```

关键 SHA256：

```text
canonical_events.jsonl  ff8f0b472a37b2c0870e5f1a6621603f7a9e97eca179efdbd78bb06aa882ce4e
rejected_events.jsonl   bbb73ac92234a8f40435f3d5cbc514e8f72b62eed4107ef928b328b2c32eefbc
scenario_catalog.jsonl  bf7d7399e6aedeeef60a9175c90856e383cc1c041724a893ca31d9902e875f2d
ego4d_video_uids.txt    d74b7c0275cc1e245879bfe26e691e6315b63dbecfae8e8cc40b750cc5bd62d8
```

## 5. GoalStep 结果

### Train

| 指标 | 数量 |
|---|---:|
| 官方 video UID | 583 |
| Canonical leaf events | 27,600 |
| 通过 procedural/relevance 门禁 | 2,029 |
| Accepted Reach/Push | 0 |
| Rejected | 27,600 |

拒收：`source_invalid=25,571`、`unknown_verb=1,776`、`requires_tool=213`、
`unsupported_liquid=17`、`unsupported_articulation=16`、`requires_grasp=7`。

### Validation

| 指标 | 数量 |
|---|---:|
| 官方 video UID | 134 |
| Canonical leaf events | 6,732 |
| 通过 procedural/relevance 门禁 | 717 |
| Accepted Reach/Push | 0 |
| Rejected | 6,732 |

拒收：`source_invalid=6,015`、`unknown_verb=645`、`requires_tool=57`、
`unsupported_liquid=7`、`unsupported_articulation=6`、`requires_grasp=2`。

train 与 val UID 交集为 0。通过官方有效性门禁的叶子步骤均未命中 V1 支持的 Reach/Push 动词，因此
accepted 为 0；没有扩充别名或降低门禁来制造正样本。

```text
/data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_goalstep_train_v1
/data/kk/berkeley_ego_data/derived/scenario_catalog/ego4d_goalstep_val_v1
```

## 6. 多轮反思发现与修复

### GoalStep 顶层包装

旧解析器只接受裸列表或 `annotations`；官方文件实际使用 `videos`。先增加失败测试，再让解析器优先读取
`videos`，同时保留旧格式兼容。

### FHO 事件 ID

旧解析器优先使用 `narration_annotation_uid`。真实 FHO 中它是一组 action 共享的 narration 标识，造成
3,607 个重复组和 151,685 个额外重复行。检查证明有值的 action `uid` 在同一 video 内无重复；缺失时使用
interval/action 位置。修复后仍保留全局唯一性门禁。

### GoalStep 报告血缘

旧 report 把 annotation version 固定为 `null` 且不记录 split。失败测试覆盖后，从官方 JSON 顶层保存
`version=1.0` 与 `official_split=train/val`。

### 到期日精度

批准信息只给出日期，没有具体时刻。最终记录 `access_expires_on=2026-09-02`，不伪造 UTC 秒级失效时间。

### GoalStep 零接受率

对 train/val 的 source-valid 子集再次统计后，规范动词仍全部为 `None`。因此 0 是映射和任务边界的真实
结果，不能通过放宽规则掩盖。

### 网站 `clips_540ss` 与实际 release 不一致

先枚举 v2.1 CLI 数据集，确认只有 `clips`、`video_540ss`、`clip_256ss`，没有盲目请求不存在的
`clips_540ss`。选择原始 clip 后本地转 540，既满足输入规格，也避免下载完整长视频。

### video UID 与 clip UID 不是同一层级

35 条 accepted event 对应 27 个原视频，但实际跨 28 个 canonical clip。媒体下载白名单因此必须由
FHO interval 的 `clip_uid` 生成，不能直接复用 27 个 video UID 计数。

### 两套时间轴不能混用

scenario catalog 中的 `start_s/end_s` 用于原视频血缘；实际裁剪必须使用 action 的
`clip_start_sec/clip_end_sec`。新测试用共享 narration UID 的两个 action 锁定 action UID 和 clip-relative
时间，防止静默裁错片段。

### 媒体仍不是机器人动作数据

下载视频并不填补 embodiment gap。当前 35 段只进入语义/视觉候选池；在人工质量与隐私抽查、机器人
scenario 生成和 observation/action 对齐之前，不标记为可直接用于 π0.5 action SFT 的 episode。

## 7. 验证证据

```text
AWS STS 认证：通过，未打印身份或凭据
Ego4D CLI S3 对象/版本检查：通过
Ego4D CLI 下载后 integrity check：通过
20 个原始文件 sha256sum -c：通过
tests/vla/test_build_scenario_catalog.py：31 passed
FHO 完整处理：通过；峰值 RSS 4,790,624 KiB；耗时约 55.22 s
GoalStep train/val 完整处理：通过
三份输出在 /tmp 独立复跑：全部 output_sha256 一致
GoalStep train/val UID 交集：0
28 个原始 clips 官方 integrity check：通过
28 个 MP4 + 官方 manifest 的本地 SHA256：全部通过
tests/vla/test_build_ego4d_event_clips.py：1 passed
35 个输出逐段 ffprobe（单视频流、短边、时长）：全部通过
35 个输出 + manifest/report 的最终 SHA256：全部通过
独立目录完整转码复跑：manifest、逐段 SHA256、总时长、总 bytes 一致
```

完整 `tests/vla` 未记为通过：collection 在外部 `lingbot-vla-v2` 的 balanced-sampler 测试处因当前环境缺少
`torchdata` 报错。本次没有为无关路径安装或修改依赖；该问题不影响已经单独执行的 31 个 scenario-catalog
测试和三份真实数据复跑。

处理器和 mapping 在文档生成前的 SHA256：

```text
scripts/vla/build_scenario_catalog.py     381f29bf46508e9a3933ddb3a2491a1ed916f2c1f81420dc30bb699d3f59c7eb
configs/vla/ego_semantic_mapping_v1.json  42ed63402bb5b7283538d27c97ba691ad0c9b965fb508b11e20545e80c8102ed
scripts/vla/build_ego4d_event_clips.py     eee5054fb5e515ed381fdcb65f5488df5740c30bb503fb7571ae2f6a7b9f3685
```

正式复现以各 `processing_report.json` 内的 mapping/input/output 哈希为准。本次没有使用 Git，也没有运行
Isaac、RLInf、WBC 或硬件命令。

## 8. 下一门禁

当前可交给场景编译阶段的是 FHO 的 35 条 scenario。GoalStep 可作为任务图、语言和长程步骤研究的拒收池，
但不能在固定基座 Reach/Push V1 中冒充正样本。

1. 人工观看全部 35 个短片，标记目标可见性、动作语义正确性、遮挡、隐私和不适宜内容；
2. 将通过人工门禁的 scenario 编译到 Isaac，由规则器/脚本专家生成机器人 Ego observation/action；
3. 按 scenario ID 建立“人类语义片段 ↔ 机器人 episode”关联，但保持数据模态和许可边界；
4. 通过合同和质量门禁后生成 LeRobot v3，再交给 RLInf 的 π0.5 LoRA SFT；
5. 如要支持 open/grasp/tool，先升级机器人任务与动作合同，不直接扩展人类数据映射。
