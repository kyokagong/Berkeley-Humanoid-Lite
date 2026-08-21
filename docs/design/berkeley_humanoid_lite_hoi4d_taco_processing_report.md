# Berkeley Humanoid Lite：HOI4D + TACO 数据实施报告

> 报告时间：2026-08-19
>
> 结论：TACO D0–D2 已完成；HOI4D D1 被官方入口和 participant 门禁阻塞；当前不可进入 VLA 训练

## 1. 执行结论

本次按已确认路线 A 完成了许可快照、官方来源盘点、TACO 注释/pose/model 下载、归档验证、真实 schema 适配、
2212 条第一视角序列预处理和确定性复跑。全程未使用 Git。

严格 FixedHand Reach/Push 过滤后接受数为 0。这说明预处理器按能力边界工作正常，同时证明 TACO 的 sequence-level
动作标签不能单独支持当前 Reach/Push VLA 语义训练。HOI4D 本应补足显式 action segmentation，但其官方 OneDrive
入口在当前环境返回 403，无法合法取得真实 `color.json` 来完成 adapter 和处理。

## 2. 数据下载结果

| 来源/组件 | 状态 | 压缩 bytes | 展开/内容验证 |
|---|---|---:|---|
| HOI4D project/license/instructions | 完成 | 82,386 | instructions 27 members |
| HOI4D ActionSeg code | 完成 | 24,795,053 | 76 members |
| HOI4D annotations/camera/hand | 阻塞 | 0 | 官方 OneDrive HTTP 403 |
| TACO instructions | 完成 | 55,062,325 | 82 members |
| TACO camera parameters | 完成 | 18,689,683 | 2317 sequences |
| TACO hand poses | 完成 | 15,231,790,511 | 11,737 members；逐成员大小一致 |
| TACO object poses | 完成 | 34,340,303 | tool/target 各 2317 |
| TACO object models | 完成 | 424,209,827 | 206 meshes |
| RGB-D/allocentric media | 按范围不下载 | 0 | accepted UID 为空 |

下载清单统计为 11 个已下载 artifact、4 个 blocked artifact、压缩下载总字节 15,789,006,906。数据根目录含压缩包
和解压内容共约 42.90 GB，完成后仍有约 1.19 TB 可用空间。

机器可读证据：

- `/data/kk/berkeley_ego_data/manifests/download_inventory.json`
- `/data/kk/berkeley_ego_data/manifests/checksums/downloaded_sha256.txt`
- `/data/kk/berkeley_ego_data/reports/download_report.json`
- `/data/kk/berkeley_ego_data/reports/source_schema_inventory.json`

## 3. TACO schema 与覆盖

| 项目 | 观察值 |
|---|---:|
| overall sequences | 2317 |
| egocentric available / processed | 2212 |
| triplets | 151 |
| actions | 15 |
| tools | 17 |
| targets | 9 |
| official train | 953 overall / 898 ego |
| official test_1 | 225 overall / 220 ego |
| official test_2 | 234 overall / 229 ego |
| official test_3 | 354 overall / 338 ego |
| official test_4 | 551 overall / 527 ego |

实际 triplet 顺序由官方 list 确认为 `(action, tool, target)`。所有 2317 个 sequence name 全局唯一，official split 与
overall 一一对应；2212 条 ego list 是 overall 的严格子集。处理区间由 object-pose `(frames, 4, 4)` header 和 30 FPS
计算，范围为 2.2667–13.7333 秒。

## 4. Canonical 与过滤结果

| 指标 | 数量 |
|---|---:|
| canonical events | 2212 |
| accepted events | 0 |
| rejected events | 2212 |
| scenario catalog | 0 |
| requires_tool | 260 |
| unsupported_liquid | 157 |
| unknown_verb | 1795 |

action 分布中 brush=393、dust=319、scrape off=250、cut=245、pour in some=157、empty=151、skim off=149、
put in=146、put out=137、stir=84，其余更少。没有官方显式 Reach/Push 标签。实现没有把工具、液体、双手或复合动作
降格为 FixedHand Push，也没有把人手/物体 pose 转换成 Berkeley action。

## 5. 完整性与确定性

已验证：

- 所有下载 final file 的声明大小和实际大小一致；
- 核心归档无路径穿越、绝对路径、symlink 或规范化重名；
- Hand Poses 11,737 个成员存在且展开字节数逐项匹配；
- TACO overall/ego/split membership 无重复、无缺失；
- 每个已处理 sequence 恰有一个 tool pose 和一个 target pose，shape 和帧数相同；
- 同一真实输入在第二个临时 output 运行后，六个输出文件 SHA256 全部一致；
- source record、license snapshot、mapping 和输入聚合 hash 已进入 `processing_report.json`。
- 已生成 73 条确定性 split/rejection 分层复核样本，全部保持 `pending`，未伪造人工审核结论。

主要 hash：

| 产物 | SHA256 |
|---|---|
| canonical_events.jsonl | `06a60da3139932679041ca3553dea2e429f31064db5d664b5049b9eced667f9c` |
| rejected_events.jsonl | `cc8cf18a5584194a64f1c768e8d99f02331c62c51e3e69f0fc0bc44eff275123` |
| scenario_catalog.jsonl | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| TACO input aggregate | `31c2e46b57643a2a3464ff4719b866b38d1022dc3b5be4edd500516a792707ec` |

## 6. 质量门禁状态

| 门禁 | 状态 | 说明 |
|---|---|---|
| 官方许可快照 | 通过 | HOI4D CC BY-NC；TACO CC BY |
| 存储预算 | 通过 | 20 GB pose/model 和 100 GB free-space 门禁均满足 |
| 下载/hash | 通过 | TACO D1 完成 |
| 归档安全 | 通过 | 四类危险项均为 0 |
| TACO schema/split | 通过 | 真实清单和 pose header 已验证 |
| 输出确定性 | 通过 | 六个 hash 一致 |
| HOI4D annotations | 阻塞 | 官方 OneDrive 403 |
| HOI4D participant split | 阻塞 | 设计要求 9，公开 release 观察到 4 |
| 显式 Reach/Push | 未通过 | TACO accepted=0 |
| geometry Reach | 未运行 | MANO 模型缺失且需单独许可 |
| 人工 precision | 未运行 | 没有 accepted/geometry sample 可评审 |
| VLA 训练就绪 | 否 | scenario catalog 为空 |

## 7. 实现与测试

代码变化限制在既有处理器和测试：

- `scripts/vla/build_scenario_catalog.py`：新增严格 TACO root parser、NPY header shape 读取、source record、CLI 和 UID 输出；
- `tests/vla/test_build_scenario_catalog.py`：新增真实 triplet/split/pose shape、错误 membership、pipeline 和 CLI 测试；
- `tests/vla/fixtures/`：保存最小官方结构，不含媒体、生物数据或凭据。

Focused test：29 passed。处理器保持现有 Ego4D/Ego-Exo4D 输入兼容，mapping V1 未修改，也没有增加依赖、parser
framework、数据库或下载服务。

## 8. 风险与下一步

当前最大风险不是算力，而是数据语义覆盖。4 × RTX 4090 对后续 π0.5 微调足够，但 accepted human scenario 为 0
时启动 RLInf 训练没有意义。

建议按顺序执行：

1. 解决 HOI4D 官方 annotation 访问，取得真实 action `color.json`；
2. 核对完整 annotation 是否包含九位 participant，再冻结 7/1/1 split；
3. 以真实 schema 完成 HOI4D adapter 和人工语义 precision；
4. 只有需要扩大 Reach 时，合法取得 MANO 模型并设计隔离、安全的 pickle→tensor 流程；
5. geometry Reach 通过 ≥90% 人工 precision 后再生成 accepted UID；
6. accepted catalog 非空并通过门禁后，才进入 selected RGB、Isaac 场景编译、机器人专家数据和 RLInf π0.5。

本阶段不会因为 TACO 数据已下载就自动进入 D3、训练或部署。
