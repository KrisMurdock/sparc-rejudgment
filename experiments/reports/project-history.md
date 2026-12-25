> Historical project notes. Commands and absolute worktree paths below record earlier executions. Use the current [experiment guide](../README.md) for the new layout.

# Decision Probability Feedback Experiments

## 论文目录

论文材料按通用类型归档，使用 `conference`（会议）和 `journal`（期刊）：

- 会议论文：`papers/conference/<论文英文标题>/`
- 期刊论文：`papers/journal/<论文英文标题>/`

标题目录统一使用小写，空格和标点替换为连字符。各篇论文保存自己的稿件、图表、参考文献、模板和研究文档。

论文统一归档到 the private development archive 。本地实验脚本位于 `sparc/conll_study/`，运行入口为 `python -m sparc.conll_study.<脚本名>`；原始数据和实验结果继续保存在 Git 忽略的 `data/`、`results/` 中。

## CoNLL full-paper study

The current paper target is a CoNLL full paper on whether a reviewer can use peer evidence in natural language inference. The [working manuscript](../../paper/working-paper.md) reports completed ANLI/TREC and GLUE Diagnostic results; the [prospective linguistic diagnostic protocol](../protocols/prospective-study.md) froze the GLUE study before calls. Its first attempt was interrupted by the gateway's daily spending cap and excluded. The complete second run and its failures are documented in the [execution log](execution-log.md). An exploratory [case audit](qualitative-audit.md) is available; independent label review and submission formatting remain.

The GLUE diagnostic set has 549 selected bidirectional source pairs after deterministic duplicate and conflicting-label checks. The raw source and generated samples remain gitignored. `prepare-conll` freezes them, `run-conll` makes bounded billable calls, and `analyze-conll` recomputes metrics without model calls. CoNLL's final template and deadline must be checked against its 2027 call when published.

The [exploratory offline comparisons](offline-enrichment.md) add fixed-peer, same-pair gap decomposition, and peer-disagreement analyses without new calls. The [blind label-review protocol](../protocols/blind-review-protocol.md) prepares a domain-balanced, outcome-blind 100-pair packet and documents the offline adjudication analysis; independent human annotations are still pending. These scripts accept explicit frozen-data paths, so raw benchmark examples and model responses remain outside Git.

The [post-hoc linguistic composition check](tag-balance.md) compares tagged and untagged GLUE pair gaps within source-domain and bidirectional-gold-pattern strata, reporting how many pairs have shared support. It is descriptive and does not replace the frozen analysis or independent label review.

独立的原生 decision 模型小规模实验。仅使用 Python 3.11+ 标准库，不依赖
`assistant-refinery`、聊天 API、旧 CLI、数据库或容器。

## 实验契约

- 原始样本分别交给三个模型独立判断，得到完整类别概率。
- 三个模型轮流作为复判者，仅参考另外两者的**第一轮**结果。
- 同时比较独立判断、概率反馈、仅类别反馈，以及无需新增调用的概率平均。
- 概率反馈与类别反馈使用同一段复判指令；只改变是否附带概率。
- 不向任何请求注入金标。专家身份匿名，顺序由种子固定随机化。
- 实验调用 `POST /decisions`，请求为 `model/state/questions`，不回退到聊天接口。
- “原生 decisions 接口”不保证底座非自回归，底座身份、概率来源与版本仍需供应方确认。

默认模型和输入价由本次实验需求提供，非公开价格核验：

| 网关模型 | 每百万输入 token |
|---|---:|
| `aliyun/decision-model` | CNY 0.30 |
| `azure/Decision-1.1` | USD 0.042 |
| `azure/gpt-6-luna-decision` | USD 0.10 |

## 本机首轮结果

60 条实例、540 次真实调用全部成功，约 5 分 13 秒；已报告输入费用约 CNY 0.077。
HaluEval 的 Luna 独立／概率／类别反馈为 76.7%／86.7%／83.3%；
但概率相对类别仅净多答对一条，区间跨零，且 NLL 变差。TREC 最强 baseline 则受反馈损害。
这是混合的探索性信号，不是显著改进结论。

- [首轮结果与验证记录](pilot-2026-12-01.md)
- [已核实论文规模与数据选择](literature-and-datasets.md)

## 快速运行

当前开发 worktree：`<worktree>`。
以下命令在该目录执行。`main` 合并需要另行确认。

```bash
python -m unittest discover -s tests -v
ruff check sparc tests
python -m sparc prepare --trec-per-class 5 --halu-sources 15 --seed 42 \
  --trec-url https://raw.githubusercontent.com/thtrieu/qclass_dl/master/data/train
python -m sparc --env-file <env-file> probe
python -m sparc --env-file <env-file> run --run-name pilot-60
python -m sparc analyze --run-dir results/pilot-60
```

`probe` 与 `run` 会产生真实付费调用；其余命令不调用模型。
新环境可参照 `.env.example` 在本地配置环境变量，凭据不得放入命令行、日志或 Git。
该机器凭据保存在仓库根目录的 `.env`（权限 600），未进入 worktree 或 Git。

无需安装依赖即可运行。构建 wheel 可用 `uv build`；无需构建或运行镜像。

## 源题隔离确认

首轮已合并 `main`；本轮开发 worktree 为
`<worktree>`，合并仍需另行确认。
下面命令在新 worktree 执行。协议在调用前冻结，见
[事前确认协议](../protocols/confirmation-protocol.md)。

```bash
python -m sparc prepare-confirmation --data-dir data/confirmation \
  --raw-file <worktree>/data/raw/halu_qa.jsonl \
  --exclude-data <worktree>/data \
  --sources 100 --seed 20261201
SPARC_MAX_CALLS=1300 SPARC_MAX_COST_CNY=2 \
  python -m sparc --env-file <env-file> run \
  --study halu-confirmation --data-dir data/confirmation --run-name confirmation-100
python -m sparc analyze --data-dir data/confirmation --run-dir results/confirmation-100
```

取样目录已经存在时拒绝覆盖。100 个新源题、200 条判断与首轮按 ID 和内容指纹双重隔离。
每条三模型独立判断 + Luna 三种复判，共 1,200 条评估；本轮不轮换复判器。
概率打乱在专家自己的预测类别内交换完整向量，排除同源题 donor；不使用金标分层。
主比较为概率反馈 vs 类别反馈，其余作为诊断；未执行的 Ali／Decision 复判不填成零准确率。

### 第二轮确认结果

200 条判断、1,202 次网络尝试全部获得有效结果，约 12 分 34 秒；已报告输入费用约 CNY 0.237。
Luna 独立／真实概率／类别／打乱概率为 87.5%／86.5%／86.0%／84.0%；三模型平均 88.0%。
事前固定的真实概率 vs 类别主比较只净多答对 1/200 条，双侧源题置换 p=1.0，
95% 聚类区间为 [-2.5, +4.0] 个百分点。首轮有利信号未获支持，不证明总体效应必然为零。
完整结果、概率零值敏感性与盲审材料见
[第二轮确认报告](confirmation-2026-12-01.md)。

## 数据与取样

### 反思 Prompt 与 State 试验

新增 `reflection-development` 与 `reflection-confirmation`：固定 Luna 为复判器，
分离旧概率反馈、只改指令、增加自身初稿与核查计划、移除专家概率、加入独立核查反馈。
核查只看原始证据，三类结果作为辅助诊断，不套用二类 gold 评分。
开发使用旧30条；新验证排除前两轮115源题，再固定60新源题/120判断。
真实论文提示依据、完整 instructions、state 示例、固定主比较及运行命令见
[反思研究协议](../protocols/reflection-protocol.md)。本版在调用前冻结，不预先声称改善。

新120条独立验证中，旧概率／只改指令／State／类别消融／核查反思分别为
85.00%／85.83%／83.33%／85.83%／85.00%；State主比较为-1.67个百分点，p=0.7266。
没有获得准确率增益确认。完整结果、零概率敏感性、限流恢复和费用见
[新源题验证报告](reflection-confirmation-2026-12-02.md)，
[旧样本开发报告](reflection-development-2026-12-01.md)。

- TREC 训练池，按六大类各抽 5 条，共 30 条，种子 42；作为分类接口的辅助 sanity check。
- 本机官方 TREC 下载地址连接失败，显式使用 `thtrieu/qclass_dl` 的原格式镜像；
  实际 URL 与内容哈希写入 manifest，不声称镜像经过官方逐字校验。
- HaluEval 官方 QA 池随机抽 15 个源题，每题保留正确和幻觉答案，共 30 条。
- 共 60 条判断实例、45 个源题组；每样本九次评估，预计 540 次调用，不含重试。
- HaluEval 负例为生成数据，继承原标签；不将其视为新人工事实标注。
- 这是开发 pilot，不是独立确认集。后续测试必须排除当前源题，不能用本轮结果选法后
  再在同一批样本上声称盲测改进。
- 来源 URL、源文件与子集 SHA256、样本 ID、种子写入 `data/manifest.json`。
- 数据只保留本地，不入库；再次公开源文本前核对上游许可证。

已核实 [JEV 项目页](https://yubol-bobo.github.io/jev-as-a-judge/) 的更新稿使用
3,000 条 HaluEval 判断；本次只抽 QA 数据池，不复刻论文的完整取样与提示配置。
该论文还报告原 240 条 HaluEval 审核子集中 28 条标签更改会逆转 Brier 排名，
因此继承标签的 pilot 只用于探索，后续需人工审核。

参考：[TREC](https://huggingface.co/datasets/CogComp/trec)、
[HaluEval](https://github.com/RUCAIBox/HaluEval)、
[JEV-as-a-Judge](https://arxiv.org/abs/2609.26550)、
[概率一致性研究](https://arxiv.org/abs/2609.33971)、
[System1-Arena](https://arxiv.org/abs/2610.21244)。后两篇本次网络无法重读原文，
不将其具体数据规模或新颖性结论作为已核实依据。

## 限额、失败和清理

- 默认全局 2 RPS、2 个 worker、每次请求 30 秒、最多 2 次尝试。
- 默认单次 run 最多 600 次网络尝试、预留输入预算 CNY 5，汇率假设 USD/CNY 7.2。
- 预算按请求 UTF-8 字节估计输入量，不是实际账单上限，不覆盖隐藏或额外收费。
- 只重试传输错误与 HTTP 408/429/5xx；401/403 不重试并取消剩余任务。
- API 重定向被拒绝，避免 Authorization 被转发到其他地址。
- 概率必须有限、位于 [0,1]、类别集合一致且概率和在 1±0.01；不从文字猜测概率。
- 数据下载最多三次尝试；完整下载后原子写入，不缓存部分响应。
- Ctrl-C 取消排队任务；在有限请求超时内清理 worker，并保留已完成记录与中断报告。
- 重新运行请使用新 run 名称；完全一致的请求复用 `.cache/`，报告明确标记缓存命中。
- 源码版本、dirty 状态与源码 SHA256 记录于结果 metadata，缓存不是服务端稳定性的证据。

运行产物：`results/<run>/requests.jsonl`、`metadata.json`、`metrics.json`、`report.md`。
逐次请求只含公开样本和匿名参考判断，不含 Authorization；缓存也不含密钥。
失败不从主准确率分母移除；有效概率单独计算 Brier、NLL、十箱 ECE。
HaluEval 两个答案按源题聚类做配对 bootstrap，不将重复问题当独立样本。

## 日志

统一格式为 `[RFC3339Nano 时间] [LEVEL] [仓库相对位置] English message {JSON 属性}`。
同一文本输出 stdout 与 `logs/sparc.log`，文件不含颜色，敏感字段与凭据脱敏。
`LOG_MAX_BYTES`、`LOG_MAX_DAYS`、`LOG_MAX_BACKUPS` 控制大小／日期轮转及 `.gz` 留存。
`LOG_FORMAT=json` 输出整条 JSON，行前缀在 `msg`；`LOG_COLOR=auto/always/never` 只影响 stdout。

## 验证边界

### 过度自信机制探索

新增离线 `diagnose`，报告高置信错误、零金标概率、类别未变但错误置信上升、
专家正确性分层及配对proper-score区间；不把不同运行或重复开发样本混为独立证据。
新增 `confidence-mechanism` Pilot，在旧/State两种格式下只变两专家概率强弱，
固定类别、顺序、自身初稿和指令，检验Brier及高置信错误交互。
方法、样本、预算和解释边界见 [机制探索协议](../protocols/overconfidence-protocol.md)。
已完成 [已有数据诊断](overconfidence-offline-2026-12-02.md) 与
[受控概率强弱Pilot](confidence-mechanism-2026-12-02.md)：State下Soft有候选优势，
但固定主交互区间跨零、六个反馈条件高置信错误数均为2，不构成机制或论文确认结论。
已准备150判断的 [双人盲审材料说明](blind-grounding-review-guide.md)，尚无人类标注结果。
下一轮新增ANLI三分类蕴含与不重叠TREC样本，分离Legacy、Prompt-only和State的概率强弱处理；
数据、固定比较和调用预算见 [跨任务开发Pilot协议](../protocols/cross-task-confidence-protocol.md)。
已完成 [新跨任务Pilot](cross-task-confidence-2026-12-02.md)：弱概率优势未复现，
准确率与高置信风险继续不同向，简单概率平均是强对照；1条契约失败保留且未补调。
新增 [完整流水线重复验证的离线规划](../protocols/repeated-pipeline-planning-2026-12-02.md)：
重新评估复判对简单平均的效应、样本需求与预算，准备ANLI R3/test及TREC新候选各120题。
[两次完整重复的研究协议](../protocols/repeated-pipeline-proposal.md)已获批准，新增
`prepare-repeated`、`run-repeated`、`analyze-repeated`及严格零调用`replay-repeated`入口。
两轮共享总预算、缓存分namespace，统计按源题聚类；调用后结果另行记录，
实现和候选准备不等于新假设已验证。非空缓存拒绝在线重跑，不提供自动续跑或失败补调。

单元及 mock 集成测试覆盖成功、401/403、超时、重试、取消、配置缺失、契约错误、
重定向拒绝、数据完整性、金标隔离、实验比较、报告与无调用缓存重放。
这是本地实验 CLI，无生产门户、浏览器、数据库迁移或部署镜像。
结果不能单独支持“更高质量通用推理”“统计显著提升”或“首创”的论文结论。
