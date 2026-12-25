# 跨任务概率强弱与反思消融：开发 Pilot 协议

制定日期2026-12-02，真实模型调用前冻结。本轮延续概率反馈与结构化反思的机制探索，
不以新的小开发集替代上一轮失败的主比较，也不把开发Pilot改称有统计功效的独立确认。
此前HaluEval的150判断双人盲审仍待人类标注；不会用LLM补标或自动修正原gold。

## 数据与任务契约

固定seed为20261202。使用两个任务，各18判断，合计36个独立源文本：

- **ANLI R3/dev**：官方池1,200条，按entailment/neutral/contradiction各取6条。
  使用官方原始zip及2022年发布的verifier labels，逐条要求至少两位验证者匹配原标签。
  此规则来自官方开发/测试集的验证契约，不是在模型结果可见后过滤困难样本。
  按规范化前提文本去重，每个前提仅取一个假设，避免同一前提冒充独立源题。
- **TREC六分类**：复用之前已记录SHA的5,452行训练池镜像，每类取3条。
  按规范化问题文本排除之前观察过的全部30个TREC样本，使用内容hash而非可能变化的行号
  识别新问题；任何重复源文本使准备失败，不根据预测结果重采样。

子集SHA256固定为
`ce77ed5498b486ea91598e906c420ede06bce3028fff5b6f371f4e60dfebb89a`。
manifest目的为`cross_task_mechanism_exploration`，保留三个原始文件的SHA及排除子集SHA。
这是新开发样本；公开旧benchmark可能出现在不透明模型训练数据中，不能声称训练污染已排除。

ANLI官方来源：

- 数据与原论文说明：https://github.com/facebookresearch/anli
- 原始数据：https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip
- 验证标签说明：https://github.com/facebookresearch/anli/blob/main/mds/verifier_labels.md
- 原论文：https://arxiv.org/abs/1910.14599

官方README示例写premise，但实际v1.0 zip字段为context；读取原始context并映射为请求premise，
不能依据README虚构字段。下载后出现的这一契约错误已用真实字段fixture红绿测试修正，
在任何模型调用前完成。原始uid、gold、model_label、writer reason、genre、tag及验证者标签
均不进入请求；请求只包含前提和假设。TREC只输入问题，不输入来源标签或行号。

ANLI任务区分“缺少支持”与“明确矛盾”，而非强制把两者都视为unsupported。
官方人类验证降低了原合成负例的标签风险，但不等于本项目已完成独立人工盲审，也不保证零噪声。
不根据当前模型输出删除或重新标注任一条。

## 模型角色与消融

Ali及Decision-1.1固定为两专家，Luna唯一复判。每个样本先调用三个独立初判，
再按冻结seed交错11个复判条件：

| 格式 | 原始专家概率 | Soft | Sharp | 仅专家类别 |
|---|---|---|---|---|
| Legacy | probability_feedback | soft_legacy | sharp_legacy | label_feedback |
| Prompt-only | reflection_prompt | soft_prompt | sharp_prompt | 本轮未做 |
| State | reflection_state | soft_state | sharp_state | reflection_labels |

Prompt-only与State使用完全相同的任务专用反思instructions；State再附上自身初稿、
核查计划和schema版本。TREC指令核查所问信息类型；ANLI核查前提蕴含、否定与缺少支持，
不误用HaluEval的事实支持二分类措辞。原HaluEval提示保持逐字节兼容。

Soft为`0.75/K+0.25*p`，Sharp为`p²/Σp²`，先归一化有效原始概率。
同格式只改变两专家概率，专家类别、排序、匿名身份与自身初稿固定。
处理名和处理参数不输入模型。不变换模型最终输出，不宣称这是学习式校准。
不同类别数K对应不同Soft上界，因此不直接池化两个任务的干预效应。

本轮每个样本14条记录，总计504个预期请求；新缓存从空目录开始，所有对照也在本轮调用。
没有响应重复采样，模型随机性仍可能制造单次差异。缓存重放不算重复响应实验。
简单专家/三模型概率平均同时离线计算，不消耗额外调用。

## 固定描述量

按任务分别报告主描述量：
`Brier interaction = (Sharp−Soft)_State−(Sharp−Soft)_Legacy`。
完整有效配对覆盖、源文本数及2,000次源文本聚类bootstrap区间均报告；不跨任务池化。
18源文本每任务只适合机制探索，不满足论文效应量精度或统计功效保证。

固定次要量：Prompt−Legacy及State−Prompt的Sharp−Soft交互，
各格式Sharp−Soft的Brier与高置信错误差；同时报告Accuracy、Brier、NLL三档下限、
高置信错误数、零金标概率、配对纠错/损害与仍错增信。
高置信阈值固定为所选类别概率≥0.9，分母为全部样本。
两专家正确性分层只用于事后诊断，不作为需要gold的部署路由。
类别反馈和简单平均是必要参照，不因为最佳条件有利就删去它们。

两个任务与多个次要诊断不作确认性显著声明；有利的次要区间不能替代原主比较。
准确率、Brier、NLL或尾部风险方向不一致时保留全部结果，不选最有利指标作为结论。
“反思”指可观察的结构化输入，不声称观察到了模型内部推理过程。

## 预算、失败与验收

正式运行1 RPS、2 worker、每次30秒超时、最多2次尝试，
上限600次网络尝试、CNY1输入预留预算。预算不是实际账单承诺，不含未知额外计费。
不用新增独立probe；原生API与概率契约由先前探测及本轮首批初判验证。
只按HTTP/传输错误重试，不能因答案不利重调；401/403立即中止。
若预算或失败中止，保留中断报告及首次有效缓存，不把部分运行包装成完整效果验证。

真实调用前要求单元/mock集成、Ruff、编译、wheel/sdist构建及旧指标兼容重算通过，
提交冻结代码和协议，记录运行commit、源码SHA、数据SHA及原始请求/返回。
完成后逐条核查非处理字段、匿名顺序、自身初稿、金标隔离及首次有效响应缓存。
指向不可用本地端口重放，要求504缓存命中、0网络尝试和指标字节一致，
另在副本离线重算，保留分层、异常日志和输入费用记录。

```bash
python -m sparc prepare-cross-task \
  --trec-file ../probability-feedback-pilot/data/raw/trec_ba4f9cfa62bdb594edf6d8659a692055f9008e1584c41adcb2770a781a00b59a.label \
  --exclude-data ../probability-feedback-pilot/data
SPARC_MAX_RPS=1 SPARC_WORKERS=2 SPARC_MAX_CALLS=600 \
  SPARC_MAX_COST_CNY=1 python -m sparc --env-file ../../.env \
  run --study cross-task-confidence --data-dir data/cross-task-confidence \
  --run-name cross-task-confidence-v1
```

原始数据、缓存、日志与制品只留本地；凭证来自已有600权限.env，不输出、不提交。
本轮仅本地PythonCLI和外部原生代理，不构建/启动镜像，不部署门户或数据库，
无浏览器与普通用户/管理员UI身份；权限失败、超时、取消、缺失配置由mock覆盖。
真实部署URL无，不声称生产部署已验证。所有分支保留，最终rebase后等用户确认再合并。
