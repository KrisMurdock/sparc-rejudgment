# 反思验证：限流中断与恢复记录

日期：2026-12-02。此记录在恢复的新批量调用前提交，是研究执行偏差记录。

## 中断事实

`reflection-confirmation-v1` 于2026-12-01 22:11开始，22:17结束。
共623次网络尝试、360条初判记录：98条有效，262条HTTP 429错误。
错误率超过事前阈值，程序在baseline之后中止；没有进行该新集合的audit或复判。
原始请求、错误日志、metadata和不完整报告均保留，不删除失败样本或换数据集。
这份不完整报告不能用来判断主比较或反思效果。

## 恢复与唯一执行变更

2026-12-02 09:06，以0.25 RPS、单worker、每次最多1次尝试，分别探测三个模型；
三次原生decisions调用全部成功，说明接口当前可调用，但不证明429的具体原因。
未获得供应方限流说明，不能确定是日配额、共享限流还是临时服务容量限制。

恢复运行名称固定为 `reflection-confirmation-recovery-v1`：

- 样本、seed、全部提示与state结构、主比较、统计方法均不变。
- 降低到全局1 RPS、1 worker；仍是30秒超时、最多2次尝试。
- 每轮最多1,100次网络尝试，预留输入预算CNY 3；预计复用98条成功缓存，新增982次调用。
- 保留旧缓存，不重复收费调用已成功的同一请求；缓存命中不能当独立重复实验。
- 不读取不完整新集的准确率选模型或调提示，不按效果提前停止。
- 恢复后重新做完整结果、反馈溯源、离线重算与不可用端口缓存重放验证。

```bash
SPARC_MAX_RPS=1 SPARC_WORKERS=1 SPARC_MAX_CALLS=1100 \
  SPARC_MAX_COST_CNY=3 python -m sparc --env-file ../../.env \
  run --study reflection-confirmation --data-dir data/reflection-confirmation \
  --run-name reflection-confirmation-recovery-v1
```

## 解释边界

该验证跨两个日期：98条初判来自12月1日，其余调用来自12月2日。
模型别名可能更新，无法保证底座修订或服务端随机状态不变。
五种复判仍使用固定种子交错调度，并共享同一组初判，减轻复判主比较的时间顺序混淆；
但不能消除跨日变化，因此baseline对复判的差异尤其需要谨慎解释。
所有HTTP失败尝试及恢复探测都另行记录；usage仅覆盖已成功返回的输入token，
输出、隐藏费用或失败请求费用未知，报告输入价估算不是总账单。

## 第二次恢复：保留核查失败，不伪造诊断

第一次恢复完成全部360条baseline及120条audit记录，但其中
`halu:qa:3326:supported`的audit在一次500之后重试仍返回408。
程序按协议在核查阶段结束后中止，没有进行任何新集合复判。
479条有效记录保留缓存；失败请求仍保留在原记录中，不改写成成功。

第二次恢复名称为`reflection-confirmation-recovery-v2`，预计复用479条缓存，
只补1条缺失核查及600条复判，共601个新请求，不含重试。
保持1 RPS全局限速，worker恢复为原试验使用的2个，以在不提升请求速率上限的情况下
重叠服务端延迟；30秒超时、每请求2次尝试、700网络尝试上限、CNY3输入预留预算。
全套样本、提示、种子、主比较和评分不变，使用每个请求的首次有效返回，
绝不因类别或概率不利而重新调用。此前失败运行全部保留。

```bash
SPARC_MAX_RPS=1 SPARC_WORKERS=2 SPARC_MAX_CALLS=700 \
  SPARC_MAX_COST_CNY=3 python -m sparc --env-file ../../.env \
  run --study reflection-confirmation --data-dir data/reflection-confirmation \
  --run-name reflection-confirmation-recovery-v2
```
