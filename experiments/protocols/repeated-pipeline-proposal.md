# 完整流水线重复验证：获批执行协议 v1

## 状态与意图

**用户已明确同意完成实现及真实调用；这是本地调用前冻结协议，不是外部预注册。**
本协议草案形成于查看旧开发结果之后、查看新候选集模型结果之前。
研究问题：原概率反馈和结构化反思相对简单专家概率平均，
在不同任务中何时改善准确率、何时损害概率质量或增加高置信错误？

不继续扫描Soft/Sharp温度、不挑提示、不切换模型角色，不因新结果不利扩大或替换样本。
不是内部思维机制观测，不预设方法优胜，不承诺投稿录用。
新样本检验与响应随机性审计是本轮目标；小效应、细分层或新路由方法的证据另行设计。

## 样本冻结

候选240源题，seed `2026120202`；SHA256为
`7efe813450decc6a1984886ab7bf63755f7ca18ff6282233df5a0caaa382eac9`。
ANLI R3/test三类各40题，TREC train六类各20题，各120个不同源文本。
旧候选保留于前一worktree的 `data/repeated-pipeline-candidate/`；正式数据导出到
`data/repeated-pipeline/`，已核对相同样本字节，单独冻结purpose和完整manifest，不改写旧实验。

排除全部旧ANLI前提及旧TREC问题，规范化为合并空白、casefold后SHA256。
ANLI按uid排序，先按前提去重，再按参考类别用固定Random(seed)洗牌抽40题。
TREC使用现有trec_samples对排除文本后的池抽各20题，最终合并后按相同seed洗牌。
不得按模型输出、预测一致性或是否容易决定取舍。

ANLI官方archive SHA256：
`e5c058f2bb4e6190b0651badca2c590e45db95248f8b28cde674615ee40820bf`；
verifier SHA256：`6d1c595d4a2860c158aac1e6b5b116355c13eeeb96de6af05675097a3aa2a9eb`。
TREC原始文件SHA256：`b7652be4e486270e678c7062de5667c640508e7171ffaa11a17eabd9578995b3`。
输入仍只有ANLI前提/假设或TREC问题；uid、gold、writer reason、verifier、池标签不输入。
官方人类标签不能取代本项目独立盲审；不假称人工审核已经完成。

## 模型与固定方法

两专家固定为Ali `aliyun/decision-model`、Decision-1.1 `azure/Decision-1.1`；
唯一复判模型为Luna `azure/gpt-6-luna-decision`。
沿用原生 `/decisions` 契约，不改为chat，不输入密钥或真实模型名称作为参考身份。

每个源题每个replicate执行：

1. 三模型各一次新独立初判，分别保留完整类别概率和choice。
2. Luna `probability_feedback`：两专家原概率，沿用当前Legacy指令。
3. Luna `reflection_state`：相同两专家概率，加该replicate的Luna自身初稿和固定核查计划。
4. Luna `reflection_labels`：相同State格式、指令、自身初稿和专家choice，只去掉专家概率字段。
5. 离线计算两专家等权概率平均，不添加第三个专家、不根据结果学习权重。

复判使用现有任务专用提示字节。匿名专家顺序由seed和sample/model确定，
同一样本跨方法及跨replicate不变。每个replicate的方法排程按冻结seed交错，
交错两任务和replicate，尽量避免一整轮先跑完造成系统性时间漂移。
排程随机性不进入请求正文。

不加入Prompt-only，故State−Legacy只能解释为结构化输入包的总体差异，
不能拆成某句指令、自身初稿或核查计划的独立作用。
State概率−State类别比较专家数字概率字段的加入，不是等token或内部机制证明。

## 真实重复的定义

每题2次**完整流水线**重复：两专家和Luna初判均重新调用，复判使用本轮自己的初判。
估计量是同一源题在完整流水线重新运行时的平均表现，不是固定专家输出下的复判随机性。
不能从此设计单独估计专家与复判模型各自的随机方差。

replicate编号只进入本地记录和缓存namespace；禁止把随机nonce、replicate文本或新seed提示
放进state/instructions来强行制造不同响应。同题初判请求跨replicate字节及请求hash应一致，
但两个namespace都必须为空且各产生真实网络请求；复判输入可因本轮初判不同而变化。
若平台本身返回确定性或缓存响应，仍保留结果，不能将不同request ID当独立采样保证。

记录请求字节hash、响应hash、request ID、服务端回报model、观察时间、源码与数据版本、
replicate、cache namespace、重试次数和用量；没有服务端版本字段时明确记录未知。
诊断相同初判payload的选择翻转率、概率距离及字节完全一致率，
以及各方法完整流水线跨replicate的表现差异，不宣称可观察模型内部随机种子。

## 主比较与统计单位

每任务一个固定主比较：**原概率复判的Brier减去两专家等权平均的Brier**。
正值为复判更差，双侧问题，不根据结果临时改成单侧或换指标。
两任务分别报告，不跨任务池化成一个总体数字。

对所有符合既有概率契约的输出，评分时除以各自概率和；原始概率另存，
不改请求输入、不重选模型choice。平均先归一化两专家概率，再等权平均；
平均的choice取最大概率，平局依固定options顺序。
除主评分外重算未归一化旧口径敏感性，旧报告和旧指标保持逐字节兼容。

对源题i和replicate r，`d_ir = Brier(feedback_ir) − Brier(average_ir)`；
完整两次有效源题先取 `d_i=(d_i1+d_i2)/2`，再按源题、类别平衡目标求平均。
不是先平均跨replicate概率再算Brier；后者是另一种测试时集成，本轮不作为主量。

主区间固定20,000次按类别分层的源题配对bootstrap，同一源题两次replicate一起抽取。
各类别内有放回抽等量完整源题，类别均值再以1/K等权汇总；随机seed冻结于实现metadata。
每任务使用97.5%双侧百分位区间，按两任务Bonferroni设置报告家族比较；
bootstrap覆盖是近似，不把它写成有限样本精确错误率保证。不新增事后主检验。

Accuracy失败计未答对，分母为每任务120×2个计划响应，再按120个源题聚类报告。
Brier主比较明确报告两次完整有效的源题数、类别覆盖及丢失比例；
若某类无完整配对，平衡主量未定义，不能默默丢类。
同时用每个缺失replicate差值的可能范围[−2,+2]计算全部计划源题的最坏缺失界。
不把complete-case区间伪装成完整流水线无条件结论，不用有利补调缩小缺失界。

## 固定次要量与解释边界

- 各初判、简单平均和三个复判：Accuracy、Brier、NLL三档概率下限、十箱ECE、
  有效覆盖、高置信错误数/全部计划响应、零gold概率、输入费用与时延。
- 同一State的概率−类别差、State−Legacy差、各复判相对平均与Luna初判的配对差；
  报告纠错、损害、仍错增信，均为次要探索，不取代主比较。
- 无gold可观测分层固定为专家choice一致/不一致、平均所选类别概率≥0.9/低于0.9；
  分层小样本报告数量与不确定性，不训练或挑最有利门槛。
- 专家共同错误分层只能用于gold可见的事后诊断，不能部署为无gold路由。
- 高置信阈值固定为模型choice对应归一化概率≥0.9；失败不是已知的零风险，
  另报缺失响应风险上下界。重复“任一次高置信错”的源题风险和单次平均风险分开。
- 精确二项上界只适用于源题级二元量并注明独立同分布假设，不能把两次响应当独立题。
- 不论方向如何都保留完整表；公开数据、平衡先验、服务端变化和标签噪声均作为限制。

## 预算、失败与可执行验收

预期2,880记录；1 RPS、2 worker、30秒超时、最多2次尝试；
全局网络尝试上限6,000、UTF-8输入预留上限CNY6，USD/CNY假设7.2。
预算覆盖两次replicate共同的client，不是每次独立获得一份上限。
只对传输失败及408/429/5xx重试；401/403取消余下任务。
契约错误不补调；上游初判失败时保留对应未能复判的记录，不使用另一replicate填充。
保留中断记录；重启必须明确是首次有效响应续跑，不算新的独立重复。

新契约失败的响应证据需本地限长、限制权限、脱敏保存并记原始hash，
不输出敏感正文、不提交。以前唯一契约失败缺失原文的事实保持原样，不伪造补证。
正式运行前的验收至少包括：

- 成功：240源题、两replicate身份唯一、正确专家/初稿依赖、2,880记录规划。
- 重复：跨replicate同题初判payload相同但分别调用，namespace隔离，内部旧缓存不串用。
- 无泄漏：gold/uid/verifier/处理名/replicate不在请求；同State唯一专家概率字段差异。
- 权限/配置/故障：401/403中止、缺配置拒绝、超时/重试/取消、总预算不被replicate重置、
  非法响应保留、上游失败缺失记录、现有全部mock与旧指标兼容。
- 统计：人工构造重复数据能检出错误的响应级bootstrap、先平均概率的错误Brier、
  缺失覆盖、平局策略、类别平衡与[−2,+2]缺失界。
- 制品：单元/mock集成、Ruff、compileall、wheel/sdist构建、独立wheel验收、凭证扫描。
- 复现：新增严格离线重放从成功缓存及失败记录重建，缺失即拒绝，0网络尝试，
  与原分析指标字节一致；不能靠普通run为缺失失败缓存重新请求。

验收后提交冻结实现与协议，记录commit、源码及正式数据SHA，再开始调用。
运行结束后离线重算、审核字段、扫描凭证、保存中文结果提交；
在独立worktree验证，最终rebase main后等用户明确批准合并，不自动推送。
不构建/启动镜像，无部署URL，不涉及浏览器/数据库/普通用户和管理员门户。
结论限于本地实验；真实部署未验证，不作上线或论文已确认承诺。

## 投入选择

推荐240源题×2完整重复，约50–60分钟正常运行；输入费用粗略外推约CNY0.91，
输入字节预留约CNY2.53，上限CNY6不是实际账单上限。
替代方案为240源题×1，约24–30分钟、1,440记录，但缺少重复波动证据；
更大充分功效版本需依新的方差评估再独立设计，不能边看新结果边加样本。

用户对实施与调用已明确授权；本地执行契约仅展开本文同一范围，软件计划不跟踪入库。
固定模型、数据、处理、主比较和总预算不变；实现与验收冻结提交后启动一次真实实验。

## 本地执行与复现接口

```bash
python -m sparc prepare-repeated \
  --anli-archive ../cross-task-confidence/data/raw/anli_v1.0.zip \
  --verifier-labels ../cross-task-confidence/data/raw/anli_verifiers.jsonl \
  --trec-file ../probability-feedback-pilot/data/raw/trec_ba4f9cfa62bdb594edf6d8659a692055f9008e1584c41adcb2770a781a00b59a.label \
  --exclude-data ../probability-feedback-pilot/data \
  --exclude-data ../cross-task-confidence/data/cross-task-confidence
SPARC_MAX_RPS=1 SPARC_WORKERS=2 SPARC_TIMEOUT=30 \
  SPARC_MAX_ATTEMPTS=2 SPARC_MAX_CALLS=6000 SPARC_MAX_COST_CNY=6 \
  python -m sparc --env-file ../../.env run-repeated \
  --data-dir data/repeated-pipeline --run-name repeated-pipeline-v1
python -m sparc analyze-repeated --data-dir data/repeated-pipeline \
  --run-dir results/repeated-pipeline-v1
python -m sparc replay-repeated --data-dir data/repeated-pipeline \
  --run-dir results/repeated-pipeline-v1 --output-dir results/repeated-pipeline-replay-v1
```

prepare只读本地原始文件，不下载新数据；输出已存在则拒绝覆盖。
run-repeated默认采用获批限额，环境配置不能突破1 RPS/2 worker/30秒/2尝试/6000尝试/CNY6。
缓存路径为 `.cache/repeated-pipeline/<run-name>/replicate-1|replicate-2/`，两个namespace均为空起步。
本版不提供在线续跑入口，非空缓存直接拒绝；不得重新启动普通run把旧缓存当新的重复。
中断可用analyze-repeated离线重算，严格replay只接受完整且记录/cache证据吻合的运行。
replay不加载模型客户端，无任何网络降级；有契约失败时从首次失败缓存保留原错误，
上游失效造成的复判缺失按原依赖重建，不声称每条记录都是一次有效网络响应。
主bootstrap使用20000次，次要比较使用2000次95%探索区间；两次重复固定，不提供提示nonce。

## 调用前验收记录

95项单元/mock集成测试通过，包含401/403、取消、总尝试与费用上限、缺配置、
失败缓存、限长脱敏响应证据与权限、源题聚类反例及严格重放；16份历史完整运行指标字节一致。
`ruff check sparc tests`、新增文件与源码format检查、compileall、wheel/sdist构建通过。
独立wheel安装确认全部源码字节一致、四个新入口可用、缺配置拒绝且不联网；凭证扫描通过。

执行源码SHA256：`5f6243dd029424e0c1f1984a3fd5636c727b7d158016984c42f8ef973ec6d279`。
wheel SHA256：`2bd490b351734403594054da742e067640fa9b4772dd14dcbc49f17d722d48c2`；
sdist SHA256：`e38323b14da9325167b53ba375a882f4cddf587a72271ecf32bf7a3959cda67e`。
以上制品对应同一运行源码；本节只追加研究验收记录，不改变请求或统计。
制品、日志、数据和本地执行计划均不提交，真实调用前提交冻结代码与本文。
测试身份为本地mock与隔离缺配置CLI；真实代理身份仅将在获准实验中使用。
无镜像构建、UI、数据库、部署URL；本地验证通过，部署后未验证。
