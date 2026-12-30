# Sim 实验执行与复验

[项目规则](../../AGENTS.md) · [Agent 技能](../../.agents/skills/sim-experiment/SKILL.md) · [V1.0 工作流验收](../../reports/v1.0/V10_workflow.md) · [冻结协议](../v1.0/PROTOCOL.md)

## 日常操作

在独立项目根目录使用 Linux、Python 3.11 以上和原科学计算环境。A10 的独立副本已部署。V1.0 有完整授权缓存时，以下命令只复算历史记录，训练与控制执行的新增预算均为零。

```bash
bash run.sh sim v1.0 --status
bash run.sh sim v1.0
bash experiments/v1.0/run10.sh
```

第三行是等价入口，可在新会话接续。无需依次运行三条。保留 V1.0 的显式阶段参数，供维护旧协议和单元测试。显式 train、run 不经过统一验收，不能作为日常启动或修复命令。完整验收需使用统一入口。

新目标可先执行下行。它只从既有报告与已验收交接提取证据，写入私有 proposals，不启动实验。

```bash
bash run.sh sim v1.1 --goal '固定低层控制器，检验视觉目标能否改善跟踪'
```

Agent 阅读草案与原报告，提出能被数据推翻的假设，写好对照、停止条件和单元预算。确认在既有授权范围内后，Agent 自行编写适配器并执行。新版本没有注册协议时不会误跑旧版。入口只加载仓库中已审查的 Python 实验代码，不执行目标文字或传入命令。

## 架构与边界

1. [sim.py](../../tools/sim.py) 校验版本、历史报告、科研问题、证据层级、输入输出与预算，记录解释器和依赖版本。限制无优化执行、低优先级单线程 CPU、关闭 GPU。检查器目录用环境变量 SIM_SKILLS 指定，默认在独立项目的 `.sim-work/skills`。私下按原目录结构放入 research-replay/scripts/research_check.py、deliverable-check/scripts/content_check.py 和 workflow-recheck/scripts 下的 gate.py、ops_check.py。缺检查器会阻断验收。
2. [runner.py](runner.py) 把方案、命令、依赖、脚本及环境指纹写入 plan.json。每个任务以系统锁互斥，持久化预算、已验收单元、命令回执、心跳和事件。每个带成本的训练或执行单元启动前扣账。新的 prospective 实验先核对所有外部输入，且工作目录内的输入须来自已登记的前序产物。已扣账单元没有完整证据时保留现场。
3. [V1.0 适配器](../v1.0/flow.py) 锁定 145 项授权输入，使用独立副本，调用原有 freeze、测试、verify、report 模块。与 18 条历史试跑记录比较时只排除不具确定性的回调计时。原训练、执行源码、统计方法、权重和报告均不做替换。
4. [science10.py](science10.py) 用发行索引、元数据、拆分清单和冻结缓存复建分区、时间和指标。逐拍计算分别针对示范、名义指令和本方法无扰动轨迹。独立比较 99 个配对差和区间。对特征构造做未来信息干预，对执行做时钟与扰动因果检查。
5. [acceptance.py](acceptance.py) 用冻结 ID 和真实分片生成验证清单，调用三个个人技能。通用检查器的混合分支均值不用于科研判定。版本专用程序核对损失、主表、附表、正文数值与 SVG 几何，检查器、规则和证据均保留指纹。完整复核时同时查所引用的间接证据。
6. 结题分别写科研判断、下一步与执行状态。ops_check 只在逐步验过哈希的阶段数达到总数后通过。普通入口自动产生 [私有发布回执](../../tools/evidence.py)，[发布检查](../../tools/publication.py) 核验暂存树中的受检代码与报告。实际提交由 Agent 按既有授权统一完成，脚本不会把试验机材料直接推到 GitHub。

## 接入新版本

在 `experiments/vX.Y` 增加 PROTOCOL.md、workflow.json、flow.py 和专项测试。使用 [V1.0 计划](../v1.0/workflow.json) 理解字段，使用 [合成新版本](test_workflow.py) 查看新实验的最小数据接口。该夹具不代表任何真实任务成绩。

- 计划必须有唯一 run_id、version、mode、budget、goal、history、protocol、population、baseline、hypotheses、criteria、metrics、level、next。新研究使用 prospective。每一成本单位在协议中明确定义。每个假设的 rules 项指定固定 groups、比较方向 lt 或 gt 和 threshold，所有组都满足才判支持。选择置信上界作统计量时须在协议中预先说明。证据层级支持 offline、independent_mujoco 和 official_sim。真机执行无自动路由。
- flow.py 提供 `stages(work)`，返回按依赖排序的声明。每项显式指定 name、cmd 参数数组、inputs 和 outputs。输入含当前版本的脚本、配置、协议和所用数据。输出必须在 work 内，路径唯一，不跨单元复用。首项 preflight 每次重验资源、版本、隔离、因果性和可恢复性。pilot 在正式执行前验证一小批数据并冻结规则。试跑如需新增训练，必须在总预算中预留并声明带成本单元。每个任务、种子或分片的正式训练与执行分别声明 train、rollout，正整数 cost 合计必须等于预算。之后依次 verify、science、report。最后的 gate 与 close 由入口添加。
- pilot 生成 cohort.json，含完整 experiment 和 documents。前者含 run_id、input、input_sha256、expected_ids、results、shards、min_score、max_score，后者含文件和内容规则。输入由 pilot 登记。verify 登记结果与实际分片清单，重算计划指定的指标并校验基线。文件路径用绝对路径，分片清单内部相对清单自身。report 必须生成相同规则的 checks.json，并将每个成品放在 work/publish/reports/vX.Y 下，声明为输出。不得从结果倒推 ID。版本专有图表、单位、数值与结论检查必须随该版报告生成器和测试交付。
- science 生成 science.json，含 level、metrics、score_sha256、statistics 和 decisions。每个假设保留完整分组统计值与布尔判断。入口再按冻结方向与阈值复核。报告必须说明分母、假设状态、负面案例和仍由规则承担的动作。独立 MuJoCo 版分别登记 demonstration_mm、command_mm 和 recovery_mm。
- 通用引擎保护执行合同，版本方法仍需独立科研审查。新的模拟器、任务评分或非毫米指标须由 Agent 先补专用验证与失败用例。无论何种层级均不允许自动接入实体设备。此入口不提供隔离任意不可信 Python 的系统沙箱。

## 中断和故障

私有目录为 `.sim-work/runs/<run_id>`。先读 state.json 的 status、pending、spent 和 remaining，再查 events.jsonl、heartbeat.json、progress.json 与 .runner 中对应的 command.log 和 receipt.json。退出 75 表示已有执行者。断开前端后运行中的监督进程可继续，终端重连后用原命令读取或接续。心跳只表示检查过进程，stalled 告警不代表计算已完成，不会终止其他任务。

同一输入同一失败两次即阻断。若配置 fallback_cmd，限无成本派生阶段且所有输出必须预先固定摘要，最多尝试一次。改动标准或更换运行 ID 来规避预算均禁止。可信原件损坏、扣账后无回执、同源划分无法核实或新资源需求超出授权时保留证据，不能静默重跑。修复须保留被替换文件，复验原失败和邻近用例。

日常检查包括状态文件、decision.json、handoff.md、gate-evidence.json 和 ops.json。旧实验升级时使用全新 qa_ 名称做隔离演练。演练只断开自己创建的前端。运行重复启动用例前先确认没有同名目录。

```bash
python -B -m unittest experiments.test_layout
python -B -m unittest discover -s experiments/shared
nice -n 15 ionice -c 3 python -B experiments/shared/faults.py qa_rehearsal
```

公开副本不含原始记录、私有技能实现或发布回执。发布前由 Agent 仅取回受检文档、代码和私有校验凭证。日常回滚必须快进提交反向补丁，保留历史与所有运行证据。
