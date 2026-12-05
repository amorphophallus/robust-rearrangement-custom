# Reviewer 1

## Review setup

- **Input scope** 2026-09-20 冻结包中的完整 `main.tex`、由该源文件新编译的 21 页 `main.pdf`、对应页面渲染及参考文献。本文题为 *What Should a VLM Tell an Action Expert? Comparing Conditioning Interfaces for Long-Horizon Furniture Assembly*。
- **Assessment boundary** 本报告仅依据冻结稿件及共同审稿准则形成，未读取实现代码、原始实验日志、作者规划、其他审稿报告或外部文献。页码均指新编译 PDF。
- **Emphasis** 技术可靠性、实验设计、不确定性与结论有效性，同时覆盖原创性、科学重要性、跨学科读者和非专业可读性。
- **Central claim** 在共享 DiT action expert 下比较空间、技能及姿态条件，主张空间与动作语义互补，并将 TAGPoint 作为所研究点接口中的推荐表示，辅以扰动、实际 VLM 和任务规模扩展证据。

## Overall assessment

论文的问题值得研究。将上游视觉定位与连续控制之间的接口作为实验变量，比仅报告整套机器人系统的成功率更有解释价值。稿件也明确披露了若干重要限制，例如 clean 表混合数据与 checkpoint 来源、skill 统计依赖策略产生的入口状态、TAGPoint 在实际 VLM 下只比 GP 多成功一次，以及真机结果尚未构成定量验证。这些披露应保留。

不过，目前材料仍更接近一组有价值的探索性系统比较，尚不足以建立其核心的受控接口设计结论。最关键的缺口是比较条件没有被可靠隔离，所谓 tracking 响应不能排除完全忽略 guidance 的解释，以及完整 VLM 系统的阶段指令来源和实现协议尚不可核查。将结果称为 descriptive 是恰当的，但它不能同时支撑更强的接口归因和推荐。在下述问题解决或相应主张明确收窄前，我对核心论证持保留态度。

## Who would be interested in the results, and why

最直接的读者是学习式机器人控制、分层模仿学习、VLM grounding 和长时程装配研究者。他们需要知道上游预测错误应以何种形式进入动作策略，以及低维语义和空间提示是否值得增加。更广泛的 embodied AI 与模块化机器学习读者也可能关注可干预的中间表示，但目前跨任务及物理系统证据不足以把这些观察提升为普遍的模块设计原则。这里的领域价值应按 ICLR 机器人与机器学习论文评价，不把 Nature 的跨学科影响当作额外接受门槛。

## Major strengths

- 研究问题清楚，接口的信息内容与连续控制网络分开描述，Table 1 和 Section 2 使比较框架容易理解。GP、skill、GP+skill、TAGPoint 和 grasp 的并列具有实际研究用途。
- 同时提供 complete-task、条件化 skill completion、合成扰动和实际 VLM rollout，避免只用静态定位误差替代最终任务表现。Table 3 确实显示含实际预测的系统能够完成部分完整装配。
- 对数值结果的限制有实质披露。尤其没有把 64/108 对 63/108 宣称为显著优势，也没有把 AutoMate 的一个留出装配或 Figure 5 的选择帧当作广泛泛化与真机成功率的证明。
- 深度通道初始化、DiT 配置、action chunk 和执行步数等部分实现细节已经列明。扰动实验保留同一策略而改变测试输入，这一设计适合进一步构建有辨别力的接口干预证据。

## Major Concerns

### R1-M1 主要接口比较仍存在无法分离的数据与训练来源混杂

- **Severity** Major
- **Blocking** Yes
- **Axis** Technical soundness，experimental-design，reproducibility
- **Claim pointer** Section 2.3 和 Section 3.1 将示范、容量、优化等视为固定因素，并以 Section 3 的结果支持空间条件与技能语义的互补作用。
- **Evidence pointer** Section 2.3 最后一段；Table 2 及 Section 3.1 末两段；Section 3.2 最后一段；Reproducibility Statement；Appendices A、B、D。Table 2 为 clean guidance 表，不能与 Table 3 的 VLM 结果混淆。
- **Concern** 稿件同时说明 Table 2 混用了 historical 与 supplemental 数据和 checkpoint 来源，RGB/RGB-D 只有两个有效训练 run，其余为三个，且 GP 没有与补充来源对应的两 run 对照。现有稿件没有给出各来源的示范组成、数量、划分、优化差异、checkpoint 选择规则及无效 run 的判定原因。因此尚不能核实“只改变条件”的关键前提。36 次 rollout 增加了固定 checkpoint 的评估信息，但不能消除训练数据来源混杂。Section 3.2 再把这些不同策略所进入的 stage 合并为 C/R，进一步混入入口状态和阶段构成差异。
- **Why it matters** 这是本文作为接口比较研究的基础，不只是公开代码的完整性问题。当前均值差可能来自接口、训练来源或 checkpoint 选择，因而 Table 2 的排名以及 Place 的“收益”不能承担受控比较的主要论证。正文披露 descriptive 边界是必要的，但并未修复该识别问题。
- **Resolution test** 提供可审计的 run 与数据清单，说明无效 run 的排除规则，并以同一数据版本、划分、训练预算和预先固定的 checkpoint 选择规则重建核心接口对照，展示全部独立训练 run。对于技能归因，至少增加固定 stage-entry 状态的对照，或把该部分完全限定为 rollout 中的诊断性条件比例。若暂不能完成，题目、贡献及结论应明确改为探索性的异质系统比较，不再以固定其他因素的接口效应为主要贡献。

### R1-M2 与被扰动目标的距离增加，不能证明策略使用了该目标

- **Severity** Major
- **Blocking** Yes
- **Axis** Technical soundness，mechanism-evidence，causal-vs-correlative
- **Claim pointer** Section 4.2 及 Discussion 认为 displayed-target tracking 随扰动改变，为动作专家响应接口提供行为证据，并借此区分鲁棒使用 guidance 与忽略 guidance。
- **Evidence pointer** Section 4 开头；Section 4.1 最后两句；Section 4.2，Figure 4 及 Figure 8；Discussion 关于 tracking 的段落；Conclusion。
- **Concern** 该指标把目标本身作为被干预的参照。即使机器人轨迹完全不变，只移动 displayed target，距离也会增加。例如在固定末端位置 x 和真实目标 g 的零响应模型中，对零均值扰动 ε，有 E[‖x−(g+ε)‖²] = ‖x−g‖² + E[‖ε‖²]。这不是对论文观测的拟合，而是说明其指标变化存在无需任何策略响应的解释。因此 Figure 4 中五条曲线均接近随噪声单调增长，不能独立证明 guidance 被使用。Shuffle 又改变目标分布及可能的语义，且没有匹配位移大小，其较低距离也不能排除此解释。按最终有效 stage 状态加权还会混入进入哪些状态的变化。
- **Why it matters** “成功率稳定但策略仍使用 guidance”是本文连接有效条件与鲁棒性的关键证据链。当前数据可以支持“相对错误显示目标的距离变大”，却不能支持“动作因显示目标而改变”。若策略实际上忽略高噪声标记，接口的错误容忍与设计含义将不同。
- **Resolution test** 需要至少一个能区分零响应模型的控制。可在相同观测、机器人状态及采样随机性下仅改变标记，直接测量预测 action chunk 或后续末端位移的变化；闭环验证则应使用匹配初始状态。另可对固定 clean 轨迹离线重算 noisy-target 距离，作为纯参照移动所导致的指标基线。若未提供这类证据，应删除 tracking 证明接口使用的推断，仅保留描述性距离结果和成功率鲁棒性观察。

### R1-M3 实际 VLM 试验尚未界定完整系统中的信息来源与可复现协议

- **Severity** Major
- **Blocking** Yes
- **Axis** Technical soundness，reproducibility，experimental-design
- **Claim pointer** Abstract、Introduction 及贡献段将指令理解、阶段分解和视觉定位交给 VLM，并将 Table 3 作为完整 VLM 到 action expert 系统的端到端证据。
- **Evidence pointer** Abstract；Section 2.2 对 stage-specific instruction ℓ_t 的定义；Section 4.3 第一个段落和 Table 3；Appendices A、B、D。
- **Concern** 实际执行方法明确给 VLM 一个 stage-level instruction，但没有交代它由谁产生、如何检测完成并切换阶段，以及是否使用 simulator 状态或 scripted stage detector。由此无法判定实验检验了 VLM 的任务分解，还是在给定阶段的条件下检验 grounding 与动作生成。此处不能假定存在 oracle，也不能根据“invalid structured output terminates”就推断阶段来源不存在特权信息。此外，稿件未列出两种 VLM 的基座、版本、训练与验证划分、具体输入视图、prompt、输出协议和优化配置。Section 2 使用 front/wrist 两视图渲染，而 Section 4.3 只说明预测二维点并以 front-view residual 校准，预测点如何用于各视图也尚不清楚。
- **Why it matters** 上游阶段信息与视觉定位恰是论文声称由 VLM 承担的职责。若阶段由外部可靠调度提供，则 Table 3 可以是有意义的阶段条件化系统试验，但不能直接验证所描述的完整职责分工。缺失的数据划分和多视图转换细节也使独立验证与训练测试独立性无法判断。
- **Resolution test** 给出从初始任务指令到每次 query、阶段切换、点标记、动作执行和终止的完整协议，标出所有读取 simulator 或 scripted 信息的位置，提供实际 prompt 与输出示例以及 VLM 模型和训练清单。明确 front/wrist guidance 的生成关系。若阶段选择来自外部调度，应相应收窄端到端与任务分解表述；若其由 VLM 自主完成，则报告阶段错误、格式失败与定位错误各自的实际发生率及对任务结果的影响。

### R1-M4 接口推荐与鲁棒性结论缺少相应的不确定性量化

- **Severity** Major
- **Blocking** No
- **Axis** Technical soundness，statistical-rigor，claim-moderation
- **Claim pointer** Abstract 和贡献段推荐 TAGPoint，Section 4.1 将噪声曲线解释为 broad stability，Section 5.1 强调其最高 AutoMate ID 结果。
- **Evidence pointer** Tables 2、3、4；Section 4.1 和 Figure 3；Appendix D；Discussion 的限制段。
- **Concern** 稿件正确地承认实际 VLM 下 TAGPoint 对 GP 的差异仅为 64/108 对 63/108，但摘要仍用“performs best”，贡献段仍给出推荐接口的结论。clean 多 run 表中 GP+skill 更高，TAGPoint 的 round-table 标准差达 22.22 个百分点。扰动研究则只用每个接口的一个训练 checkpoint，三次 evaluation replicate 不能度量训练变异。Figure 3 未显示区间；文字援引 Wilson 区间重叠，不能据此建立成功率在实用意义上的等效或不劣。AutoMate 的 1188 rollout 来自 99 个训练 assembly，TAGPoint 比 RGB-D 多成功 12 次，但未报告 assembly 层面的差异分布或训练变异。
- **Why it matters** 这些问题不否认表中“最高观测值”的算术事实，也不证明接口相同。但它们使读者不能判断排名是否稳定、噪声退化上限是否可接受、或收益是否只集中在少数任务。实际可用性的观察可以保留，而稳定优选与推荐需要更强证据。
- **Resolution test** 报告 task 和训练 run 层面的结果、关键差值及其不确定性，扰动曲线加入独立训练 checkpoint。若要声称 practical robustness，应事先说明可接受的成功率下降幅度，并估计与 clean 的差值区间，而非用区间重叠作等效依据。AutoMate 应给出每个 assembly 的配对差异或适当分层汇总。若不扩充证据，将 TAGPoint 明确表述为值得继续测试的紧凑候选，不以一次领先作为经验上已确立的优选。

### R1-M5 TAGPoint 的颜色载体、语义压缩与语义错误容忍尚未被区分

- **Severity** Major
- **Blocking** No
- **Axis** Originality，technical soundness，mechanism-evidence
- **Claim pointer** Section 2.2、贡献段和 Discussion 把 TAGPoint 的低维动作语义与 image-aligned carrier 作为接口设计上的价值，并将其用于有实际预测误差的系统。
- **Evidence pointer** Table 1；Section 2.2；Sections 4.1、4.3；Table 3；Section 5.1 中 AutoMate 仅有 Insert 的说明。
- **Concern** GP+skill 与 TAGPoint 同时改变了语义粒度和注入方式，前者为五类 one-hot 的独立特征，后者为两组语义的像素颜色。因此两者的差异不能说明收益来自视觉对齐、较粗语义、较低带宽还是输入路径本身。现有合成测试主要改变空间位置，grasp 额外改变姿态；Shuffle 同时改变多种内容，并非纯 skill/color 错误试验。实际 VLM 部分报告了位置误差，却未给出 skill 混淆、两组映射后错误率或颜色错误对执行的影响。扩展 AutoMate 只有 Insert，因此颜色语义在该任务族中固定，也不能额外验证该设计如何处理更复杂语义。
- **Why it matters** TAGPoint 作为工程格式已被清楚定义，但它区别于普通点加低维标签的技术解释仍未建立。论文的表示设计价值取决于能否说明哪些设计因素必要，以及在其特有的语义错误下会发生什么，而非只展示一个颜色点能够运行。
- **Resolution test** 在统一数据与训练协议下，至少加入“同样两组语义作为独立低维特征加 GP”的关键对照，从而分离压缩与载体。报告原始 skill 预测和 coarse-mode 预测的混淆及错误频率，并在固定点位置下测试正确、错误及缺失语义。若不做这些判别性分析，应将 TAGPoint 的优势解释限定为未经分离的组合设计，不把空间扰动或单一 Insert 扩展作为其语义机制证据。

## Minor Comments

### R1-m1 total tracking error 尚无可解释的定义

- **Severity** Minor
- **Axis** Technical soundness，writing-clarity
- **Affected element** Section 4.2 中的 total tracking 数值和附录综合指标。
- **Evidence pointer** Section 4.2 中 34.5 到 50.1 的比较；Figure 8、Figure 12；Appendix D。
- **Issue** position 使用 cm，orientation 使用 degree，但 total error 的公式、单位、归一化与权重没有说明。其变化不能被独立解释为某种统一控制误差。
- **Required correction** 定义组合公式和权重来源，说明是否仅作诊断用途，并在图轴或图注标明单位。保留 position 与 orientation 分量，避免综合值掩盖不同物理量。

### R1-m2 图例和横轴没有完全沿用主文术语

- **Severity** Minor
- **Axis** Readability for nonspecialists，figures-and-tables
- **Affected element** 扰动曲线的变量命名与尺度读法。
- **Evidence pointer** Figures 3、4、7 至 12，特别是 PDF 第 7、8、17 至 21 页。
- **Issue** 图例使用 `rgbd+colored GP`、`grasp-part` 等实现式名称，正文则使用 TAGPoint 和 grasp。横轴写 mm，但主要刻度显示 n0 至 n7，前几个等级拥挤；部分附录图的字号也难以直接读取。读者需要反复返回图注才能知道接口和物理扰动大小。
- **Required correction** 图例统一为论文接口名称，在主要刻度直接给出 σ 的 mm 数值，将 n 编号作为辅助说明；提高多面板图的最小字号，并明确图中的区间或误差线含义。Figure 9 的图注也应明确显示的是 C/R 百分比，而非读者可以从图中读出的原始完成与进入计数。

### R1-m3 尚未完成的真机部分应更明确定位为定性演示

- **Severity** Minor
- **Axis** Readability for nonspecialists，claim-moderation
- **Affected element** Section 5 和 Section 5.2 的标题及叙述范围。
- **Evidence pointer** Section 5 的 “Scalability and Real-World Transfer” 标题；Section 5.2 “Real-World Evaluation”；Figure 5；Appendix C。
- **Issue** 正文诚实说明仅有 scripted guidance 的一个物理 rollout 片段，既无 VLM 真机结果也不证明完整任务成功，因而没有发生结果冒充。但标题容易让快速阅读者误以为已经存在 transfer evaluation，后续大量将来时方案又与正式结果混排。
- **Required correction** 在标题或小节首句直接标为定性 physical-interface demonstration，把未实施的比较方案移到局限或未来工作。除非保留定量真机主张，否则本报告不要求以完成大规模真机实验作为仿真接口研究的必备条件。

## Technical failings that need to be addressed before the case is established

核心阻断项为 R1-M1、R1-M2、R1-M3。需要建立可信的受控比较，提供能排除零响应解释的 guidance-use 证据，并说明与复现实际 VLM 系统的信息来源。R1-M4 和 R1-M5 进一步影响优选接口的推荐强度及 TAGPoint 设计解释，可以通过补充判别性证据或充分收窄主张解决。缺失定量真机结果本身不是我对当前明确限定的仿真结论给出阻断判断的原因。

## Assessment against the five axes

| 评价维度 | 判断 |
| --- | --- |
| Originality | 把接口信息内容作为比较对象具有明确研究空间，TAGPoint 是具体的组合式设计。稿件已与 KITE 等工作作范围区分，但当前对照尚不能分离其新增设计因素。未检索外部文献，不能独立确认优先权或文献覆盖完整性。 |
| Scientific importance | 若关键效应可在匹配协议下复现，研究将为分层机器人系统提供有用设计证据。目前最可信的是这些接口能够支持部分仿真装配，以及结果显著依赖任务和条件，而不是一种表示已经获得稳定优势。 |
| Interdisciplinary readership | 模块间可干预表示对 embodied AI 有潜在广泛价值。现有证据局限于一个 DiT 家族及两组装配环境，尚不足以主张跨领域设计原则；这不否认其 ICLR 领域相关性。 |
| Technical soundness | 有多层次结果和重要限制披露，但受控性、行为响应指标及 VLM 协议存在核心缺口。大量 rollout 不能替代独立训练重复、可核查数据来源或判别性控制。 |
| Readability for nonspecialists | 标题、接口分类和图示能传达主要动机。正文保留了多次“earlier interpretation”“previously suspected”等未在本稿中建立的修订历史，并混用研究结论与待完成计划，削弱了论证主线；图例和指标定义也需统一。 |

## Recommendation posture

我认可问题的重要性和探索性结果的价值，但目前不支持把稿件视为已经建立的受控接口比较或 TAGPoint 优选结论。更合适的定位是需要实质性方法澄清与验证的研究稿。完成核心阻断项后，即使最终结论变为“多个接口性能接近，优势依赖任务和上游错误类型”，也可能比现有单一推荐更有说服力。本判断是预投稿审稿意见，不是编辑决定或官方评分。

## Risk / unsupported claims and verification boundaries

- 未访问代码、实验清单、训练数据和原始 rollout，因此没有判定实现错误、数据泄漏或标注失真。R1-M1 与 R1-M3 指向当前稿件尚不足以排除的设计与报告问题，而非对此类问题已经发生的指控。
- 没有进行外部文献检索，相关工作的完整性、引用条目真实性及原创优先权不在本报告已验证范围内。
- 一次 VLM 评估中的最佳观测值、Wilson 区间重叠、一个 OOD assembly 和一段物理演示分别不能代替稳定排序、实用等效、跨几何泛化和真机成功率。
- 本报告独立完成，未阅读或引用其他 reviewer 报告。完成后冻结，不根据后续综合意见改写。
