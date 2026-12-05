# Reviewer 2

## Review setup

**Input scope** 2026-09-20 冻结包中的完整 `main.tex`、由该版本新编译的 21 页 `main.pdf` 页面渲染、直接引用的图表及参考文献。未使用较早的 `supplied-main.pdf`。

**Assessment boundary** 本报告独立评估原创性、科学重要性、跨学科兴趣、技术可靠性和非专业读者可读性，重点为原创性、贡献定位及实证洞见。评价对象是 ICLR 机器人学习稿件，Nature 风格用于证据严谨性，不把 Nature 的广泛影响力要求替换为 ICLR 的录用门槛。

**Shared manuscript claim summary** 稿件比较共享 DiT action expert 接收空间点、技能语义、二者组合、颜色编码的粗粒度语义以及姿态信息时的表现，并用受控扰动、实际 VLM 输出和 FurnitureBench 与 AutoMate 联合训练研究接口选择。

**Visible evidence base** Table 2 的多训练运行 clean 比较，Figures 2 和 6 的条件技能完成率，Figures 3、4 及附录的扰动结果，Table 3 的 VLM 系统比较，Table 4 的联合训练结果，以及 Figure 5 的定性物理图像序列。以下页码均指冻结包的新编译版本。

## Overall assessment

选题有明确的机器人学习价值。把研究问题从“换一个更大的策略”转向“上游应该传递什么信息”，有机会产出比单一系统成功率更可迁移的设计知识。稿件也没有掩盖不利结果。完整技能标签在 clean 条件下最好，无色 grasp 在实际 VLM 条件下最好，GP+skill 并未出现预期的高噪声崩溃，这些都使比较具有信息量。

但是，目前最可信的是一组限定条件下的描述性结果，还不是足以推荐 TAGPoint 的接口设计规律。论文明确承认训练数据谱系混合，却仍把“只改变 condition”的受控比较列为第一项贡献；TAGPoint 的推荐主要建立在实际 VLM 下多一个成功 rollout 的排名上；tracking 统计又不能区分机器人真正响应点位和被比较目标本身移动。三者共同削弱了这篇以实证洞见为主、而非以新模型架构为主的论文的原创价值。现阶段需要实质性修改，而不仅是把已有局限再强调一次。

## Who would be interested in the results, and why

多任务 imitation learning、分层视觉控制和 VLM 驱动机器人系统的研究者会关注这些结果，因为它们直接涉及上游输出的信息量、预测难度与下游执行之间的取舍。对更广泛的机器学习读者，潜在兴趣是模块化系统中“较少但任务相关的信息何时比更丰富的接口更有效”。不过，稿件目前尚未把这一潜在原则与训练谱系、语义压缩、输入通道形式及策略对 guidance 的实际依赖分离。因此，跨领域结论仍应视为有待建立，而非已被三个基准任务验证。

## Major strengths

- 研究问题清楚，Table 1 给出了可理解的信息分解。Related Work 承认 KITE 是近邻，并明确不把本文结果当作与 JUICER 或 AutoMate 的协议匹配性能竞赛。这是合理的贡献定位起点。
- 同时报告完整任务、技能级完成、受控误差及真实 VLM 条件，避免只用 clean oracle 成绩代替系统可用性。Table 3 至少直接展示了预测接口能够支持完整模拟装配。
- 反例被保留且有价值。GP 的 Screw 短板、clean grasp 的 round-table 失败以及联合训练后的条件依赖性变化，均反对“更多信息总是更好”的简单叙述。
- 讨论部分认真区分了观察排名与因果效应、误差幅度匹配与分布匹配、装配身份扩展与完整技能词表迁移。Figure 5 也明确声明是 scripted guidance 的定性序列，不是 VLM 真机成功率。

## Major Concerns

### R2-M1 作为主要原创贡献的受控比较尚未具备可核验的同源基础

**Severity** Major

**Blocking** Yes

**Axis** technical soundness；experimental-design；originality

**Claim pointer** Contributions 第一项以及 Section 2.3 宣称固定 demonstrations、capacity、horizons 和 optimization，只改变 condition。Section 3 据此讨论空间目标和技能语义的互补作用，并将 Place 作为最清楚的受益操作。

**Evidence pointer** Section 2.3，第 4 页开头；Section 3.1 和 Table 2，第 4、5 页；Section 3.2 和 Figures 2、6；Reproducibility Statement 及 Appendices A、B、D，第 13 至 15 页。

**Concern** Table 2 同时说明注册运行来自 historical 和 supplemental data lineages，只支持 provisional ranking；Section 3.1 的同谱系检查又没有对应的 GP 两运行比较。Appendix B 仍缺每任务示范数量、训练与验证划分和最终数据清单，Appendix A 缺运行级 optimization overrides 和 checkpoint 标识。因此，读者无法核对差异是否仅来自接口，也无法判断哪些行足以支撑关键增量比较。两组与三组训练运行、非配对 resets 本身并不自动使比较无效，真正的问题是条件效应与未说明的训练和评估谱系纠缠。技能分析还混合了策略依赖的 stage-entry 状态。Place 中的正差异是值得追踪的现象，但当前材料不足以把它解释为固定进入状态下、由空间信息带来的精度收益。

**Why it matters** 本文没有提出一个全新的 action-expert 架构，主要原创价值依赖可信的接口对照及其设计含义。将中心比较称为 descriptive 能避免过强的因果表述，却不能替代支持“controlled comparison”这一主要贡献所需的控制。仅给结果加限定语仍无法知道观察到的互补性究竟来自何处。

**Resolution test** 提供足以重建核心比较的示范与划分清单、运行配置、checkpoint 选择及排除规则，明确两种 lineage 的实际差异。以同源数据和一致训练选择流程建立包含 RGB-D、skill、GP、GP+skill、TAGPoint 的核心对照，并报告训练运行层面的结果与差值不确定性；已有数据若足以组成可信的同源子集，可先据此重算。Place 的技能机制结论需由匹配进入状态的比较支持，或者明确保留为闭环轨迹中的描述性定位。完成这些核对前，不宜同时声称只改变了 condition 和已经识别其独立贡献。

### R2-M2 TAGPoint 的独特贡献与推荐依据尚未从语义压缩和编码通道中分离

**Severity** Major

**Blocking** Yes

**Axis** originality；scientific importance；claim-moderation

**Claim pointer** Abstract 和 Contributions 第二项将 TAGPoint 提出为推荐的 2D intermediate representation，强调在一个 image-aligned carrier 中组合 where 与 how。Discussion 进一步以固定词表作为 GP+skill 的扩展限制。

**Evidence pointer** Abstract，第 1 页；Contributions，第 3 页；Section 2.2 和 Table 1；Tables 2、3、4；Sections 4.3、6.2、6.3 和 7。

**Concern** 根据稿件自身对 CLIPort 和 KITE 的概述，结合空间与语义并不是这里已经建立的新原则，潜在新意在于粗粒度动作语义如何编码、以及何时值得采用。现有 GP+skill 与 TAGPoint 对比却同时改变五类到两类的语义粒度和独立向量到点颜色的输入方式，没有等信息量对照来区分两者。实际 VLM 仍先预测完整 skill label，再合并为颜色，因而没有直接验证上游语义预测任务被简化。Table 3 中 TAGPoint 为 64/108，GP 为 63/108，作者正确声明不能把这个差距当作显著优势，但正文仍将观察第一名升级成 recommended interface。clean 条件下 GP+skill 更好，实际 VLM 下无色 grasp 的观察值又更高。Table 4 新增的 AutoMate 标注只有 Insert，不能额外验证多动作语义压缩的收益。

**Why it matters** “这种接口可用”与“有理由优先采用这种接口”是不同的科学结论。当前证据可以支持 TAGPoint 是一个合理候选，却不能确定收益来自粗化语义、颜色与位置的绑定，还是运行差异。没有这种区分，论文难以给出超越本系统经验排名、且区别于稿件已经承认的 keypoint 加 skill 思路的具体知识增量。

**Resolution test** 最有判别力的对照是在相同数据与训练条件下，将相同两组语义分别作为独立低维 condition 和点颜色提供，保留 GP 作为无显式语义对照。报告实际 VLM 的五类 skill 与两类 mode 混淆及其与任务失败的关系，以检验语义粗化是否真的减少了有害错误；如果要维持“推荐”，还需独立重复中具有实际意义、带不确定性或明确成本取舍的优势。另一条可接受的修订路径是把 TAGPoint 降为候选实例，将原创贡献聚焦于经可靠控制支持的比较发现，删除超出证据的首选结论。

### R2-M3 相对移动目标的 tracking error 不能证明策略在使用或响应 guidance

**Severity** Major

**Blocking** No

**Axis** technical soundness；mechanism-evidence；scientific importance

**Claim pointer** Section 4.2 及 Discussion 将 tracking 随噪声改变解释为 action expert 响应接口的行为证据；Conclusion 再次称 target tracking responds to the supplied point。

**Evidence pointer** Section 4.2、Figure 4，第 6、8 页；Figures 8、10 至 12；Section 7，第 12 页；Appendix D 的 tracking 定义。

**Concern** 当前指标是最终末端位置到实际显示的、已经被扰动的目标的距离。即使机器人动作完全不变，把目标从 P 移到 P+ε 也会改变该距离。因此，Figure 4 中误差随噪声增长既兼容“策略响应目标”，也兼容“策略忽略该目标，仍朝原目标运动”。n7 比 Shuffle 大同样不能排除此解释，因为两种操作既没有匹配目标位移分布，也不只改变同一信息因素。正文已经谨慎地不声称发现 attention 或 gating 机制，但更基础的行为响应结论仍未被这个指标识别。

**Why it matters** 成功率在巨大扰动下近乎不变原本是最有潜力的实证洞见之一。它可能说明有用 guidance 的误差被其他观察纠正，也可能说明被扰动通道贡献很小，这两种解释对接口设计的含义不同。当前 tracking 曲线不能完成作者声称的区分。该问题不否定观测到的成功率，但削弱了对其科学意义的解释。

**Resolution test** 在固定观察或可复现模拟状态下只干预 guidance，直接比较动作输出或后续末端位移，并同时报告相对 clean-GT 目标和相对 displayed target 的误差。给出动作不响应 guidance 时的参考变化也可揭示现有指标的几何成分。在取得这样的判别证据前，应把该节收窄为 noisy-target residual 的描述，不再以曲线本身证明策略使用了点，也不把区间重叠当作成功率等价的检验。

### R2-M4 “完整 VLM pipeline”的上游自主性和可复现边界未说明

**Severity** Major

**Blocking** No

**Axis** technical soundness；reproducibility；claim-moderation

**Claim pointer** Abstract 和 Introduction 赋予 VLM instruction understanding、task decomposition 和 visual grounding 的职责；Contributions 第三项称实现并评估完整 VLM-TAGPoint-DiT pipeline。

**Evidence pointer** Abstract 和 Section 1；Section 2.2 对 stage-specific instruction 的定义；Section 4.3，第 8、9 页；Appendices A、B、D。

**Concern** 实际 VLM 实验被定义为给定当前图像和 stage-level instruction 后预测 skill 与点。稿件没有说明该 stage-level instruction 从何而来、何时切换、完成判定由谁产生，以及在线是否使用环境阶段状态。因此，Table 3 可确认预测 guidance 支持装配，却尚不能确认 task decomposition 也属于被评估的自主闭环。我不据此推断存在 oracle 调用，但当前材料无法排除一个由外部正确阶段指令驱动的、更窄的系统。与此同时，两个 VLM 的基础模型、版本、微调样本与划分、提示与结构化输出规范均未在方法或附录中明确，无法复现这个决定推荐排序的重要实验。

**Why it matters** 从高层任务自主分解到执行，与给定正确当前阶段后的 grounding，解决的是不同难度的问题。标题本身可以容纳后者，但摘要和完整系统贡献不能把未说明的高层模块算入已验证能力。缺失的 VLM 配置也使读者无法判断接口排名如何依赖具体 upstream model。

**Resolution test** 给出从初始任务指令到 stage 更新、VLM 查询和执行终止的完整在线信息流，明确所有 scripted/GT 输入及其用途，并补齐 VLM 与数据划分的复现信息。如果阶段由外部提供，应将端到端范围明确限定为 stage-conditioned grounding 与 control；若分解和切换确由 VLM 完成，则给出对应协议和失败记录。此澄清不要求本文必须额外解决全自主任务规划。

## Minor Comments

### R2-m1 图中接口名称和方法表尚未形成统一对应

**Severity** Minor

**Axis** readability for nonspecialists；figures-and-tables

**Affected element** 五类接口的定义与结果显示。

**Evidence pointer** Table 1；Figures 3、4、7 至 12 的图例；Table 2 的 colored grasp 行。

**Issue** Figure 4 需要用图注解释 colored GP 即 TAGPoint，其他图仍使用 `rgbd+colored GP`、`rgbd+grasp-part` 等实现式标签。Table 1 的五类设计没有明确显示 colored grasp 是哪一类的扩展，而后续分析经常把五条空间接口曲线与最初五类 taxonomy 并列描述。

**Required correction** 统一图例与正文名称，在 Table 1 或紧随其后的文字中标清 colored grasp 是附加变体，并说明扰动实验的五条曲线不包括 skill-only。这样读者不必通过代码风格标签猜测实验因素。

### R2-m2 正文残留的修订历史不应替代当前科学问题

**Severity** Minor

**Axis** readability for nonspecialists；writing-clarity

**Affected element** clean baseline 和 GP+skill robustness 的解释。

**Evidence pointer** Section 3.1 的 earlier single-task-collapse interpretation；Section 3.2 的 earlier single-seed claim；Sections 4.2、7 的 previously suspected high-noise collapse/shortcut failure。

**Issue** 当前稿件没有把这些 earlier 或 previously suspected 判断定义为预先提出并可核验的科学假设。它们读起来像回应一份不在稿件中的旧版本，使读者难以知道论文现在究竟在检验什么。

**Required correction** 直接陈述当前数据所支持的观察及其意义；若确需保留假设检验叙述，则明确该假设的来源和检验方式，不让读者依赖未提供的修订历史。

### R2-m3 total tracking error 缺少可解释定义

**Severity** Minor

**Axis** technical soundness；figures-and-tables

**Affected element** position、orientation 之外的 total tracking 指标。

**Evidence pointer** Section 4.2 中 34.5 到 50.1 的数值；Figures 8、12；Appendix D。

**Issue** 稿件给出了位置和角度的单位，但未定义 total error 如何组合不同量纲，也未给出其归一化或权重。该指标目前无法独立解释，不过不影响以完整任务成功率为主的核心比较。

**Required correction** 补充公式、权重和单位或归一化约定；若只是辅助实现诊断且不承担独立结论，可删除 total 指标以减少无定义量。

### R2-m4 真机章节标题比其当前证据范围更强

**Severity** Minor

**Axis** claim-moderation；readability for nonspecialists

**Affected element** Section 5 标题中的 Real-World Transfer 及 Section 5.2 的 Real-World Evaluation。

**Evidence pointer** Section 5.2 和 Figure 5，第 10、11 页；Appendix C。

**Issue** 内容已诚实说明只有一组 scripted-guidance 的选取帧，没有完整任务成功或定量 transfer 结果，并将后续实验写为未来计划。标题却容易使快速阅读者以为真机迁移已经完成验证。

**Required correction** 将当前部分标为 physical interface illustration 或等价限定名称，把未来实验与已完成证据分开。这里不要求为了满足某个假定的 ICLR 门槛而必须新增真机实验。

## Technical failings that need to be addressed before the case is established

**Blocking IDs** R2-M1、R2-M2。

R2-M1 阻断作为中心贡献的受控接口比较；R2-M2 阻断作为第二项中心贡献的 TAGPoint 推荐。二者可以通过判别性证据补强，也可以通过实质性收窄并重构中心论点解决。R2-M3 和 R2-M4 另需纠正行为机制解释及端到端能力边界，不能仅保留在 limitations 段而让摘要维持更强说法。

## Assessment against Nature-style criteria

| 轴 | 判断 |
| --- | --- |
| Originality | 问题驱动的系统比较有潜在原创价值。稿件自身已经承认空间与语义结合的近邻工作，因此当前新意必须落在可靠的接口取舍发现，而不是点加语义这一组合本身。颜色绑定相对等信息量其他编码的独特贡献尚未建立。 |
| Scientific importance | 对模块化机器人策略设计具有领域内实用意义。最值得进一步确认的是 skill 与 spatial target 的条件依赖性，以及为何大范围点扰动几乎不改变成功率。目前描述性排序还不足以形成可推广的设计准则。 |
| Interdisciplinary readership | 模块之间的信息选择和错误传播可能吸引更广泛的机器学习及控制读者，但仅一个 action-expert family、三个长时任务和单技能 AutoMate 扩展尚未证明跨系统规律。这是影响力边界，不是自创的 ICLR 否决门槛。 |
| Technical soundness | 明确报告分母、训练运行与评估重复的区别，以及对真实 VLM 的无 oracle fallback 输出失败规则，均是优点。然而训练谱系、编码因素混杂、tracking 解释和在线阶段来源仍使主要结论的证据链不完整。 |
| Readability for nonspecialists | 基本问题及五类信息接口容易理解，Table 1 尤其有效。实际指令与 skill、stage、mode 的在线关系仍不够清楚；内部实现标签、修订历史和计划性真机段落增加了不必要的阅读负担。 |

## Recommendation posture

有价值的问题和一批值得保留的实证观察，但现稿尚未建立其最强的贡献表述。我的立场是实质性修改后再评估，优先确认“比较是否真正控制”和“TAGPoint 有何可归因的独特收益”。若最终证据主要支持若干同一系统内的观察排名，论文应接受这一较窄定位，而不是依靠最高观察值把候选接口包装成推荐方案。这不是编辑决定，也不预判补充证据后的结果。

## Risk / unsupported claims and assessment boundaries

- 未查阅外部论文全文或在线资料。对 KITE、CLIPort 及其他工作区别的判断仅依据冻结稿件的叙述与参考文献，未独立验证文献完整性或全球新颖性。
- 未访问实现代码、原始 rollout、训练清单或作者规划文件，不能核验示范来源、checkpoint lineage、成功判定执行和数值重算。这里指出的是稿件可见的可审计性缺口，不是断言数据有误。
- 未把 observation ranking 当作显著优势，未把重叠区间当作等价，也未断言缺乏清晰优势就证明 TAGPoint 无效。
- AutoMate 结果支持在较多已训练装配身份上的可用性，但只有一个 OOD 装配与 12 次试验，不能支撑跨几何普遍性。Insert-only 扩展也不能证明动作词表扩展。
- 真机安全、自主部署和定量 sim-to-real 性能没有可评估证据。稿件当前结论已明确保留这些边界，因此我未把缺少真机成功率单独列为阻断中心模拟研究的 Major Concern。
- 本报告在独立上下文中形成，未读取其他报告或综合意见；提交后冻结。
