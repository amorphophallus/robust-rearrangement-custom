# Reviewer 3

## Review setup

本报告独立评估 2026-09-20 冻结包中的 `main.tex`、由该文件新编译的 `main.pdf`、参考文献及图件。预设重点为非本领域读者的可理解性、跨学科兴趣和工程证据链，同时覆盖全部五项评审维度。评估对象是 ICLR 机器人学习稿件，Nature-style 标准用于检验证据与表达，不把 Nature 的广泛影响力门槛当作 ICLR 的录用条件。

稿件的核心问题是，上游视觉语言模型应向共享动作策略提供位置、技能还是姿态信息。主要证据包括三项 FurnitureBench 任务的接口比较、技能完成率、受控扰动、实际 VLM 引导的仿真执行，以及 AutoMate 联合训练。物理部分只有在线 scripted guidance 下的一段定性展示。

## Overall assessment

这是一个清楚且有实际价值的问题。把“视觉推理”和“连续控制”之间传递什么信息作为研究对象，比单纯增加模型规模更容易产生可检验的设计原则。稿件也有值得肯定的克制，明确披露了数据谱系混合、未配对起始状态、一个 OOD 装配件和物理验证未完成等限制。

目前最可信的结论是，这些接口在所测仿真系统中可以支持完整装配，部分空间与语义组合具有较好的观测性能。尚不足以建立的是，性能差异究竟由哪些接口成分引起，以及扰动后的距离变化是否真的证明策略使用了引导点。VLM 的阶段指令来源和训练细节也没有形成完整可审查的系统说明。摘要与贡献段仍把这些描述性结果推向接口推荐，超出了当前证据链的强度。完成关键控制和报告补充后，这项工作可能成为有用的接口设计研究。

## Who would be interested in the results, and why

机器人学习与多模态学习读者会关心，高层模型的不精确输出如何转化为可执行的连续动作。控制与人机交互读者也可能关注，将位置和动作意图压缩成一个可视、可干预信号是否有助于诊断系统失败。制造自动化读者会对接触装配感兴趣，但当前证据还不能回答真实生产中的成功率、节拍或安全问题。

跨学科价值应落在可检验的问题上，即如何判断控制器在利用、纠正还是忽略一个不可靠的高层提示。仅凭某种颜色编码在若干设置下取得最高观测均值，还不足以形成可迁移到其他工程系统的结论。

## Major strengths

- §2 与表 1 把技能、空间位置和末端姿态明确分开，提供了容易理解的比较框架。动作专家架构和目标函数也有具体说明。
- 表 2、表 3 和表 4 没有隐藏不利结果。GP+skill 的 clean 优势、grasp 的实际 VLM 优势，以及联合训练中的负迁移都被保留，有助于避免只展示 TAGPoint 有利情形。
- §4.3 和附录 E 区分了真实 VLM 残差的幅度匹配与分布匹配；§3.2 明确承认条件技能完成率受到进入状态选择的影响。这些限制说明是必要且有价值的。
- 图 5 与 §5.2 清楚标明物理示例使用 scripted guidance，并且选定画面不构成完整任务成功证据。这一边界应保持。

## Major Concerns

### R3-M1 接口推荐尚未建立在可归因的受控比较上

**Severity** Major  
**Blocking** Yes  
**Axis** Technical soundness，scientific importance

**Claim pointer** §2.3 表示示范、容量、时域和优化均固定，只有输入条件改变；§3 与摘要据此讨论空间和语义的互补作用；贡献段推荐 TAGPoint 作为所研究点接口中的 2D 表征。

**Evidence pointer** §2.3 末段，§3.1，表 2，§3.2，表 3，表 4，Reproducibility Statement，附录 A 与 B。

**Concern** 表 2 的图注和正文同时承认 historical 与 supplemental data lineage 混合，基线与条件模型重复数不同，且没有配对起始状态。附录 B 尚未给出示范数量、数据划分和最终清单，附录 A 的具体优化覆盖值与 checkpoint 标识也待补充。因此读者无法核实“只有条件变化”在实际登记实验中的成立范围。§3.2 的后续阶段状态又由各策略自身决定，不能进一步隔离条件作用。作者已承认这些限制，但承认混杂并不能使主体的受控比较成立。TAGPoint 在实际 VLM 表中仅比 GP 多成功 1 次，即 64/108 对 63/108；在 AutoMate ID 中是 773/1188 对 RGB-D 的 761/1188。这些观测名次不能承担稳健推荐的全部依据。

**Why it matters** 论文的贡献不是单一系统可以完成装配，而是比较接口内容并指导选择。若训练数据、选择过程或评估分布同时变化，就无法判断应把观察到的收益归于空间提示、语义提示还是其他实验差异。这是中心比较问题，不只是补一个 reproducibility 链接。

**Resolution test** 提供可逐行对应表格的数据、训练配置、checkpoint 和选择规则清单；使用相同数据谱系、训练预算与评估起始状态，至少重做承载主要结论的 RGB-D、GP、GP+skill 与 TAGPoint 比较，并报告独立训练重复和差值的不确定性。若要保留 Place 的功能性解释，应补固定阶段入口状态的比较，或明确限定为策略依赖的描述性分解。若不能完成这些控制，应将主体定位为探索性系统比较，并同步收窄摘要、贡献与推荐措辞。误差条重叠既不能证明无差异，也不能证明等效。

### R3-M2 到移动目标的距离增长不能证明动作策略对提示作出响应

**Severity** Major  
**Blocking** Yes  
**Axis** Technical soundness，readability for nonspecialists

**Claim pointer** §4 开头称策略仍会响应被移动的目标；§4.2 和 Discussion 将 tracking 随扰动改变解释为使用接口的行为证据，并用于区分容忍误差与忽略提示。

**Evidence pointer** §4.2，图 4，图 8，§7 第三段，附录 D。

**Concern** 当前量度是末端位置到“显示给策略的带噪目标”的距离。设末端为 x，原目标为 p，扰动为 δ，则即使策略完全不改变动作，距离 ||x − (p + δ)|| 也会随扰动幅度增大。图 4 中距离约随噪声增大至 25 cm，因此与策略忽略提示的解释同样相容。n7 与 Shuffle 又改变了目标位移分布及可能的语义状态，二者距离不同本身不能排除这一解释。稿件虽没有声称发现内部注意力机制，但“已证明行为响应”的较弱结论仍需要实际动作变化的证据。

**Why it matters** 稳定成功率加上机械增长的目标距离，可能表示控制器对错误提示不敏感，也可能表示它利用其他观测完成任务。二者对接口设计的含义不同。若不能区分，就不能用当前 tracking 曲线回答论文提出的“是否真正使用引导”问题。

**Resolution test** 在相同 checkpoint、起始状态和随机条件下，对相反或不同方向的提示扰动直接比较末端轨迹和动作变化，同时报告相对于固定 clean goal 的误差。可增加对同一 clean 轨迹离线重算带噪距离的零行为响应参照，以及同一模型的遮蔽提示或反事实提示测试。成功率的鲁棒性结论还应给出差值区间及可接受下降幅度，而不能只依据 Wilson 区间重叠。若没有这些结果，应把图 4 限定为相对带噪目标的几何偏离，删除其证明策略使用提示的表述。

### R3-M3 完整 VLM 系统的阶段决策来源和验证边界不清楚

**Severity** Major  
**Blocking** Yes  
**Axis** Technical soundness，readability for nonspecialists

**Claim pointer** 摘要与 Introduction 称 VLM 负责指令理解、任务分解和视觉定位；贡献段称实现并评估了完整 VLM–TAGPoint–DiT 流水线。

**Evidence pointer** §2.2 中的 stage-specific instruction ℓt，§4.3 第一段，图 1c，表 3，附录 A、B、D 和 E。

**Concern** 评估描述实际上以当前观测和 stage-level instruction 为 VLM 输入，但没有说明谁生成当前阶段指令、谁判断阶段结束、是否由环境真值决定切换，以及失败后怎样处理。无效结构化输出时停止 rollout，只能说明该类错误没有 oracle fallback，不能说明阶段管理本身不依赖 oracle。另外，包内没有给出 VLM 的具体基座型号、输入格式、微调配置、数据划分，以及技能或颜色预测的错误率。现有 VLM 残差分析主要是位置误差，无法说明 GP+skill 与 TAGPoint 的语义通道究竟承担了多少预测负担。

**Why it matters** 若系统接收正确阶段指令，任务分解的难度已被部分移出 VLM；这与从任务级指令自主完成长时序装配不是同一能力。这里不是推断作者使用了未披露的 oracle，而是当前稿件无法辨明系统实际解决的问题，也无法独立核实其训练与验证是否分离。

**Resolution test** 给出可执行层次的输入输出与阶段切换协议，标明所有使用环境真值或脚本的路径，说明 VLM 看到的相机视图及双视图标记生成方式。补齐模型、训练与数据划分信息，报告 full-skill 与 coarse-group 错误、无效输出率以及对应失败计数。若阶段指令由脚本提供，应明确称为阶段指令条件下的 VLM 引导执行，并删除未测试的自主任务分解主张。实际部署含义还需要说明八个环境步的刷新对应怎样的时间与推理等待策略，但当前不必因此声称已经完成物理实时系统验证。

### R3-M4 TAGPoint 的语义压缩与图像编码作用没有被分开

**Severity** Major  
**Blocking** No  
**Axis** Originality，scientific importance，interdisciplinary readership

**Claim pointer** Introduction、§2.2 与 Discussion 将 TAGPoint 的优点归于把空间位置与必要的粗粒度动作语义绑定在同一图像载体，并讨论固定技能词表与接口扩展性的差异。

**Evidence pointer** 表 1，§2.2，表 2 至表 4，§5.1 关于 AutoMate 仅有 Insert 的说明，§6.3 与 §7。

**Concern** 从 GP+skill 到 TAGPoint 同时改变了两个因素，五类技能压缩为两类，以及独立低维输入改为像素颜色。现有对照不能判断任何收益来自压缩减少语义错误、图像空间绑定，还是训练和输入编码差异。AutoMate 的新增装配身份全部是 Insert，因而不能检验语义词表增长时的优势。作者已经适当限制了跨环境技能迁移主张，但“为什么应选这种接口”的机制性设计结论仍未被分离。与稿件自己讨论的 KITE 等先例相比，真正值得推广的新认识需要更明确。

**Why it matters** 工程和其他学习领域的读者需要知道可迁移的是“两类动作意图足够”、还是“将意图渲染在位置上更好”。仅有一个组合方案的观测名次，难以形成跨系统可用的设计规则。该问题削弱设计贡献，但不否定已有系统可运行的结果。

**Resolution test** 在匹配设置下，增加 GP 加独立二类条件与二色 TAGPoint 的直接比较，至少隔离内容压缩和编码载体两项因素，并报告语义预测混淆如何影响结果。若不提供消融，应把颜色绑定的优势和词表扩展性明确表述为设计动机或待验证假设，将新意限定为本稿提供的比较与诊断框架。

## Minor Comments

### R3-m1 概念图给出了与实现不一致的颜色词表

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** 图 1b 的 TAGPoint 图例。  
**Evidence pointer** PDF 第 2 页图 1b，§2.2，图 5。

**Issue** 图 1b 在 TAGPoint 旁画了红、蓝、青、橙四个颜色与动作图标，而正文和图 5 实际定义的是两类颜色。新读者首先看到概念图时会形成错误的接口理解。  
**Required correction** 将图例改为实际两类并写清 Pick/Screw 与 Place/Push/Insert；清楚标记概念图不是实验画面。AI Use Statement 已披露生成辅助，但不能替代图件内容校验。

### R3-m2 “6D grasp”容易与完整六自由度抓取位姿混淆

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** 摘要、表 1 与接口名称。  
**Evidence pointer** §2.2 的 r ∈ R6，§4.3 的 SO(3) 正交化说明。

**Issue** 实际接口是图像目标加旋转的 6D 表示，读者可能把名称理解为直接给出了度量空间中的完整六自由度位姿。  
**Required correction** 首次出现时明确区分 2D target、rotation 的 6D 参数化和机器人位姿的六自由度，说明该接口没有直接向动作专家提供一个度量 3D 位置向量。

### R3-m3 图中实验内部命名与正文命名不一致

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** 扰动曲线的图例与横轴。  
**Evidence pointer** 图 3、图 4、图 8 至图 12。

**Issue** 图例仍出现 `colored GP`、`grasp-part` 等内部名称，图 4 图注才解释 colored GP 是 TAGPoint。图 3 的低噪声等级在物理线性横轴左端相互挤压，附录多面板图的字体也很小。  
**Required correction** 全文图例统一为表 1 的接口名称。保留物理噪声尺度的同时，增加低噪声局部放大或清楚的等级刻度，扩大附录小图和关键图例，使读者不必先翻译内部实验命名再比较结果。

### R3-m4 正文遗留了无法在本文中定位的历史论断

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** 关于 earlier interpretation 和 previously suspected failure 的叙述。  
**Evidence pointer** §3.1 的 single-task-collapse，§3.2 的 earlier single-seed claim，§4.2 与 §7 的 previously suspected high-noise collapse。

**Issue** 当前读者没有这些早期论断的出处。反复解释旧结论为何不成立，会使正文像版本修订记录，并分散对当前证据的注意力。  
**Required correction** 直接陈述当前结果能够与不能支持什么。只有当这些历史假设本身属于公开、可定位的科学论点时，才保留并提供出处。

### R3-m5 物理部分标题强于实际展示内容

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** §5 标题中的 Real-World Transfer 与 §5.2 Real-World Evaluation。  
**Evidence pointer** §5.2、图 5 与 Conclusion。

**Issue** 标题会使快速阅读者预期定量迁移结果，但正文明确只有 scripted guidance 下的接口示例，后面是未来实验计划。限制披露是充分且诚实的，问题主要在阅读入口。  
**Required correction** 将标题改为物理接口示例或部署设置说明，并在摘要中直接表明定量评估都在仿真中完成。物理结果未完成本身不自动否定一篇明确限定于仿真的 ICLR 比较研究。

### R3-m6 部分诊断量和评估协议仍依赖读者猜测

**Severity** Minor  
**Axis** Technical soundness，readability for nonspecialists  
**Affected element** total tracking error 与 AutoMate 协议缩写。  
**Evidence pointer** §4.2 的 total error 34.5 和 50.1，图 8、图 12，§5.1 与表 4 的 `×1`、`fixed-hardest`、`SBC-off`。

**Issue** 未给出 total error 如何组合厘米和角度，也没有在包内解释这些协议标签。它们不决定当前主结论，但阻碍读者理解附加证据和复现实验条件。  
**Required correction** 给出总误差公式、尺度和权重，或不再报告该复合量；用简短定义解释协议标签，并说明各设置的任务意义。

## Technical failings that need to be addressed before the case is established

R3-M1 影响接口比较的归因基础。R3-M2 影响“稳定成功并非忽略提示”这一关键解释。R3-M3 影响完整 VLM 系统的输入权限、阶段自主性与验证边界。三项应通过明确证据或实质性收窄中心主张解决。R3-M4 进一步决定工作能否超出具体接口组合的经验比较。

## Assessment against Nature-style criteria

- **Originality** 将相同动作专家与多种上游接口放在统一问题下比较，具有研究价值。稿件已承认空间与语义引导的相关先例；TAGPoint 的独立新意仍需 R3-M4 的分离检验。没有开展外部文献检索，不能判断优先权或是否覆盖全部最近工作。
- **Scientific importance** 接口错误如何影响长时序操作是重要问题，但当前性能差异和响应解释仍受 R3-M1 与 R3-M2 限制。科学收益应由可归因、可迁移的设计认识体现，而不只是最高均值。
- **Interdisciplinary readership** 对多模态推理与控制系统接口有潜在广泛兴趣。面向制造应用的直接意义仍是候选方向，尚未由定量物理证据建立。这个边界不应被换算成 ICLR 的否定性门槛。
- **Technical soundness** 已提供动作专家结构、多个任务结果和部分明确的不确定性说明，但中心比较的同源性、VLM 阶段管理和提示响应验证尚不完整。
- **Readability for nonspecialists** 按三类问题组织正文是优点，where 与 how 的直观解释也有效。主要障碍不是英语句法，而是阶段决策责任未明、图示颜色与正文不一致，以及当前证据与推荐性语言之间的跳跃。

## Recommendation posture

有潜力，但当前证据尚不足以支持稿件现有强度的接口推荐与完整系统解释。更有说服力的版本应首先解决三项阻断问题，再决定把论文定位为可归因的设计原则研究，还是明确限定的探索性系统比较。本意见不构成任何期刊或会议的正式录用判断。

## Risk / unsupported claims

未读取实现代码、原始轨迹、实验日志、额外计划或其他评审，未进行外部检索。本报告不独立验证数值真实性、引用准确性、数据泄漏是否实际发生或未提供实验的结果。关于方法遗漏的判断限于冻结稿件中可核查的缺项。定量真实机器人效果、开放式任务分解、跨技能词表泛化，以及颜色绑定的独立优势均未由当前包建立。

报告完成后冻结。后续综合不得反向改写本独立意见。
