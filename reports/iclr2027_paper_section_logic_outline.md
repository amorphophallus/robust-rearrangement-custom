# ICLR 2027 论文逐章逻辑大纲

> 整理日期：2026-09-19
> 固定依据：Overleaf `main.tex` 中的标题、摘要、章节标题和主文图表；`reports/iclr2026_experiment_results_story.md` 中的实验数据、统计口径与结论边界。
> 文档用途：先固定整篇论文的论证顺序，再逐章扩写和修改正文。除明确标注为“待补”的内容外，本大纲不引入新的实验结论。
> 写作定位：这是一篇以实验问题为中心的比较与分析型论文，不把贡献包装成通用的新架构。VLM--action expert 双系统是研究 conditioning interface 的应用背景和系统载体，而不是唯一的核心创新。

## 0. 固定内容

### 0.1 标题

**What Should a VLM Tell an Action Expert? Comparing Conditioning Interfaces for Long-Horizon Furniture Assembly**

标题对应全文的三个递进问题：

1. action expert 应该接收什么信息？
2. conditioning interface 对不准确的上游引导有多稳健？
3.这些结论能否延伸到更大的任务集合和真实系统？

### 0.2 摘要

将视觉语言模型（VLM）的语义理解、任务分解与视觉定位能力转化为连续机器人动作，通常需要一个将上游预测传递给 action expert 的 conditioning interface。然而，该接口应包含哪些信息，以及下游执行能否容忍真实 VLM 的预测误差，仍缺少系统证据。我们以多任务长时程家具拼装为诊断场景；该任务同时要求跨任务与操作阶段切换、定位交互零件及其目标，并执行插入和旋拧等接触密集动作，从而使接口内容与上游误差的下游影响能够在完整任务中被放大和测量。围绕 spatial target、gripper-action cue 和 end-effector rotation 三类信息，我们构建并比较由其不同组合形成的 conditioning interfaces。实验支持采用 TAGPoint 作为双系统的中间表示：它以目标点颜色编码 coarse gripper-action cue，将空间目标与动作信息整合到统一的 image-aligned interface 中。我们进一步使用含噪 guidance 训练 action expert，以缓解不准确引导造成的性能退化。评测覆盖 clean FurnitureBench assembly、guidance-noise training and evaluation、真实 VLM 驱动的端到端执行、FurnitureBench–AutoMate joint training 以及真机执行。上述结果为 VLM–action expert 系统选择可测量、可干预的中间表示提供了实验依据。

> Translating the semantic understanding, task decomposition, and visual grounding capabilities of vision–language models (VLMs) into continuous robot actions typically requires a conditioning interface that conveys upstream predictions to an action expert. However, systematic evidence remains limited on what information this interface should contain and whether downstream execution can tolerate errors in actual VLM predictions. We use multitask, long-horizon furniture assembly as a diagnostic setting. This domain requires switching across tasks and manipulation stages, localizing parts and their targets, and executing contact-rich skills such as insertion and screwing, thereby amplifying and exposing the downstream effects of interface design and upstream error at the complete-task level. We compare conditioning interfaces constructed from different combinations of three information types: spatial targets, gripper-action cues, and end-effector rotation. Based on this comparison, we recommend the Target–Action Guidance Point (TAGPoint) as an intermediate representation: it encodes a coarse gripper-action cue in the color of a target point, integrating spatial and action information within a unified, image-aligned interface. We further train the action expert with noisy guidance to mitigate performance degradation under inaccurate upstream predictions. Our evaluation covers clean FurnitureBench assembly, guidance-noise training and evaluation, end-to-end execution driven by actual VLM predictions, joint FurnitureBench–AutoMate training, and physical-robot execution. Together, these results provide an empirical basis for selecting measurable and intervenable intermediate representations in VLM–action expert systems.

摘要已经锁定全文必须兑现的五项证据：

- RGB/RGB-D observations 下不同 conditioning interfaces 的 FurnitureBench complete-task success；
- guidance-noise training × evaluation 下的 complete-task performance 与固定状态行为响应；
- 使用真实 VLM-generated guidance 的端到端评测；
- FurnitureBench--AutoMate joint training 下的 task-set scaling；
- image-aligned TAGPoint 在真实 sensing--control loop 中的可实现性。

### 0.3 一句话论文主线

在长时程家具拼装中，我们系统比较共享 DiT action expert 所接收的空间与语义条件，发现二维目标与低维 skill 信息具有互补作用，并以受控扰动、真实 VLM 引导和百任务级联合训练检验这些接口的收益、鲁棒性与任务规模边界；其中 TAGPoint 是本文推荐的图像对齐 point interface，真实系统中的有效性仍待真机评测完成后确认。

### 0.4 三级论证链

1. **信息内容：**先回答 action expert 需要空间目标、skill 语义还是二者的组合，并把完整任务收益定位到具体 manipulation skill。
2. **接口可靠性：**再回答上述接口面对空间误差时是否仍能完成任务、policy 是否在行为上实际使用了目标点，以及受控规律能否解释真实 VLM 引导下的系统表现。
3. **外部有效性：**最后回答结论能否在任务数量扩大和真实感知、深度与控制误差共同存在时保持。

这三层不能交换顺序。若不先证明 clean condition 有用，noise robustness 没有研究对象；若不先用受控扰动刻画边界，真实 VLM 结果缺少可解释的误差参照；若前三任务中的接口作用尚未明确，规模扩展和真机结果只能成为孤立 demo。

## 1. 术语锁定

| 规范术语 | 固定含义 | 不建议混用的说法 |
|---|---|---|
| conditioning interface | VLM 或 oracle 向 action expert 提供信息的接口形式 | prompt type、guidance type、condition type 随意切换 |
| DiT action expert | 接收观测、robot state 与 conditioning interface 并生成连续 action chunk 的下游策略 | VLA、low-level controller（除非上下文确实指控制器） |
| skill | 跨任务共享的五类操作能力之一：Pick、Place、Push、Insert 或 Screw | stage、subtask |
| stage | 某一装配任务中与具体对象和顺序绑定的操作实例，例如 `pick leg`；每个 stage 实例化一个 skill | 用 stage 指代五类 skill |
| guidance point (GP) | 只编码二维目标位置的图像空间点 | keypoint（引用相关工作时除外） |
| skill condition | 表示 skill identity 的 $N$ 维 one-hot 低维条件；$N$ 为 skill 数量，不包含具体 stage、对象或场景相关目标位置 | stage ID、task ID、language condition |
| GP+skill | GP 与独立的 $N$ 维 skill condition 的显式组合；作为 information-rich reference | theoretical upper bound、oracle upper bound |
| Target--Action Guidance Point (TAGPoint) | 用二维点位置编码 target，并用点颜色编码粗粒度 target-site gripper action mode | colored GP（只在历史图标签或说明旧名称时使用） |
| 6D grasp annotation | 在位置引导上补充末端旋转信息的 richer interface | grasp-part；正文统一删除 part |
| complete-task success | 完整家具装配成功率 | accuracy |
| conditional skill completion | 对所有属于同一 skill 的 task-specific stages，汇总已进入次数 $R$ 与完成次数 $C$ 后得到的 $C/R$ | 独立 skill success（会掩盖 stage-entry-state 依赖） |
| controlled spatial perturbation | 测试时对 guidance 施加的已知空间扰动 | VLM noise（两者分布并不相同） |
| VLM-generated guidance | 真实 VLM 预测并实际输入 action expert 的 condition | GT guidance、oracle guidance |

术语边界：TAGPoint 当前只验证两种颜色编码，对应两组粗粒度夹爪动作模式；不能把 RGB 的名义颜色空间写成已经验证的语义容量。GP+skill 提供完整固定 skill identity，但其 vocabulary-bound 属性是扩展性限制，不是已经由实验确认的鲁棒性缺陷。

## 2. Introduction

### 本章回答的问题

当 VLM 已经能够承担越来越复杂的语义理解、任务分解与视觉定位时，如何把这些能力可靠地转化为具身系统中的连续动作？更具体地说，VLM 应通过什么 conditioning interface 把规划结果交给 action expert，这种接口在长时程、接触密集的装配任务中是否仍然有效且能够容忍上游误差？

### 推荐段落顺序（五段）

#### 第 1 段：从 VLM 能力进展引出具身落地问题

- VLM 在开放式指令理解、场景语义推理、任务分解和视觉 grounding 上持续进步，使其有潜力成为具身系统的高层决策模块；但“能够给出合理计划”并不自动等于“能够驱动可靠动作”。
- 真正的落地瓶颈是把 VLM 的离散、开放式推理结果转化为机器人可执行的连续控制输入。第一段只建立这个 field-level opportunity 与 planning-to-action gap，不从家具拼装起笔，也不把本文包装成新的通用 VLM architecture。
- 本段结尾提出全文总问题：**what should a VLM tell an action expert?**

#### 第 2 段：双系统是一条可行路径，但中间接口没有标准答案

- 双系统把 VLM 擅长的开放式理解与规划，同 action expert 擅长的高频、连续、接触感知控制分开，是利用 foundation-model 能力而不要求 VLM 直接生成低层动作的一条自然路径。
- 现有系统采用了不同抽象层级的接口：text plan 或 code/skill program 保留丰富语义，但仍要求下游重新完成场景 grounding；坐标、keypoint、waypoint 或 trajectory 将空间决策显式化，却在输出复杂度、执行约束和对预测误差的敏感性之间形成新的权衡。相关工作在此按“接口传递什么信息”组织，而不是逐篇列举。
- 双系统的另一个潜在优势是 **periodically re-anchored, non-recursively accumulated guidance error**：VLM 可根据当前 observation 重新生成 guidance，而不是在先前 target 或 action prediction 上递归积分接口变量。这里只说明接口层面的性质；重新预测不能撤销已经发生的接触失败，也不意味着闭环控制误差不会传播。
- **Figure 1a/c** 在本段第一次出现：panel a 展示 VLM planning、conditioning interface 与 action expert 的职责边界，panel c 对照 guidance 的周期重锚与 action error 经环境状态转移传播。图用于定义研究对象，而不是声称双系统架构本身是本文创新。

#### 第 3 段：从现有评测缺口引出家具拼装压力测试

- text/code/point/trajectory interfaces 已经展示了 VLM 参与机器人规划与执行的可行性，但其常见验证集中于短程 pick-and-place 或相近任务。在这类设置中，一旦上游选对待抓物体和放置目标，高层计划与成功动作之间的剩余 gap 往往较小，任务结果也未必充分揭示上游定位偏差、语义遗漏或接口复杂度对下游控制的影响。
- 本文因此把多任务家具拼装作为放大 planning-to-action gap 的 diagnostic setting，而不是把它作为论文叙事的起点。系统需要跨家具、对象和顺序依赖的 stages 切换，在 Pick、Place、Push、Insert 与 Screw 之间改变 action mode，同时定位精确的零件或装配位置并完成接触密集的连续动作。
- 在该场景中，错误的 skill/stage 语义会改变动作模式，空间偏差会影响 Place/Insert 等高精度交互，早期执行失败还会改变后续 observation 与可达状态。因此，完整任务 success 能够同时检验接口是否表达“做什么”和“在哪里做”，并使 VLM prediction error 的下游后果更容易被观察。

#### 第 4 段：收束到二维目标，并定义受控 condition taxonomy

- 从双系统分工出发，中间接口应传递 VLM 已完成的语义决策与视觉定位，而不迫使 action expert 再次解释开放式语言。本文聚焦 image-space 2D target：它与 image-based VLM 的 grounding 输出直接对齐，并允许同时观察 RGB-D 与 robot state 的 action expert 补足 metric geometry；这是可检验的设计选择，不是“2D 普遍优于 text 或 3D”的主张。
- 受控比较包含两个正交维度。第一，observation 分别采用 RGB 与 RGB-D，以测量显式 depth 对 action generation 的作用，以及二维引导是否依赖下游 depth observation。第二，在每种 observation setting 下比较无显式 condition、只标记二维位置的 GP、用颜色附加 coarse gripper-action mode 的 TAGPoint、补充 end-effector orientation 的 6D grasp annotation，以及同时带颜色提示的 colored grasp annotation。Table 2 为每种 condition 配置对应的 RGB 与 RGB-D policy，使 depth 与 guidance 的作用能够在同一比较矩阵中读取。
- skill 不再作为 Intro 与 Table 2 中独立比较的 conditioning interface。五类 skill 只用于定义和解释颜色编码：TAGPoint 与 colored grasp 将 Pick/Screw 和 Place/Push/Insert 压缩成两个 coarse action groups。这样，本文比较的重点从“是否提供完整 skill label”转向二维 target 是否需要附带粗粒度动作语义或更丰富的末端姿态。
- **Figure 1b** 以相同场景展示 GP、TAGPoint、6D grasp 与 colored grasp，并在图侧明确 RGB/RGB-D observation axis，使读者在进入实验前区分“policy 看见哪些场景几何”与“上游额外传递什么 guidance”。

#### 第 5 段：由 clean evidence 的局限引出三个研究问题

- 先指出 clean/oracle evaluation 的必要性与局限：它能够隔离不同接口所提供的信息，但不能代表接口在真实双系统中的完整价值，因为真实 VLM 会产生 semantic error、spatial offset 和 long-tail failure，而且接口还需要面对任务规模扩大与 physical perception/control gap。因此，本文不能仅凭 clean success 选择接口。
- 随后用三个递进问题概括全文，而不是把实验罗列为彼此独立的补充验证：

1. **What information should condition the action expert?** Sec. 4 通过 clean interface × observation-modality comparison，检验二维位置、coarse gripper-action cue、projected rotation information 与 explicit depth 分别为 action generation 提供什么信息。
2. **How robust are conditioning interfaces to imperfect guidance?** Sec. 5 通过 guidance-noise training × evaluation、固定状态行为干预和真实 VLM-generated guidance，检验接口在上游预测不准确时的任务级与行为级鲁棒性。
3. **Can the findings extend to larger task sets and physical systems?** Sec. 6 通过 FurnitureBench--AutoMate joint training 与真机执行，检验结论在任务规模扩大和真实 sensing--control conditions 下的适用边界。

- 三个问题构成从信息内容、误差响应到外部有效性的证据递进：Sec. 4 首先确定 action expert 能够从准确接口中利用什么；Sec. 5 随后测量这些信息在受控误差和真实 VLM prediction 下如何影响任务结果与行为；Sec. 6 最后改变任务集合与系统域，检验前述结论能否超出三个 FurnitureBench 仿真任务。
- 最后用不带具体数字的结果句收束：image-space target 是最普遍有效的接口成分，coarse gripper-action cue 可进一步改善较困难任务，而 projected rotation information 未产生一致收益。Explicit depth 不仅补充 scene geometry，而且对 conditioned policies 的提升普遍大于对 no-condition baseline 的提升，表明它有助于 action expert 将二维 condition 转化为三维动作。Guidance-noise training 减缓了高噪声下的性能退化，并形成不同的行为响应模式；在真实 VLM 引导下，主实验的 interface 结论仍然成立。Compact spatial targets 在任务集合扩大后继续有效，真机 rollout 则验证了 image-aligned interface 在真实 sensing--control loop 中的可实现性。

#### Contributions：三项贡献的分工

1. **Controlled comparison：**在同一个共享 DiT action expert 下，以 RGB/RGB-D observation × image-aligned guidance 构成受控比较矩阵，并从 complete-task 与 skill level 两个尺度评估二维位置、粗粒度动作语义和末端姿态的作用；同时测量受控 point perturbation 下的 success 和 tracking。
2. **Interface recommendation：**在本文比较的 point-based interfaces 中，将 TAGPoint 识别为推荐的二维中间表示；依据来自 clean、真实 VLM、noise window 和 task scale 的联合证据，而不是单一表格中的显著领先。
3. **System validation and scaling：**实现 VLM--TAGPoint--DiT 完整管线，把 VLM guidance error 与下游结果连接起来，并进一步在 AutoMate 联合训练和真实系统中测试外部有效性。

### 本章结尾必须守住的边界

- 不把 TAGPoint 写成所有 manipulation task 上通用最优的表示。
- 不把 Figure 1 写成架构创新；它解释研究对象和接口设计空间。
- 不把短程 pick-and-place 写成没有挑战，也不笼统声称既有工作的 VLM error 对下游“影响很小”；准确 gap 是这些设置通常不足以系统辨别接口内容与预测误差如何影响长程、接触密集执行。
- 不把家具拼装本身包装成新的 benchmark；它在本文中是用于放大并测量 planning-to-action interface gap 的实验场景。
- 不声称二维点消除了整个闭环的长时程误差累积；准确说法是，它提供一个周期性重新锚定、其残差不在接口变量中递归相加的外部 target reference。

## 3. Problem Setting and Controlled Study Design

### 本章角色

本章以紧凑的 preliminary 形式定义多任务家具拼装、conditioning interface 和统一的 DiT 训练目标，然后立即进入结果。主文目标为约 0.75--1 页、三个 subsection；模型 parameterization、训练超参数和数据细节统一放入附录，不在正文展开。

### 3.1 Multitask Furniture Assembly

#### 正文内容

- 先用一个紧凑段落说明 FurnitureBench 为什么适合作为 interface study。本文使用 one-leg、round-table 和 lamp 三个长时程装配任务，policy 需要学会 Pick、Place、Push、Insert、 Screw 等 skill。策略难度在于 长时程，多技能学习，spatial grounding，接触密集动作，累积误差等等。这里用 `\citep{heo2023furniturebench}` 支撑 benchmark 的长时程、复杂控制和精密插入难点。
- 本文根据对前人成功轨迹中假阳性轨迹的观察，对 FurnitureBench simulator predicate 作了三类校准。第一，一个待装配零件对必须连续三个控制步处于允许的位姿窗口内，而不是单帧命中，以排除接触或运动过程中短暂经过目标位姿产生的成功信号。第二，对于螺纹连接，旋转误差中绕螺纹轴的最终相位不作约束，但偏离该轴的倾斜仍须满足阈值，从而能排除旋拧过程，收紧判定倾斜插入的阈值。第三，round-table 与 lamp 收紧了零件插入方向上的阈值，排除了未充分旋转导致的不稳定拼装。
- 再交代本文相对既有 FurnitureBench protocol 的变化。以前的工作通常在 FB 上训练 task-specific 甚至 skill-specific policy；后续工作虽然已经探索 multitask co-training，例如 JUICER 将其他装配任务的数据作为额外训练来源，但 FurnitureBench 上的主要训练与报告单位仍通常是 task-specific policy。正文应写成“the dominant evaluation protocol trains policies for individual furniture tasks”，而不是绝对声称所有先前工作都是单任务；分别引用 `\citep{heo2023furniturebench,ankile2024juicer}`。
- 本文把三个任务的 demonstrations 合并，用同一个共享 action expert 同时覆盖不同家具、对象顺序和操作 skill。共享 policy 必须根据当前 observation 与 conditioning interface 判断当前应执行什么动作、作用于哪个目标。多任务设定因此不是单纯增加数据量，而是使接口所传递的信息成为可直接测量的变量。
- 最后简要定义策略输入输出：action expert 在每个控制时刻接收 front/wrist observation、robot state 和可选 conditioning interface，并输出连续的 end-effector 与 gripper actions。传感器分辨率、action parameterization 和执行 horizon 不在本节展开，统一放入附录。


### 3.2 Conditioning Interfaces

#### 正文内容

1. **先定义上游接口的输入输出，不在本节描述 refresh schedule。**令

   $$
   o_t=(I_t^{\mathrm f},D_t^{\mathrm f},I_t^{\mathrm w},D_t^{\mathrm w},s_t),
   \qquad z_t^{(q)}=h_{\phi}^{(q)}(o_t,\ell_t),
   $$

   其中 $o_t$ 是 front/wrist RGB-D 与 robot state，$\ell_t$ 是与具体对象和任务进度绑定的 stage instruction（例如 `pick leg`），$q$ 表示 interface variant，$z_t^{(q)}$ 是上游输出。该式只回答“上游接收什么、输出什么”；VLM 的更新频率放到真实 VLM 实验的 protocol 中，oracle study 则以 scripted annotation 实例化同一个 $z_t^{(q)}$。

2. **再定义接口可能携带的三类信息。**令 $c_t\in\{0,1\}^{N}$ 表示 skill identity，$N$ 为 skill 数量；$p_t=(u_t,v_t)$ 表示 image-space target，$r_t\in\mathbb R^6$ 表示 target end-effector orientation。RGB/RGB-D 是无显式 condition 的 observation baselines，不计入五种 interface。具体取值 $N=5$ 只在附录交代。

   **Table 1（condition taxonomy）**在本节按普通正文表格编号；表注只需标题 *Information supplied by the five conditioning interfaces*。Skill semantics 一列保留 `Skill label`、`Coarse mode` 与 `—` 的区别，只有 2D target 和 EE orientation 两列使用 `✓`／`—`，不再添加符号或颜色分组的解释段。主实验表顺延为 Table 2。

| Interface | 形式 | Skill semantics | Image-space target location | Target end-effector orientation |
|---|---|---|---|---|
| skill condition | $c_t$ | Skill label | — | — |
| GP | $p_t$ | — | ✓ | — |
| TAGPoint | $(p_t,m_t)$ | Coarse mode | ✓ | — |
| GP+skill | $(p_t,c_t)$ | Skill label | ✓ | — |
| 6D grasp annotation | $(p_t,r_t)$ | —; colored variant: coarse two-group | ✓ | ✓ |

3. **在 TAGPoint 出现后再定义颜色变量。**TAGPoint 不额外预测一个独立语义标签，而是将完整 skill condition 压缩为

   $$
   m_t=g(c_t)\in\{0,1\},
   $$

   其中 $g$ 将 Pick/Screw 与 Place/Push/Insert 映射为两类 coarse gripper-action mode，并通过 point color 表示 $m_t$。skill condition 不含场景相关位置；GP 不显式给出 skill semantics；GP+skill 是 information-rich reference；6D grasp annotation 检验 orientation 是否值得更高的上游预测负担。GP 的位置分布可能间接携带 task 或 stage 信息，因此 “what/where” 并非严格正交。

4. **最后只解释 condition 如何进入 observation，不在这里展开 encoder 和 policy。**定义

   $$
   \widetilde I_t^{v,q}=\mathcal R_q(I_t^v,z_t^{(q)}),
   \qquad \eta_t^{(q)}=\psi_q(z_t^{(q)}).
   $$

   这里有两条独立注入路径：$\mathcal R_q$ 将 GP、TAGPoint 或 grasp marker 渲染到第 $v$ 个 RGB view；$\psi_q$ 提取需要独立拼接的低维变量，因此 skill-only 时 $\eta_t^{(q)}=c_t$，GP+skill 时同样保留 $c_t$，其余视觉接口的 $\eta_t^{(q)}$ 为空。这样，3.2 只定义 interface，视觉编码与 action generation 留到 3.3。

### 3.3 Shared DiT Action Expert

#### 逻辑任务

- front/wrist observations 分别由 ResNet-18 encoder 编码并投影。对于 RGB-D 输入，将 ResNet-18 首个卷积层由 3 个输入通道扩展为 4 个，保留预训练 RGB 权重，并将新增 depth 通道的卷积权重初始化为零。
- 在解释完 encoder 后再给 action expert 的输入输出：

  $$
  x_t^{(q)}=\big[E_{\mathrm f}(\widetilde I_t^{\mathrm f,q},D_t^{\mathrm f}),
  E_{\mathrm w}(\widetilde I_t^{\mathrm w,q},D_t^{\mathrm w}),s_t,\eta_t^{(q)}\big],
  \qquad \widehat{\mathbf a}_t\sim\pi_\theta(\cdot\mid x_t^{(q)}).
  $$

  $E_{\mathrm f}$ 与 $E_{\mathrm w}$ 分别编码 front/wrist view，$s_t$ 是 robot state，$\eta_t^{(q)}$ 是 3.2 定义的可选低维 condition；$x_t^{(q)}$ 是融合后的 observation representation，$\widehat{\mathbf a}_t$ 是预测的连续 action sequence。RGB-only 设置中省略 $D_t^{v}$。
- DiT 对 action tokens 进行纯 self-attention；diffusion timestep 与 $x_t^{(q)}$ 共同通过 adaptive LayerNorm 调制每个 block。backbone depth、hidden size 和 attention heads 等具体数值放入附录的 parameterization。
- 训练使用 DDPM forward noising 与 epsilon-prediction MSE；推理使用 DDIM。正文只给 forward process 与一个 loss，不复述完整 diffusion 教程，写法参考 *Much Ado About Noising* 先定义对象、再给训练目标。
- 明确 controlled-comparison contract：所有 variants 使用相同 demonstrations、action expert capacity、horizons 和 optimization；差别仅在 $\mathcal R_q$ 与 $\psi_q$ 所传递的 condition。评测 rollout、seed 和各实验特殊 protocol 在相应 Results subsection 首次出现时说明。

#### 正文公式

1. **Forward diffusion on action sequences**

   $$
   \epsilon\sim\mathcal N(0,I),\quad k\sim\mathrm{Unif}\{1,\ldots,K\},\quad
   \mathbf a_t^{(k)}=\sqrt{\bar\alpha_k}\,\mathbf a_t+
   \sqrt{1-\bar\alpha_k}\,\epsilon.
   $$

2. **Conditioned epsilon-prediction objective**

   $$
   \mathcal L_{\mathrm{DiT}}(\theta)=
   \mathbb E_{(x_t^{(q)},\mathbf a_t)\sim\mathcal D,\,k,\epsilon}
   \left[\left\|\epsilon-\epsilon_\theta
   \big(\mathbf a_t^{(k)},k,x_t^{(q)}\big)\right\|_2^2\right].
   $$

   训练 diffusion steps、DDIM inference steps、action-sequence horizon、执行 horizon 以及 DiT parameterization 均放入附录，不在本节列出。

### 与第 3 章的过渡句

在固定 demonstrations、DiT action expert 和训练目标后，首先比较不同接口在 clean guidance 下向共享策略提供了多少有效信息。

## 4. What Information Should Condition the Action Expert?

> 本章对应论文第 4 章。仿照 *Much Ado About Noising* 的结果组织方式：章首先给出结论，再按“问题—协议—结果—解释”展开。Table 2 支撑两个递进问题：action expert 应接收什么 conditioning information，以及 explicit depth 是否帮助策略把二维 condition 转化为三维动作。

### 章首：先交代答案，再给读图路线

**章首正文草稿（中文）：** 一个动作的成功执行依赖三类信息：spatial target、gripper action 和 end-effector rotation。基于这三类信息，我们设计了五种 conditioning interfaces，并在 Sec. 4.1 中进行系统比较。结果表明，image-space target 是最普遍有效的信息成分，在此基础上加入 coarse gripper-action cue 可进一步改善困难任务；相比之下，projected rotation information 受二维绘制的固有限制，在特定角度下会发生信息丢失，因而未带来一致收益。由于二维接口本身不包含 metric geometry，其有效性还取决于 action expert 依靠何种 observation 理解其空间含义。我们在 Sec. 4.2 中通过 RGB/RGB-D 对比检验 explicit depth 的作用。结果显示，depth 不仅为所有策略补充 scene geometry information，还帮助策略恢复二维 condition 在三维空间中的含义，使 image-aligned target 更容易转化为连续动作，因此在 conditioned policies 上普遍带来更大的提升。


### 4.1 Combining Spatial Target and Coarse Gripper-Action Cue Yields the Strongest Interface

为了确定 action expert 能够从不同 conditioning interfaces 中利用哪些信息，我们首先在准确的 scripted guidance 下比较完整装配表现。同一个 DiT action expert 在 one-leg、round-table 和 lamp demonstrations 的并集上训练，并在不同实验设置间固定 demonstrations 数量、model capacity、action horizon 和 optimization。Table 2 比较 no condition、GP、TAGPoint、6D grasp annotation 和 colored grasp annotation 五类 interface family。TAGPoint 通过目标点颜色编码与夹爪开合相关的 **coarse gripper-action cue**。6D grasp annotation 采用 GraspNet-style 2D rectangular grasp representation，将目标末端位姿投影为以 target 为中心的二维夹爪矩形~\citep{fang2020graspnet}；colored grasp annotation 则在该 marker 上编码相同的 coarse gripper-action cue。

在 RGB-D observation 下，no condition 在 one-leg、round-table 和 lamp 上的成功率分别为 `82.41%`、`49.07%` 和 `25.93%`，overall success 为 `52.47%`。加入 GP 后，三个任务的成功率分别提高 `2.78`、`3.71` 和 `7.40 pp`，overall success 提高 `4.63 pp` 至 `57.10%`。GP 因而在全部三个任务上均产生正向增益，而且增益在基准成功率最低的 lamp 上最大，表明显式 image-space target 对空间要求较高的装配任务尤为重要。

在 GP 上加入 coarse gripper-action cue 后，TAGPoint 相较于 GP 在 round-table 和 lamp 上分别提高 `5.55` 和 `0.93 pp`，在 one-leg 上降低 `1.86 pp`，overall success 提高 `1.54 pp` 至 `58.64%`，为 Table 2 中最高的 overall mean。该增益主要来自 round-table 和 lamp，而 one-leg 的成功率已经接近饱和。由此可见，将粗粒度动作信息附着于 image-space target，可以增强二维空间引导。

额外的 rotation information 未产生跨任务一致的改善。相较于 GP，6D grasp annotation 在 one-leg 和 lamp 上分别提高 `1.85` 和 `3.71 pp`，但在 round-table 上从 `52.78%` 降至 `14.81%`。Colored grasp annotation 将 round-table 成功率恢复至 `22.22%`，但仍明显低于 GP。这种任务依赖性反映了单视角 projected rotation mark 的固有局限：当一个三维旋转轴接近相机光轴时，其二维投影会缩短并可能与其他边重合，使该轴的 orientation information 在图像中退化或不可辨。因此，更高维的 3D rotation input 并不保证在投影为二维 marker 后仍完整保留。总体而言，image-space target 为三个任务提供了稳定增益，而附加 coarse gripper-action cue 的接口取得了最高的 overall performance。

### 4.2 Depth Helps Policies Interpret 2D Conditions into 3D Actions

Image-space condition 指定了图像中的交互目标，但不直接包含其 metric geometry。Action expert 仍需将二维引导与场景的深度结构和机器人状态结合，恢复连续控制所需的目标深度与相对几何关系。这引出一个关键问题：explicit metric scene geometry 是否是 action expert 有效利用 2D condition 的必要信息，还是 RGB visual cues 已足以支撑其空间解释？为回答这一问题，我们在每个 interface family 内比较 RGB 与 RGB-D observations，并以 $\Delta_{\mathrm{depth}}=\mathrm{SR}_{\mathrm{RGB-D}}-\mathrm{SR}_{\mathrm{RGB}}$ 衡量 explicit metric scene geometry 带来的增益。

加入 depth 后，五类设置的 overall success 均得到提高：no condition、GP、TAGPoint、6D grasp annotation 和 colored grasp annotation 的 $\Delta_{\mathrm{depth}}$ 分别为 `4.32`、`8.49`、`10.73`、`10.88` 和 `8.64 pp`。值得注意的是，四种显式 condition 的 depth gain 均高于 no-condition baseline，表明 depth 的作用不仅是补充 RGB 中缺失的 scene geometry，还帮助推断 image-aligned condition 在 3d 场景中的含义，使二维引导能够更有效地用于连续动作生成。

Depth 的增益主要集中于更困难的任务。One-leg 上各 interface 的 $\Delta_{\mathrm{depth}}$ 介于 `-4.17` 和 `1.62 pp`，而 round-table 上为 `5.55--12.50 pp`；在 lamp 上，四种显式 condition 的增益进一步达到 `18.75--24.54 pp`。因此，explicit metric scene geometry 对接近饱和的 one-leg 影响有限，却在对目标深度、插入方向和接触对齐要求更高的任务上带来更大提升。整体结果表明，depth 通过对 2D condition 进行 geometric grounding，帮助 action expert 将 image-space guidance 转化为可执行的三维空间目标。

#### Table2 Caption

Table 2 放置在 4.1 首段之后，同时支撑 condition comparison 与 depth comparison。

> **Complete-task success across conditioning interfaces and observation modalities.** For each combination of conditioning interface and input modality, we train and evaluate a multitask DiT jointly on the FurnitureBench one-leg, round-table, and lamp tasks. Values are mean success rate $\pm$ sample standard deviation (\%) over three training seeds. Each interface is evaluated under clean scripted guidance with RGB and RGB-D observations. Subscripts on RGB-D entries report $\Delta_{\mathrm{depth}}=\mathrm{SR}_{\mathrm{RGB-D}}-\mathrm{SR}_{\mathrm{RGB}}$ in percentage points. 


## 5. How Robust Are Conditioning Interfaces to Imperfect Guidance?

> 本章对应论文第 4 章，是全文的主要 robustness 分析章节。上一章在 clean scripted guidance 下确定 action expert 能够利用哪些 condition information；本章进一步研究，当上游 target 存在误差时，guidance-noise training 是否能够提高鲁棒性、这种鲁棒性由何种尺度相关的行为响应构成，以及真实 VLM prediction 能否在相同 response envelope 内支持端到端装配。论证按“评测协议—鲁棒性结果—行为模式—真实系统”递进。

### 章首：先报告稳健性的层次，而不是先介绍噪声参数

受控设定排除了真实 VLM–action expert 系统中不可避免的上游预测误差。为建立从任务表现、行为响应到端到端部署的完整证据链，我们联合改变训练与评测时的引导噪声，测量策略对目标扰动的行为响应。本章首先定义受控扰动协议与评测设置，并引入新的行为指标（Sec. 5.1），随后考察含噪引导训练能否提高策略对错误条件的鲁棒性（Sec. 5.2），继而分析不同训练噪声幅度如何通过不同的行为模式形成这种鲁棒性（Sec. 5.3）。我们进一步使用真实 VLM 生成的非 GT 引导进行端到端评测，检验受控实验得到的规律能否解释实际系统表现（Sec. 5.4）。

实验表明，含噪引导训练提高了高噪声条件下的完整任务成功率，同时降低了动作终点相对于真实目标的误差，以及错误引导造成的行为终点位移。不同训练噪声幅度则带来了不同的行为响应。最后，在真实 VLM 引导下，主实验关于 image-space target 与 coarse gripper-action cue 互补作用的结论仍然成立，说明受控扰动实验刻画的鲁棒性能够延伸到具有结构化上游误差的端到端系统。

### 术语与指标锁定

为避免将完整任务、局部阶段和 guidance following 混为同一类“鲁棒性”，本章固定以下术语：

| Canonical term | 定义与用途 |
|---|---|
| **Guidance-noise training** | 在训练数据中对 TAGPoint 的三维 target 加入受控空间扰动；$\mathrm{N}x$ 表示每轴标准差为 $x$ mm，训练条件为 N0、N6 和 N24。避免使用含义不明确的 `noisy train`。 |
| **Complete-task rollout evaluation** | 从任务初始状态开始执行完整装配，以 **complete-task success rate (SR)** 测量包含前序误差传播的最终任务结果。 |
| **Fixed-State Intervention Bank (FSIB)** | 由固定 expert-restored intermediate assembly states 构成的成对干预集合。每个 state 分别执行 clean 与 corrupted guidance short rollout，从而隔离当前阶段的局部 guidance response，避免前序动作误差混入。当前设置包含 18 个 task-stage、每 stage 24 个 states，每个 Train×Eval cell 为 432 条 short rollout。 |
| **Current-stage success rate** | FSIB 中当前 FSM stage 是否完成 forward transition。它与 complete-task SR 的分母和问题不同，不可互相替代。 |
| **Clean-target endpoint error，$E_{\mathrm{GT}}$** | $E_{\mathrm{GT}}=\lVert x_{\delta}-p_0\rVert$。衡量 corrupted-guidance rollout 的末端终点到 clean target 的距离，是局部任务正确性的主要连续指标。 |
| **Input-target endpoint error，$E_{\mathrm{input}}$** | $E_{\mathrm{input}}=\lVert x_{\delta}-p_{\delta}\rVert$。衡量终点到实际输入 noisy target 的距离，用于判断 policy 是否直接追随 corrupted guidance；作为辅助指标，不单独表示任务正确性。 |
| **Behavioral endpoint displacement，$\Delta x$** | $\Delta x=\lVert x_{\delta}-x_0\rVert$。衡量相同初始 state 下 corrupted guidance 相对 clean guidance 引起的动作终点变化，是 policy 对输入误差敏感度的主要指标。 |
| **Signed guidance response，$G$** | $G=\langle x_{\delta}-x_0,\delta\rangle/\lVert\delta\rVert$。衡量 behavioral displacement 在 guidance perturbation 方向上的有符号投影，单位为 cm，且 $|G|\leq\Delta x$。正值只表示行为沿 noisy-target 方向移动，不等于任务意义上的“正确响应”。 |
| **Positive guidance-response rate** | $P(G>0)$，即逐 rollout 沿 perturbation 正方向移动的比例；用于补充均值的方向性，不称为 `correct-following rate`。 |
| **Guidance-following regime / response-attenuation regime** | 前者指 $G>0$ 且行为随 target perturbation 定向变化；后者指 $G$ 向零收缩且 $\Delta x$ 保持受限。二者是由观测指标定义的行为模式，不等同于已识别的内部 gating mechanism。 |

其中 $p_0$ 和 $p_{\delta}=p_0+\delta$ 分别表示 clean 与 perturbed target，$x_0$ 和 $x_{\delta}$ 表示从同一 FSIB state 出发时 clean 与 corrupted guidance rollout 的末端终点。

### 5.1 Evaluation Protocol for Measuring Guidance Robustness


#### Experimental setup

我们以 TAGPoint 作为主要 point-based interface，并同时改变训练与评测阶段的空间引导噪声。令 $p_0\in\mathbb{R}^3$ 为 clean target，带噪目标为

$$
\xi\sim\mathcal N(0,I_3),\qquad
\delta_\sigma=\operatorname{clip}(\sigma\xi,-2\sigma,2\sigma),\qquad
p_\sigma=p_0+\delta_\sigma,
$$

其中裁剪逐轴进行，扰动在当前 skill stage 内保持固定，并在投影后渲染为 TAGPoint。$\mathrm{N}x$ 表示每轴标准差为 $x$ mm：训练比较 N0、N6 和 N24，评测使用 N0、N3、N6、N12、N24、N48 和 N96。

为将真实 VLM prediction error 定位到同一受控噪声轴，我们定义

$$
R_{\mathrm{VLM}}=\sqrt{\frac{1}{N}\sum_i\lVert p_i^{\mathrm{VLM}}-p_i^{\mathrm{GT}}\rVert_2^2},
\qquad
\sigma_{\mathrm{VLM}}=\operatorname{Interp}\!\left(\{(\sigma,R_\sigma)\},R_{\mathrm{VLM}}\right),
$$

其中 $R_\sigma$ 是在相同 3D target 与相机标定下，将逐轴裁剪的 isotropic Gaussian perturbations 投影至图像平面后得到的 RMSE。$\sigma_{\mathrm{VLM}}$ 只对齐 projected error magnitude，而不假设真实 VLM residual 服从高斯分布；它用于在与真实上游误差相近的受控尺度上近似比较 N0、N6 和 N24 policies。

我们进行两种互补评测。**Complete-task rollout evaluation** 从 one-leg、round-table 和 lamp 的任务初始状态执行完整装配，并以三任务汇总的 complete-task SR 衡量端到端鲁棒性（Fig. X(a)）。但不同 guidance noise 会改变前序动作，使策略进入同一 skill stage 时处于不同的物理状态，因而无法从完整 rollout 中公平分离引导点本身的影响。为此，**Fixed-State Intervention Bank（FSIB）evaluation** 从成功 expert trajectories 的 18 个 task--skill stages 中，按归一化阶段进度进行预设的非均匀分层采样，越靠近 skill stage 开始的状态采样频率越高。每条记录保存家具零件的六自由度位姿、机械臂与夹爪关节状态；评测时将这些状态写回仿真器、清零速度并重建接触关系，再从相同初始状态执行使用不同引导点的配对 rollouts。

令 $x_0$ 与 $x_\delta$ 为同一 FSIB 状态下 clean 和 noised-guidance rollout 的末端终点。除了 SR 之外，我们还报告以下指标，

$$
E_{\mathrm{GT}}=\lVert x_\delta-p_0\rVert_2,\qquad
\Delta x=\lVert x_\delta-x_0\rVert_2,\qquad
G=\frac{\langle x_\delta-x_0,\delta\rangle}{\lVert\delta\rVert}.
$$

$E_{\mathrm{GT}}$ 衡量动作终点相对 actual target 的局部准确性，在 SR 的基础上用连续值刻画动作的正确程度；相同初始状态下的配对 rollouts 可以通过 $\Delta x$ 直观反应引导噪声造成的行为变化，衡量行为对 noised guidance 的敏感度；$G$ 在前者的基础上进一步刻画终点变化沿引导扰动方向的有符号分量。三项结果分别见 Fig. X(b--d)。

### 5.2 Guidance-Noise Training Improves Robustness to Target Perturbations

#### Analysis

Figure X(a) 显示，N0 policy 在 clean evaluation 上取得最高 SR，但其性能随 evaluation noise 增大而明显退化：从 clean condition 下的 `77.8%` 降至 N12--N96 区间平均 `50.0%`，最差噪声水平仅为 `38.9%`。N6 和 N24 虽分别牺牲 `11.1/13.9 pp` 的 clean performance，却呈现出显著更平坦的 response curves；二者在 N12--N96 区间的平均 SR 分别达到 `60.4%/62.5%`，相对各自 clean performance 仅下降 `6.3/1.4 pp`，worst-eval SR 也均提高至 `55.6%`。因此，guidance-noise training 的主要作用不只是提高某一噪声水平下的纵向结果，而是改变 complete-task performance 随误差幅度增长的退化趋势。Point VLM 的 equivalent error 为 `63.44 mm/axis`，介于 N48 与 N96 之间；尽管 N6 和 N24 的训练噪声远低于这一真实误差尺度，二者在该区间仍均优于 N0。由此可见，减缓真实误差尺度下的性能退化并不要求训练扰动与部署误差精确匹配；在所测试的两个带噪训练水平上，训练期间引入 guidance error 已足以在不同程度上重塑性能随误差增长的退化趋势。

FSIB 结果进一步表明，较平坦的任务曲线伴随着更稳定的局部行为。在 N12--N96 区间，N6/N24 的 $E_{\mathrm{GT}}$ 相对 N0 分别降低 `9.4%/10.8%`，说明其动作终点更接近 actual target；对应的 $\Delta x$ 分别降低 `21.4%/18.0%`，表明错误引导对动作终点造成的位移更小。完整任务 SR、$E_{\mathrm{GT}}$ 与 $\Delta x$ 因而共同说明，含噪引导训练同时压缩了任务级性能退化和固定状态下的行为偏移。


#### Figure 2 Caption

> **Guidance-noise training reshapes robustness to noised targets.** TAGPoint policies trained with N0, N6, or N24 target noise are evaluated from N0 to N96, where $\mathrm{N}x$ denotes a per-axis standard deviation of $x$ mm. **(a)** Overall complete-task success across one-leg, round-table, and lamp; **(b--d)** fixed-state intervention results for clean-target endpoint error $E_{\mathrm{GT}}$, noise-induced endpoint displacement $\Delta x$, and its signed component $G$ along the guidance perturbation.

### 5.3 Robustness Reflects Distinct Behavioral Responses across Noise Magnitudes

#### Motivation

噪声引导下的较低 behavioral displacement 仍旧可能由不同的行为模式产生：policy 可能在 guidance 仍可信时对其作出方向一致的调整，也可能无论误差大小都忽略 condition。为了区分这两种行为，本节考察 displacement 沿 guidance perturbation 方向的有符号分量 $G$。

#### Analysis

$G>0$ 表示动作终点沿 noised target 方向移动，$G<0$ 表示反向变化，而 $G\approx0$ 表示 perturbation 未形成稳定的定向响应。N0 在 N3--N96 下的 $G$ 始终在零附近波动（$-0.033$--$0.082$ cm），说明 clean-trained policy 的 endpoint variation 与 guidance perturbation 方向之间缺少稳定关系。相比之下，N6 和 N24 呈现一致的非单调趋势：$G$ 随 evaluation noise 从较小幅度增加至 N12 而上升，随后在更大噪声下逐步下降。一个与该趋势一致的行为解释是，较小扰动的定向效应容易被 policy 自身的 endpoint variation 淹没；中等扰动足以诱发可测量的目标跟随；当 target 在更大噪声下明显偏离可执行目标时，策略则降低沿该方向的响应，避免行为终点继续随错误 guidance 偏移。

在全部 evaluation noise levels 上，N24 的 $G$ 均高于 N6：N24 从 N3 的 $0.209$ cm 上升至 N12 的 $0.297$ cm，并在 N96 降至接近零的 $-0.011$ cm；N6 则从 $-0.108$ cm 上升至 $0.092$ cm，随后下降至 $-0.208$ cm。结合上一节中 N6 更低的 high-noise $\Delta x$，这一差异表明 N6 的鲁棒性主要来自对 noise-induced endpoint displacement 的抑制，而 N24 在限制总体位移的同时保留了更强的 directional target response。**Robustness therefore reflects distinct behavioral responses across training-noise magnitudes: N6 primarily suppresses noise-induced endpoint displacement, whereas N24 retains a stronger directional response to the supplied target.** ，尽管在 sr 甚至 behavioral displacement 指标下显得相似。

### 5.4 VLM-Generated Guidance Connects Controlled Robustness to End-to-End Performance

#### Experimental setup

受控高斯扰动可以分离误差幅度对下游行为的影响，却无法复现真实 VLM 误差中的任务相关偏置、各向异性和非高斯长尾。因此，我们进一步使用真实 VLM 预测进行端到端评测，检验前两节建立的受控规律能否解释实际上游输出下的完整任务表现。

我们在仿真环境中运行 ResiP residual-RL expert policy（Ankile et al., *From Imitation to Refinement*, 2024）采集 one-leg、round-table 和 lamp 的 rollouts，并将每个观测组织为由前视与腕部图像、task-specific instruction 和结构化答案组成的 VQA 样本。我们以原生 response-token cross-entropy 对 Qwen3.5-2B 进行监督微调：Point VLM 的目标答案包含 skill label 与 2D target-point coordinates，Grasp VLM 则进一步包含 target end-effector orientation 的 6D rotation representation。在端到端评测中，每次 DiT action expert 重新规划 action chunk 前都重新查询对应 VLM，并以其预测取代 scripted interface。

为了将完整系统的绝对性能放入既有 FurnitureBench 研究中定位，Table 4 同时列出 JUICER 的公开结果。

#### Table 4 Caption

> **End-to-end assembly with actual VLM guidance.** We evaluate shared RGB-D DiT action experts comparing the no-VLM baseline with interfaces generated by the Point or Grasp VLM. Results from the current study report mean complete-task success $\pm$ sample SD over three training seeds.

#### Analysis

真实 VLM 的目标点残差呈现明显的任务相关偏置、方向性和长尾，因而不能被等同为单一幅度的零均值高斯扰动。然而，使用这些真实预测的系统仍能完成 one-leg、round-table 和 lamp 的完整装配，表明 action expert 的可用工作区间并不以上游定位完全准确为前提。在当前三个 training seeds 的系统汇总中，TAGPoint 取得最高的 overall mean success，说明第 4 章识别出的紧凑 spatial--action interface 在 deployment-relevant prediction errors 下仍然可用。这一结果表明的是当前评测中的系统级观测优势，而非对任意 VLM 或误差分布的普遍最优性。

本节的作用不是再次证明“加入噪声后仍然成功”，而是将受控诊断与完整系统建立可检验的联系。Sec. 5.1 定义受控扰动和评测协议；Sec. 5.2 通过已知幅度的扰动，测得 guidance error 增大时任务成功率与行为终点稳定性的变化；Sec. 5.3 进一步表明，类似的任务级鲁棒性可以由不同的行为响应产生；本节则确认，具有偏置、方向性和长尾的真实上游误差，在其实际规模下仍落在 action expert 可以完成装配的工作区间内。因此，受控实验的价值在于建立“上游误差规模—下游行为响应—完整任务结果”之间的定量参照，而真实 VLM 实验则检验这一参照是否对部署中的结构化误差具有解释力。



## 6. Scalability and Real-World Transfer of Conditioning Interfaces

> 本章对应论文第 5 章，并有意短于上一章。第 4 章已经完成主要的 interface 分析；本章只检验结论的两个外部边界：AutoMate 改变任务数量与任务族，真实系统改变相机、深度、控制和接触条件。两类证据分别回答 task-set scaling 与 physical-system feasibility，不作为并列的杂项补充实验，也不合并成单一的 generalization claim。

### 章首：先说明已验证的规模边界，再引出真机问题

We finally vary two independent dimensions of external validity: the scale and composition of the training task set, and the sensing and execution conditions of a physical robot system. Joint FurnitureBench--AutoMate training 表明 compact spatial targets 在更大的装配任务集合中仍然有效；更丰富的 cue 或 rotation marker 并未获得一致优势。

### 6.1 Scaling to a Larger Set of Assembly Tasks


#### Experimental setup

AutoMate 是一个面向大规模单步装配的仿真 benchmark，其核心操作同样涉及零件对齐与插入，因此可与 FurnitureBench 共同构成一个操作目标相近、但任务数量与任务族显著扩大的训练集合~\citep{tang2024automate}。我们利用这一组合检验 conditioning interface 的 task-set scalability，以及来自 AutoMate 的训练数据能否迁移至原有 FurnitureBench 任务和 held-out AutoMate assemblies。我们依据 AutoMate 原文的几何分析，从 plug/socket 表面采样点云，以 PointNet autoencoder 获得几何表征，据此选出跨聚类代表 10 个作为 OOD 测试用例。其余 90 个 assemblies 构成 ID90 训练集合。

对于 AutoMate，我们遵循原论文的训练流程，为 90 个训练 assemblies 分别训练 task-specific RL experts，并使用其 rollout trajectories 作为示范数据，再与 FurnitureBench demonstrations 合并。我们分别训练 RGB-D、GP、TAGPoint、grasp 和 colored grasp 条件下的 FurnitureBench--AutoMate joint behavior-cloning policies。所有模型共享完全相同的 trajectories，仅改变附加在轨迹上的 condition annotation。

#### Table 4 caption

> **FurnitureBench--AutoMate joint training results across conditioning interfaces.** FB 右下角的 $\Delta_{\mathrm{FB}}$ 表示 joint training success rate 与相同 condition 在 FurnitureBench-only main experiment 中的均值之差，用于衡量原有长时程装配能力在混训后的保留或变化。

#### Analysis

扩大训练任务集合后，spatial conditions 仍可被共享 action expert 利用，但更丰富的接口没有获得一致优势。在 AutoMate ID90 上，四种 spatially conditioned policies 的成功率集中在 61.4--62.6\%，而 RGB-D baseline 为 60.2\%。这些差异较小，表明 image-space target 在包含 90 个训练 assemblies 的任务集合中仍然有效，但不足以说明 coarse action cue 或 projected rotation information 能够进一步稳定提高性能。

在预注册的 OOD10 assemblies 上，GP 取得最高的观测成功率 59.2\%，较 RGB-D baseline 提高 2.5 percentage points，且仅比其 ID90 结果低 2.9 points。TAGPoint 与 RGB-D baseline 均为 56.7\%，两种 grasp interfaces 均为 55.0\%。因此，target point 对 held-out assembly identities 带来小幅提升。

Joint training 在多数非 grasp interfaces 上保留并改善了原有 FurnitureBench 能力。相对于相同 condition 的 FurnitureBench-only 结果，RGB-D、GP 和 TAGPoint 的 overall success 分别提高 6.79、4.01 和 2.47 percentage points，而 grasp 与 colored grasp 分别下降 5.56 和 13.27 points。这一分化与 rotation marker 的二维投影局限一致：AutoMate 主要由竖直插入构成，某些末端姿态会使 projected rotation axes 相互遮挡，从而丢失一个旋转维度的信息；该歧义在以竖直插入为主的训练分布中被反复暴露。

#### Conclusion and transition

**任务规模扩展后，compact spatial target 仍然有效，但跨任务族迁移取决于 condition representation 与任务分布之间的匹配，而非接口信息越丰富越好。** AutoMate 仍只提供仿真域内的 task-scale evidence，无法覆盖真实相机、深度、控制器与接触误差；下一节进一步通过物理系统实验检验 image-aligned interface 的真机可实现性。

### 6.2 Real-World Evaluation

我们按照 FurnitureBench 的物理任务配置搭建真机场景~\citep{heo2023furniturebench}。对于本文研究的每个家具任务，我们使用 SpaceMouse 遥操作采集 40 条真机 demonstrations，并与同一任务的 400 条仿真 demonstrations 合并。两类数据均使用 TAGPoint 作为 conditioning interface，由此训练一个共享的 sim--real mixed-data action expert。随后，我们将该模型部署到真机场景，检验 TAGPoint-conditioned policy 在真实视觉、深度、控制与接触条件下是否仍能执行装配行为。

Figure 3 展示了一次成功的 physical rollout。按照时间顺序，TAGPoint 首先标记当前需要交互的零件，随后更新至装配目标；policy 利用 point location 与颜色编码的 coarse gripper-action cue 推进操作并完成任务。该结果表明，基于混合仿真与真机 demonstrations 训练的 action expert 能够在真实 sensing--control loop 中使用同一种 image-aligned interface。完整 rollout 见附加视频材料。

#### Figure 3 caption

> **Successful physical rollout with image-aligned TAGPoint guidance.** Frames are shown in temporal order as TAGPoint moves from the part to be manipulated to its assembly target. The action expert uses the target location and the color-coded coarse gripper-action cue to complete the task. The complete rollout is provided in the supplementary video.


## 7. Related Work

### 本章角色

Related Work 不按论文逐篇罗列，而是围绕本文的接口问题建立三条研究脉络。每一小节最后都要落回“现有工作没有在同一 action expert 下系统比较接口信息与上游误差”。

### 7.1 Data-Efficient Furniture Assembly

- 从长时程依赖、接触精度、数据昂贵和状态覆盖不足组织相关工作。
- JUICER 等工作用于说明家具拼装为什么需要 task decomposition、数据扩展或 staged learning。
- 本文的区别不是声称替代所有训练方法，而是在固定 imitation-learning action expert 的情况下研究中间 condition。
- baseline 表述使用“prior multitask methods on FurnitureBench”或具体机制，不在核心贡献中直接把某一论文名称作为唯一对手。

### 7.2 Multitask Policy Conditioning

- 按 condition 所提供的信息分组：language/task identity、skill token、goal image、low-dimensional command。
- 比较这些方法是在告诉 policy “做什么”、提供 goal observation，还是定位“在哪里做”。
- 落到本文 gap：缺少在同一多任务、长时程 action expert 中对 spatial-only、semantic-only 和 combined interfaces 的受控比较，也缺少对不准确上游 prediction 的统一压力测试。

### 7.3 Keypoints and Visual Prompts for Robot Control

- KITE 说明“2D keypoint + finite skill library”可以连接语义 grounding 与执行。
- 本文的 GP+skill 提供相似的信息结构，但使用共享 DiT action expert，并在家具拼装中比较 clean/noisy/actual-VLM 表现。
- ATM 等 point/trajectory representation 工作用于说明 image-space target 的可解释性和行为诊断价值，不把 learn-from-video 的 motivation 搬到本文。
- 以 TAGPoint 收束：保留 image alignment，同时用颜色承载比固定完整 skill vocabulary 更粗粒度、可设计的 action cue。

## 8. Discussion and Limitations

本文的结果表明，image-aligned target 能够在 VLM 与连续控制之间形成紧凑、可干预的接口，但当前结论仍有三项边界。首先，下游仅测试了 DiT action expert；尽管本文构建的评测 pipeline 将上游 condition generator 与下游 policy 解耦，能够即插即用地替换两侧模型，现有结论尚未在更多或更强的控制架构上验证。其次，TAGPoint 面向夹爪操作，以颜色编码 coarse gripper-action cue。RGB 空间原则上可容纳 $256^3$ 种编码，但表示容量并不等同于可学习性；未来仍需针对不同构型的 end effector 设计并验证更丰富的 action cue。最后，当前训练数据与任务规模仍然有限，在更大、更多样的操作数据上进行预训练，是检验接口排序与噪声鲁棒性是否能够继续成立的重要方向。

## 9. Conclusion

本文系统研究了 VLM 应向共享 action expert 传递何种条件信息。统一比较表明，显式二维 target 是最稳定有效的接口成分，coarse gripper-action cue 可进一步改善困难任务，explicit depth 有助于恢复二维条件在三维空间中的含义。含噪引导训练进一步提高了强扰动下的任务成功率；真实 VLM 评测则验证了 image-space target 与 coarse action cue 在结构化上游误差下仍然有效。TAGPoint 将二者整合为紧凑、图像对齐的中间表示，并在扩大的 AutoMate 任务集合和成功的真机 rollout 中保持可用。总体而言，这些结果为 VLM--action expert 双系统的中间接口选择提供了可测量的设计依据。

## 10. 主文图表及其论证职责

| 顺序 | 固定内容 | 放置位置 | 唯一要表达的结论 | 状态 |
|---|---|---|---|---|
| Figure 1 | 家具拼装难点、接口选择边界、condition taxonomy、VLM→TAGPoint→DiT pipeline | Introduction | 上游应把已完成的语义与目标定位决策结构化地传给下游；本文因而聚焦以 2D target 为核心的接口，并以 TAGPoint 连接视觉 grounding 与连续控制 | 结构固定，待加入 text/3D 灰色排除分支、替换真实帧并补全全部 interface |
| Table 1 | five-interface information taxonomy | §2.2 | 明确区分 skill label、粗粒度 action mode、二维目标和末端旋转 | 已有；语义列保留 Skill label/Coarse mode，其他信息列使用 ✓/— |
| Table 2 | clean complete-task interface × modality comparison | §4.1–4.2 | GP 提供一致增益；coarse gripper-action cue 取得最高 overall mean；depth 主要帮助 conditioned policies 与困难任务 | 已有 RGB/RGB-D 相邻行矩阵；RGB-D 单元标注 $\Delta_{\mathrm{depth}}$ |
| Figure 2 | guidance-noise training robustness curves | §4.1–4.3 | noisy training 在 clean-performance trade-off 下提高 high-noise complete-task SR，并改变 FSIB 中的 endpoint accuracy、behavioral displacement 与 directional response | 四个 panels：complete-task SR、$E_{\mathrm{GT}}$、$\Delta x$、$G$ |
| Table 3 | FSIB train-noise × eval-noise endpoint responses | §4.1–4.3 | $E_{\mathrm{GT}}$ 与 $\Delta x$ 支撑局部鲁棒性，$G$ 区分不同噪声训练所形成的行为响应 | 已有；按各 evaluation noise level 分别报告 $E_{\mathrm{GT}}$、$E_{\mathrm{input}}$、$\Delta x$、$G$ |
| Table 4 | actual-VLM system success | §4.4 | 真实 VLM 能驱动完整系统；TAGPoint 是 point-based interfaces 中最高观测结果 | 已有；system-level descriptive comparison |
| Table 5 | FurnitureBench+AutoMate joint training | §5.1 | compact spatial targets 在 ID90/OOD10 中保持有效，但对原 FurnitureBench 的 transfer/interference 取决于 condition | 已有 |
| Figure 3 | physical one-leg front-camera guidance sequence | §5.2 | 展示 TAGPoint 的图像对齐目标如何随阶段切换；定性示例，不代表完整任务成功 | 已有 PDF；scripted guidance，非 VLM |
| Real-world quantitative display（待编号） | condition comparison + VLM end-to-end evaluation | §5.2 | 分别验证真实系统中的 interface ordering 与完整 VLM→policy 可行性 | 待实验 |

### 附录内容分流

- FurnitureBench success-predicate 对照表：逐任务列出修改前后的位置容差、被忽略的装配轴旋转、非轴向旋转容差、连续确认帧数及适用零件对；
- 四个 Place stages 的细化结果；
- clean-train/noisy-eval 的多接口 stress test、pooled success 与 task-wise success；
- task × position/orientation/total tracking dense grid，以及 noisy skill-level success 与 tracking；
- FSIB 的 task/stage breakdown、$P(G>0)$ 与后续 dead-zone response categories；
- VLM position-equivalent noise anchor table 与 calibration 公式；
- 网络、训练、数据、随机化与真机硬件细节；
- representative failure cases。

Low-train→Med-eval 的旧空间随机化结果不进入当前主论证链。其样本量较小、成功率整体接近零，最多作为附录 failure-boundary observation，不能恢复为独立的“space generalization”主章节。

## 11. 章节之间的连接句

这些句子用于保证论文不是若干实验的拼接，英文正文可在扩写时据此改写。

- **Introduction → Setup：**为比较中间接口本身，我们固定任务数据、action expert 和优化设置，只改变传递给策略的条件信息。
- **Setup → Clean comparison：**在统一实验基座上，我们首先检验每种接口在准确引导下能为完整装配提供多少有效信息。
- **Clean comparison → Skill analysis：**完整任务成功率复合多个依赖阶段，因此下一步定位 condition 收益具体发生在哪些 manipulation skill。
- **Clean chapter → Robustness：**clean oracle guidance 证明接口在预测正确时有用，但真实 VLM 不可避免地产生 target error，因此下一步检验 guidance-noise training 能否提高下游鲁棒性。
- **Robustness outcome → Behavioral mode：**更高的 complete-task SR、更低的 $E_{\mathrm{GT}}$ 和更小的 $\Delta x$ 证明性能退化被压缩，但不能区分 policy 如何使用 guidance；$G$ 进一步揭示不同训练噪声对应的行为响应。
- **Controlled robustness → Actual VLM：**受控 train-noise × eval-noise matrix 给出 action expert 的 performance 与 behavioral response envelope，真实 VLM 评测则检验有偏、各向异性和非高斯误差下的完整系统表现。
- **Robustness → Scale/real world：**三个仿真任务中的闭环证据仍不足以建立外部有效性，因此进一步改变任务规模与系统域。
- **Results → Discussion：**在上述证据范围内，最后讨论为什么空间与语义信息互补、何时应选择 richer interface，以及结论在哪些条件下停止成立。

## 12. Claim--Evidence Map

| 主张 | 直接证据 | 当前强度 | 正文写法边界 |
|---|---|---|---|
| 空间 target 与 coarse gripper-action cue 互补 | Table 2 中 no condition→GP→TAGPoint 的 RGB-D 对比 | 支持，且 TAGPoint overall mean 最高 | 写“coarse cue further improves harder tasks”，不写所有任务均提高 |
| depth 帮助策略解释二维 condition | Table 2 的 interface-matched RGB/RGB-D 对比 | 支持；conditioned overall gain 大于 no-condition，增益集中于 round-table/lamp | 写 depth helps recover task-relevant 3D geometry，不写二维点本身包含 metric depth |
| 二维 target 的收益最清楚地位于高空间精度动作 | Figure 2 与四个 Place stages | 支持，属于 diagnostic | 写 Place 差异，不写所有 spatial skill 都提升 |
| TAGPoint 是推荐的 point interface | clean、VLM-window、actual-VLM 64/108、AutoMate ID 65.1% | 多来源一致但优势小 | 写 recommended among studied point interfaces，不写 universally best |
| guidance-noise training 提高 task-level 与 local robustness | Figure 2 的 complete-task SR、$E_{\mathrm{GT}}$、$\Delta x$；Table 3 的逐噪声数值 | 支持 average/worst-case 与局部响应改善；当前为单 checkpoint/condition | 写 robustness--clean performance trade-off，并说明收益主要由 round-table 驱动；不写所有任务一致改善 |
| 不同训练噪声形成不同 guidance-response profiles | Table 3 的 $G$ 与 $\Delta x$ | 方向性证据，当前 $m=1$ 且 $P(G>0)$ 接近 50% | 区分较小训练噪声下的 response suppression 与较大训练噪声下更正向的 target response，不写已识别内部 reliability gating |
| 真实 VLM 可驱动完整 pipeline | Table 4 complete-task success | 系统级支持 | no-VLM/VLM 非单变量 paired causal ablation |
| 接口可扩展到更大任务集合 | Table 5 的 AutoMate ID90/OOD10 + joint FB | 支持有限 task-instance scale | AutoMate 主要检验 assembly identity，不写完整五-skill 跨环境 transfer |
| 接口可迁移到真实系统 | 待完成的真机 condition comparison 与 VLM end-to-end 定量表；Figure 5 只说明接口形式 | 待实验 | 结果出来前不进入最终 claim |
| condition 在没有 depth 时仍有效 | RGB × all-condition sweep | 待实验 | 在结果出来前只写 research question 与 protocol |

## 13. 当前待补输入与写作优先级

### 高优先级：会改变主文结论或固定 display

1. RGB-only × 全部 conditioning interfaces 的多 seed 结果；决定 Table 2 是否改为 RGB/RGB-D 双 panel，以及 depth 与 condition 的关系如何表述。
2. 真机 condition comparison 与 VLM end-to-end 结果；用于第 5.2 节的独立定量 display，不让已有的定性 Figure 5 承担成功率证据。
3. Figure 1 的真实家具帧、完整 condition taxonomy 和最终版式。

### 中优先级：补足可复现性和统计严谨性

1. observation/action dimensions、demonstration 数、stage 定义、训练 schedule；
2. 各表的 confidence interval 或 seed-level machine-readable source；
3. 真机相机、RealSense depth→Prompt Depth Anything preprocessing、控制频率与 success criteria。

### 低优先级：不应阻塞当前正文

1. action-conditioned latent feature gap；当前 success、skill analysis 和 tracking 已直接评价行为，不需要把 latent metric 放入主文。
2. 单独的 WAFT→depth 仿真；除非真机结果表明 depth domain gap 是主要失败来源，否则真实系统验证已提供更直接证据。
3. Low→Med 空间随机化旧实验；统计量不足以承担独立主张。

## 14. 下一轮修改建议

建议按以下顺序逐章讨论，而不是立即全文扩写：

1. 先确认 Introduction 的五段漏斗和三项 contribution 是否准确；
2. 再锁定第 3 章 Table 2 如何容纳 RGB-only 全 condition sweep；
3. 随后逐段扩写第 3、4 章 Results，因为它们决定 Discussion 和 Conclusion 能说多强；
4. 最后补 Related Work、Discussion、Conclusion，并依据真机实验状态更新摘要中是否出现 real-world claim。
