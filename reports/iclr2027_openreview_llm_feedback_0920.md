# ICLR 2027 OpenReview LLM Feedback：整理与原文归档

- 稿件：*What Should a VLM Tell an Action Expert? Comparing Conditioning Interfaces for Long-Horizon Furniture Assembly*
- OpenReview：[投稿页面](https://openreview.net/forum?id=RrtVArFYZs)，forum ID `RrtVArFYZs`。
- 原始材料：`D:\SystemFolders\Download\What Should a VLM Tell an Action Expert_ Comparing Conditioning Interfaces for Long-Horizon Furniture Assembly _ OpenReview.html`（本地网页快照，保存于 2026-09-20 14:04）。
- 反馈记录：`LLM Feedback by Program Chairs`，note ID `megElofNTi`，页面显示时间为 20 Sept 2026, 04:45；另有此前的处理通知，note ID `1b8Fh1bxkR`，页面显示时间为 19 Sept 2026, 19:56。页面没有注明上述时间的时区。
- 性质：这是通过 Google Paper Assistant Tool (PAT) 生成并发布的 **LLM feedback**，不是匿名审稿人的正式评审、评分或录用决定。下文的中文整理是对反馈的归纳；附录 A、B 保留两条记录的完整英文正文，Markdown 转换仅改变 HTML/MathJax 排版。
- 原文结构：5 条 strengths、8 条 weaknesses、5 个论文区段下的 26 条主要问题与 23 条 minor corrections；其中多处意见重复。

## 核心判断

反馈肯定了论文从干净标注、多技能完成率、受控扰动、真实 VLM 到跨任务集训练的分层实验设计，也认可将“高层语义—低层控制”之间的信息接口作为研究问题。最需要处理的不是再强化 TAGPoint 的新颖性措辞，而是让**推荐结论严格匹配现有证据**：反馈引用的真实 VLM 结果中，TAGPoint 为 64/108、GP 为 63/108，相差仅一个 rollout；6D grasp 为 68/108。与此并列的风险是正文把尚未完成的真机定量评测写成了已验证结果，以及方法、附录、参考文献和指标定义尚不完整。这些是反馈提出的审稿风险，并非本文已独立复核的事实；修改前应对照当前论文版本与原始实验记录逐项核查。

## 修改登记说明

下面是**内部任务清单，不是正式审稿回复**。PAT 没有给出 Major/Minor Revision 决定；P0/P1/P2 是按本文证据链制定的工作优先级，不是 OpenReview 评分，也不表示反馈中的每个“consider”都必须做新实验。P0 表示当前主张或可复现性有直接缺口，需要补证据或同步收窄主张；P1 表示能显著增强比较公平性与机制解释；P2 表示可选扩展或局部呈现修正。所有复选框初始均为未核验，不把“已列计划”当作“已完成”。

为避免总体 Weaknesses 与逐章节意见的重复，下文用 `M1–M6`、`C1–C5`、`N1–N5`、`S1–S5`、`A1–A5` 分别指附录 A 中方法、clean/skill、noise/VLM、scale/physical、supplement 五组 *Potential Mistakes and Improvements* 的原序号；`弱点 1–8` 指总体 Weaknesses。各组 *Minor Corrections and Typos* 在写作 P2 清单中逐项列出。一个原始意见同时要求实验和文字修改时，会在两部分各登记一次。

## 一、写作、方法报告与结果呈现

### P0：先使论文主张与现有证据一致

- [ ] **W01｜真实 VLM 下的 TAGPoint 排名与推荐依据**（弱点 1；N1；S4）。统一核查摘要、引言贡献、真实 VLM 结果、Discussion 和 Conclusion：TAGPoint `64/108` 对 GP `63/108` 只能称观测上接近，不能称统计可分的优胜；uncolored 6D grasp `68/108` 为该表最高值，不能用 colored grasp 的下降替代对它的讨论。分任务/阶段报告 6D 的收益与上游误差；如仍推荐 TAGPoint，应明确依据是接口紧凑性、clean/oracle 协同、受控扰动稳定性与 AutoMate ID 结果的综合权衡。对应实验/分析 E03、E04。
- [ ] **W02｜真机证据与贡献措辞**（弱点 6；S1）。若尚无完整任务的真机闭环定量结果，把当前单条 scripted-guidance 图明确标为定性可运行性演示；修正 Introduction、章节标题、图注、Limitations、Conclusion 中所有“已完成真机 VLM 评测”的措辞。若保留真机验证作为贡献，须等待 E05 的结果再写。
- [ ] **W03｜完整的模型、数据和评测参数**（弱点 8；M2；N4；A2）。填充 DiT 层数、hidden/MLP 维度、head 数、视觉特征池化或 token 化、RGB-D 输入、观察/预测/执行 horizon、扩散训练 schedule、DDIM 步数、优化器与训练设置；写清 VLM backbone、参数量、输入分辨率、微调方案、训练超参数和推理延迟。补齐数据/任务、真机硬件与控制、评测协议和失败案例附录；不能保留“详见附录”但对应附录为空。
- [ ] **W04｜接口定义、跨视角几何与绘制实现**（M1、M3、M4）。核对实际代码：front 点是否只绘制在 front 图，wrist 是否不绘制或经深度/外参/手眼变换重投影，随后修正公式。把 colored grasp 作为正文中实际评估的额外变体明确定义，在接口表中交代其信息和颜色映射，并统一“五种主接口＋一个着色 grasp 消融”或“六种被评估条件”的数量口径；给出 GP/TAGPoint 的点形、半径、RGB、透明度，以及 6D grasp 的姿态图元、投影方程和线宽。若未测透明 marker，就不要声称遮挡影响已被排除；参见 E15。
- [ ] **W05｜追踪指标可复现**（A1；N 组 minor 5）。定义 `Total Error` 的位置项、旋转项、归一化/权重、合成公式及单位；核对正文和 Figures 8/12 的数值是否由该公式得到。若无法为混合单位给出可解释定义，应删除或拆成 position/orientation 两项。
- [ ] **W06｜噪声曲线的解释边界**（N3；A4）。距**被扰动的显示点**变大不证明 policy 在跟随点。将“policy 响应点”“较大噪声仍稳健”等机制语句改为与真实目标距离、任务成功率所能支持的表述；区分零均值各向同性合成扰动和具有偏置、各向异性、长尾的真实 VLM 残差。E02 和 E10 若完成，再据结果讨论阶段性 cue 使用。
- [ ] **W07｜真实 VLM 的失败口径**（N2、N4）。明确 structured output 无效时是否立即终止、失败计入哪个条件，以及 VLM 的 skill 分类、点位、旋转预测与 policy 执行如何分别统计。不能把 GP+skill 的真实 VLM 下降直接归因为 skill 误分类；需 E01/E03 支撑，或保留为待检验解释。
- [ ] **W08｜主表与噪声图的比较口径**（C5；N5）。在 Table 2/Table 3、Figure 4 和评测协议中分别列出训练 seeds、每任务 rollout 数、独立重复单位、历史/补充数据 lineage、是否配对初始状态、剔除历史 replicate 的理由、各噪声等级样本量及统计区间。若 E04/E06/E13 未完成，不把几个百分点差异写成稳定排名。
- [ ] **W09｜规模与分布外主张**（S2、S3）。分开解释 AutoMate ID、单个 held-out `00755` 和返回 FurnitureBench 的保持/负迁移；当前一个资产、每条件 12 次不能支持跨几何排序。若多 held-out 评测尚未完成，把 OOD 结果称为 preliminary single-asset check，并如实讨论空间条件负迁移、RGB-D 正迁移；E09/E11 完成后再更新。
- [ ] **W10｜参考文献与声明**（S5；A2；S/A 组 minors）。补齐 FurnitureBench、AutoMate、Diffusion Policy、DiT、DDIM、ResNet-18、Prompt Depth Anything 以及实际讨论到的方法的可核验文献；完成 AI use、ethics、reproducibility、author contributions、acknowledgments 等现有空标题，或按会议要求处理，不能留空占位。

### P1：补全论证，不把分析推测写成因果结论

- [ ] **W11｜研究定位与相关工作边界**（弱点 2–4；S5）。把贡献定位为家具拼装中接口信息量、误差成本与部署取舍的受控比较，而非宣称首次提出视觉标点；讨论 MOKA、KITE、RT-Trajectory、CLIPort、PIVOT，以及 3D DP、VoxPoser、Diffusion-EDFs 和 Query-centric Diffusion Policy。区分“本文选择 2D image-space 接口”和“2D 普遍优于 3D”；后者若坚持，需要 E16 的直接比较。
- [ ] **W12｜TAGPoint 颜色的物理含义和机制边界**（M5、M6；C3；A5）。解释 Pick/Screw 与 Place/Push/Insert 的二类映射对应什么目标处动作，而非笼统称全部 skill 语义；说明 Push/Insert 的可能歧义。不能把 TAGPoint 相对 GP 的收益直接归因于“图像共址”，因为同时增加了 1 bit 语义。Screw 上 TAGPoint 恢复但没有旋转轨迹提示，因此同时讨论 mode disambiguation、上游进入状态等替代解释；Place 四个子阶段中三项 TAGPoint 低于 GP，不能声称颜色普遍改善放置定位。E08、E12 可检验这些解释。
- [ ] **W13｜skill 图和 Insert 的完整性**（C1、C2、C4）。Figure 2 加入 TAGPoint；报告 Insert 的进入/完成计数和完成率，若该分析中无法可靠统计则明确排除原因。对 Place/Screw 给出分任务、分 stage 的计数，说明 pooled `ΣC/ΣR` 受 policy-dependent stage-entry states 影响，只能作诊断而非独立 skill 因果效应；E12/E07 对应补分析与控制评测。
- [ ] **W14｜VLM 噪声标尺与误差分布**（A3、A4）。在 Appendix E.1 写清 Grasp-VLM p95-equivalent 的分位数计算与 2D→3D 映射，并在 Table 5 同列给出 p95 与 RMSE 对应值；说明合成高斯仅匹配误差量级，不等同于真实残差分布。若进行 E10，再补有方向偏置的结果。
- [ ] **W15｜AutoMate 负迁移机制的证据层级**（弱点 7；S2）。先检查 task/skill 构成、混合比例、分任务变化，再讨论“单步 Insert 偏置共享视觉编码器”是否只是合理假说。无 E09 的消融证据时，不把该机制写为已证实。

### P2：逐项完成 minor corrections 与呈现修订

- [ ] **W16｜公式、符号与局部措辞**（M 组 minors）。`unevitable`→`inevitable`（其余两组重复提出的同一 typo 一并处理）；避免 `v_t` 图像纵坐标与 `v∈{f,w}` 视角索引重名；清除图像上标中多余的 `e`；修正 action 符号帽号位置；删去 “overall … overall” 重复；解释或删除没有上下文的 “earlier single-task-collapse interpretation”。
- [ ] **W17｜表格、图例、交叉引用**（C、N、S、A 组 minors）。`Appendix 6/8` 分别改为正确的 Figure 6/8 或 Appendix E.2；Table 2 one-leg 次优 `87.04` 三个并列项按图注加下划线；修正 Figure 2 图注中断行的 `ΣC/ΣR`；补 skill-only Screw 的进入/完成分数；Figures 3/4/7/8/9/10 图例统一 `TAGPoint`；统一 `Round-table` 命名；Table 4 `FB overall (%)` 加单位，并定义 “paired/formal checkpoints”。
- [ ] **W18｜密集图可读性**（A 组 minor 4）。调整 Figures 8/10/11/12 的 tick、subplot 标题、类别轴和边距，核对 PDF 缩放后的可读性。

## 二、实验、重新评测与现有数据分析

本部分区分 `新评测`、`新训练`、`现有数据重分析`。当反馈给出“补实验**或**收窄主张”时，任务登记保留两个出口；不能因为登记了实验，就提前声称结果已经存在。

### P0：直接检验本文的上游误差与部署结论

- [ ] **E01｜语义错误 × 空间偏移联合扰动**（新评测；N2；弱点 5）。在固定 policy checkpoint 与配对初始状态下，分别改变点位偏移和 skill 误分类率，并设置两者联合错误；GP+skill 用五类错误，TAGPoint 测二类颜色错误。分别报告任务/skill 成功率与交互效应，而非用真实 VLM 总成功率反推语义错误原因。若不做，只能明确现有受控实验覆盖空间误差、不覆盖错误 skill。
- [ ] **E02｜验证策略是否真正使用 marker**（现有数据重分析，必要时新评测；N3）。先计算随噪声变化的末端到**真实目标**与到**显示目标**的距离，并按接近/接触阶段拆开；如果已有轨迹不足以判断，再在匹配初始状态下加入错误点、off-scene distractor 或撤去点的反事实。只有在动作变化与目标使用一致时，才能把 tracking 曲线解释为 cue utilization。
- [ ] **E03｜真实 VLM 错误与失败归因**（现有日志分析；N2、N4）。统计五类 skill 和二类 coarse mode 的 accuracy/confusion matrix、point/rotation 残差、非法 schema/解析失败率及相应终止数；按失败发生阶段区分 VLM、接口与 action expert。若原始日志缺字段，登记为需要补采集，不用估算填表。
- [ ] **E04｜真实 VLM 下的配对、重复比较**（新评测；N1、N5；S4）。重点比较 GP、TAGPoint、uncolored 6D grasp 和 RGB-D baseline：统一任务起始种子、rollout 预算、训练 lineage，尽可能使用多 policy seed，报告区间及逐任务结果，并分析 6D 在哪些阶段受益。若维持现有单 run 结果，结论只能是 TAGPoint 与 GP 观测接近，且该次 6D grasp 总体更高。
- [ ] **E05｜定量真机闭环**（新实验；S1；弱点 6，**仅当论文保留真机验证贡献时必需**）。分别做 scripted interface 的 condition 对照和真实 VLM→condition→DiT 完整闭环，预先定义任务、试次、完整任务成功、失败类型与深度/控制条件；不能用单条演示帧替代成功率。未完成则执行 W02 的降调方案。

### P1：提升主比较的公平性和机制可解释性

- [ ] **E06｜clean 主表统一 seeds、lineage 和 reset**（新训练/新评测；C5）。优先为 RGB/RGB-D 补与条件策略一致的独立训练种子，审计历史与新数据 lineage，所有条件使用配对初始状态；给出 per-seed 结果和区间。若无法统一，W08 要完整披露口径并避免小差距排名。
- [ ] **E07｜匹配的 Place/Screw 阶段入口状态**（新评测；C4）。从标准化仿真重置或缓存成功示范状态开始评估各 checkpoint，给出 stage-entry 状态分布、试次与完成率，以区分阶段动作能力和早期错误传播；这也是检验 C3 的 Screw 解释所需控制。
- [ ] **E08｜GP + 二值低维语义向量**（新训练/评测；M6）。保持与 TAGPoint 相同二类 coarse action 信息，但通过独立低维向量输入；与 GP、TAGPoint、GP+skill 配对训练和评测，隔离“新增语义量”与“颜色和位置共址”两种效应。若不做，W12 必须把共址机制写为假说。
- [ ] **E09｜联合训练的负迁移诊断**（现有结果重分析；必要时新训练；S2）。分 FurnitureBench 任务、skill 和训练来源量化干扰，检查 AutoMate 单步 Insert 占比、采样权重与 FB 保持率；若要证明数据配比或视觉编码器是原因，再做受控混合比/采样消融，而不是从 Table 4 的相关性直接定因。
- [ ] **E10｜真实残差形状的鲁棒性检查**（新评测，或仅收窄表述；A4）。保留当前零均值各向同性 sweep 作为量级测试；另用实测 bias、各向异性/长尾残差或固定方向偏置做受控比较，检验持续偏移是否比同 RMSE 随机抖动更难。若不做，只主张对指定合成噪声稳健。
- [ ] **E11｜多 held-out AutoMate 评测**（新训练/评测；S3）。至少扩大到反馈建议的 3–5 个不同 held-out 资产、每条件约 20–30 次；现有 [Train90/Test10 计划](automate_90_10_holdout_training_plan_0917.md) 预登记了 10 个测试任务和三训练 seed，但 2026-09-17 文档状态为“尚未启动”，结果不得预写。评测时逐资产报告，区分 held-out identity 与更强的几何 OOD。
- [ ] **E12｜补齐已有 rollout 的技能级证据**（现有数据重分析；C1–C3；A5；N1）。重画含 TAGPoint 的 Figure 2，交代 Insert，复核 Place 子阶段和 Screw 的准确计数；对 6D grasp 给出任务/阶段收益与失效，检查 TAGPoint 的整体收益是否主要来自避免 Screw 下降，而不是宣称所有 Place 子阶段均受益。
- [ ] **E13｜噪声曲线样本量与历史 replicate**（新评测或重分析；N5）。核查 n0–n4/Shuffle 两重复、n5–n7 三重复的来源和历史 replicate 不兼容标准；可补第三重复以统一 Figure 4 样本量，或以分层/分 seed 分析和图注透明呈现不均衡，不能把不同 N 的均值当完全同精度比较。
- [ ] **E14｜p95 噪声锚复算**（现有 VLM 误差重分析；A3）。用记录的逐样本误差重算 p95 分位、映射到每轴 3D σ 的步骤及数值，与 RMSE anchor 并列核对；对应 W14。

### P2：合理但不应自动扩张为本文必须完成的实验

- [ ] **E15｜颜色分组和 marker 可视化消融**（可选新训练/评测；M4、M5）。若论文主张当前二分颜色有独特操作学优势，可比较其他二分方式或五色编码；若主张 marker 不遮挡接触特征，可比较透明度/尺寸。否则只报告当前设计及其限制。
- [ ] **E16｜2D/3D 与外部层级方法直接 baseline**（可选新训练/评测；弱点 3、4）。3D target/point-cloud 接口或 Query-centric Diffusion Policy 的直接对照有价值，但反馈原话允许 *comparing or contextualizing*；当前任务聚焦 image-space 接口时，先通过 W11 清楚限定范围，不能无实验地宣称 2D 接口普遍优于 3D 或其他层级系统。

以上两个部分覆盖附录 A 的 **26 条逐章节主要意见**及其重复出现的总体 Weaknesses；23 条 minor corrections 按重复内容归并至 W05、W10、W16–W18。完成一项任务须核对实际文稿、图表或实验记录，再勾选；仅修改此登记表不代表论文本身已修订。

## 附录 A：LLM Feedback 原文（note `megElofNTi`）

OpenReview 标题：`LLM Feedback by Program Chairs`。页面显示时间：20 Sept 2026, 04:45。以下为保存网页中该 note 的完整正文，原有英文措辞、标题和条目顺序保留；公式从网页 MathJax 转为 Markdown 数学排版。

PATLibraryRunPipeline:

# HIGH LEVEL SUMMARY

------------------------------------------------------------------------

## Summary

This paper investigates the design of intermediate conditioning interfaces between an upstream Vision-Language Model (VLM) and a downstream continuous Diffusion Transformer (DiT) action expert for multi-task, long-horizon furniture assembly. Evaluated primarily on three multi-stage tasks in FurnitureBench (one-leg chair, round table, and lamp), the paper systematically compares five distinct conditioning interfaces: (1) a categorical one-hot skill condition, (2) an image-space 2D guidance point (GP), (3) their explicit combination (GP+skill), (4) a proposed Target–Action Guidance Point (TAGPoint) that embeds a binary coarse gripper action mode into the rendered point color, and (5) a projected 6D end-effector grasp annotation. Through a sequence of evaluations under clean scripted oracle guidance, controlled synthetic 3D spatial perturbations (0–192 mm), closed-loop execution with fine-tuned VLMs, and cross-dataset co-training across 99 industrial assembly tasks from AutoMate, the authors analyze the trade-offs between interface complexity, spatial precision, and resilience to perceptual upstream error. Their empirical findings indicate that 2D spatial targets provide pronounced improvements during high-precision placement phases, that discrete skill semantics complement spatial targets, and that TAGPoint offers a compact, image-aligned visual prompt that performs competitively under both synthetic perturbations and learned VLM guidance.

## Strengths

- The paper addresses a timely and practically significant challenge in embodied AI: characterizing the semantic-to-motor information bottleneck between slow, high-level vision-language reasoning and high-frequency continuous action generation in contact-rich manipulation.
- The experimental design is thoroughly structured across multiple diagnostic tiers, progressing logically from clean scripted oracle comparisons and skill-decomposed conditional completion rates to controlled continuous spatial perturbations and closed-loop execution with fine-tuned VLMs.
- The controlled perturbation analysis offers valuable diagnostic insights into policy behavior by decomposing complete-task success, stage-level completion, and displayed-target tracking compliance across calibrated noise levels.
- The cross-dataset scalability experiment jointly co-training policies on FurnitureBench and 99 AutoMate assembly tasks provides a broad perspective on multi-task generalization across diverse CAD mating geometries.
- The authors maintain commendable scientific transparency by openly acknowledging experimental nuances, such as non-matched stage-entry distributions, historical data lineages, and condition-dependent negative transfer during co-training.

## Weaknesses

- The empirical basis for recommending TAGPoint as the superior deployable interface over standard Guidance Points (GP) and 6D grasp annotations under real VLM predictions appears relatively narrow. In Table 3, under fine-tuned VLM guidance, TAGPoint achieves 64/108 (59.3%) while GP achieves 63/108 (58.3%)—an absolute difference of a single rollout across the entire evaluation suite. Furthermore, uncolored 6D grasp annotations achieve the highest overall success rate (68/108, 63.0%), leading TAGPoint by 3.7 percentage points overall and by 11.1 percentage points on the lamp task. Please consider qualifying the claims regarding TAGPoint's empirical superiority under real VLM guidance by framing it as achieving practical parity with GP while highlighting its compact multimodal formulation, and providing a deeper analysis of why 6D grasp guidance achieved higher task completion despite operating under higher upstream prediction error.
- The conceptual novelty of the proposed TAGPoint representation is somewhat incremental when contextualized within the broader literature on visual prompting, semantic keypoints, and visual trajectory overlays. The concept of communicating spatial affordances via 2D image-space prompts was previously established by MOKA (Reference Paper: MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting, 2024), while conditioning parameterized continuous skills on 2D visual keypoints was pioneered by KITE (Reference Paper: KITE: Keypoint-Conditioned Policies for Semantic Manipulation, 2023). In addition, encoding continuous or categorical auxiliary attributes via image-space visual prompt colors was demonstrated in RT-Trajectory (Reference Paper: RT-Trajectory: Robotic Task Generalization via Hindsight Trajectory Sketches, 2024), and decoupling semantic 'what' from spatial 'where' pathways was formalized in CLIPort (Reference Paper: CLIPort: What and Where Pathways for Robotic Manipulation, 2021). The authors are encouraged to explicitly discuss and position TAGPoint relative to these visual prompting and keypoint conditioning frameworks to clearly articulate its distinctive contributions.
- The decision to restrict visual guidance strictly to 2D image-space projections is treated as an architectural design choice without empirical benchmarking against established 3D visual-spatial policy conditioning representations. Prior works have demonstrated that contact-rich 6-DoF manipulation benefits substantially from grounded 3D coordinate representations, equivariant geometric modeling, or continuous 3D value fields, as seen in 3D Diffusion Policy (Reference Paper: 3D Diffusion Policy (DP3): Generalizable Visuomotor Policy Learning via Simple 3D Representations, 2024), VoxPoser (Reference Paper: VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models, 2023), and Diffusion-EDFs (Reference Paper: Diffusion-EDFs: Bi-equivariant Denoising Generative Modeling on SE(3) for Visual Robotic Manipulation, 2024). Comparing or thoroughly contextualizing 2D prompt conditioning against sparse 3D point-cloud or voxelized conditioning would help substantiate whether 2D prompts genuinely circumvent or merely defer 3D metric reasoning to downstream RGB-D backbones.
- The paper would benefit from comparing against or contextualizing with recent hierarchical VLM-to-diffusion assembly frameworks that specifically address multi-stage assembly on FurnitureBench, such as Query-centric Diffusion Policy (Reference Paper: Query-Centric Diffusion Policy for Generalizable Robotic Assembly, 2025). Benchmarking against or contrasting with such structured querying frameworks would clarify whether direct visual marker rendering offers operational advantages over structured latent query conditioning.
- The controlled perturbation experiments in Section 4.1 perturb continuous 3D coordinates and orientations while holding the discrete categorical skill label fixed to ground truth, which introduces an experimental blind spot. In real VLM deployment, upstream models generate coupled continuous localization offsets and discrete classification errors. This likely explains why GP+skill appeared robust across the synthetic spatial sweep (varying within 6.5 percentage points in Section 4.2) but suffered a severe 13.27 percentage point drop under real VLM deployment in Table 3 (falling to 50.0%). The authors might consider evaluating synthetic perturbations that inject categorical classification noise into the discrete skill condition alongside spatial jitter to systematically characterize policy tolerance to upstream semantic misclassification.
- There is an apparent discrepancy between the introductory contribution claims and the actual empirical status of the real-world robot evaluation in Section 5.2. Section 1 states that the authors 'implement and evaluate a complete VLM–TAGPoint–DiT pipeline for multitask furniture assembly, then test the interface under a larger set of assembly tasks and in a physical robot system.' However, Section 5.2 presents only three qualitative camera frames from a single rollout under scripted oracle guidance rather than closed-loop VLM prediction, explicitly noting that 'the selected frames do not establish full-task success,' while describing the quantitative physical protocol in the future tense and noting in Section 8 that 'real-robot evaluation remains planned.' Please consider harmonizing the introductory claims and section headings to clearly reflect that physical hardware experiments currently serve as a qualitative proof-of-concept for interface rendering, while quantitative closed-loop physical trials remain designated as future work.
- In the joint FurnitureBench and AutoMate co-training study (Table 4), co-training induces notable negative transfer on the original FurnitureBench tasks across all six spatially guided interfaces (e.g., GP drops by -6.17 pp, TAGPoint by -3.70 pp, and GP+skill by -10.49 pp), whereas the unguided RGB-D baseline experiences positive transfer (+10.65 pp) and outperforms all conditioned models post-training. The manuscript would be considerably strengthened by offering a mechanistic explanation for why spatial conditioning channels suffer degradation while unconditioned baselines benefit—such as discussing whether the single-step insertion distribution in AutoMate biases early visual feature representations away from sequential multi-skill execution.
- Several critical implementation and architectural parameterizations are omitted, and multiple appendix sections appear unpopulated. Section 2.3 states that 'Parameterization is detailed in the appendix,' yet Appendix A contains only two lines defining skill channels, while Appendices B, C, D, and F consist solely of empty headings. Essential reproducibility details—including DiT layer depths, attention heads, hidden dimensions, action chunk horizons (observation history length, prediction horizon, execution horizon), diffusion noise schedules, DDIM inference steps, and foundational VLM architectures/training hyperparameters—are currently missing. Furthermore, the scalar metric 'Total Error' reported in Section 4.2 and Figures 8 and 12 lacks a formal mathematical definition, weighting coefficients, and composite units.

## Potential Issues And Suggestions

### \[Problem Motivation, Conditioning Interfaces, and Action Expert Architecture\] (Pages: 1-4)

#### Summary

This segment (comprising Section 1, Section 2, and the beginning of Section 3, lines 000–215 on pages 1–4) outlines the problem formulation, conditioning taxonomy, and policy architecture for multi-task, long-horizon furniture assembly evaluated on FurnitureBench (`one_leg`, `round_table`, and `lamp` tasks). The paper proposes a hierarchical division of responsibilities: an upstream Vision-Language Model (VLM) performs natural language instruction understanding, stage decomposition, and 2D visual target grounding, while a downstream multi-view Diffusion Transformer (DiT) action expert generates continuous, closed-loop 3D motor trajectories from camera observations and robot proprioception.

Section 2.2 defines the conditioning interfaces across five primitive manipulation skills (`Pick`, `Place`, `Push`, `Insert`, `Screw`):

1.  **Skill condition**: a one-hot categorical vector ($`c_{t} \in {0,1}^{N}`$, with $`N = 5`$).
2.  **Guidance Point (GP)**: an image-space target coordinate ($`p_{t} = (u_{t},v_{t})`$) rendered into the RGB observation.
3.  **GP+skill**: an explicit combination of the 2D coordinate and the one-hot categorical skill vector.
4.  **Target–Action Guidance Point (TAGPoint)**: a 2D spatial coordinate whose rendered pixel color encodes a binary coarse gripper action mode ($`m_{t} = g(c_{t}) \in {0,1}`$), clustering `Pick`/`Screw` into one group and `Place`/`Push`/`Insert` into the other.
5.  **6D grasp annotation**: a projected target position and 6D end-effector orientation rendered into image space.

Section 2.3 defines the shared DiT action expert (Equations 1–2), which processes front- and wrist-view RGB-D streams using dual ResNet-18 encoders (incorporating depth as a zero-initialized fourth channel) and modulates DiT blocks via adaptive layer normalization (adaLN) to denoise continuous action trajectories. Section 3.1 introduces Table 2, presenting complete-task assembly success across these interfaces under clean scripted guidance.

------------------------------------------------------------------------

#### Potential Mistakes and Improvements

1.  **Dual-Camera Guidance Rendering Formulation and Cross-View Projection Ambiguity**

    - *Description:* Section 2.2 defines the visual target coordinate as a single 2D image coordinate $`p_{t} = (u_{t},v_{t})`$ (line 134) and formalizes visual rendering across views as $`{\overset{\sim}{I}}_{t}^{v,q} = R_{q}(I_{t}^{v},z_{t}^{(q)})`$ for $`v \in {f,w}`$ (line 150). In Equation (1) (line 159), both front and wrist views are processed as marked inputs: $`E_{f}({\overset{\sim}{I}}_{t}^{f,q},D_{t}^{f})`$ and $`E_{w}({\overset{\sim}{I}}_{t}^{w,q},D_{t}^{w})`$. However, in Section 4.3 (lines 433–434) and Figure 5, VLM target predictions are generated and evaluated specifically with respect to the front-camera image.
    - *Potential Concern:* The mathematical formulation does not state how $`{\overset{\sim}{I}}_{t}^{w,q}`$ is computed for the moving wrist-mounted camera when guidance is produced by a 2D VLM. If the upstream VLM outputs a 2D coordinate $`(u_{t},v_{t})`$ in the front camera, projecting this target into the wrist view requires unprojecting via depth and applying robot hand-eye kinematics and camera extrinsics. This would contradict the primary design rationale of avoiding upstream 3D metric reconstruction (lines 079–083). Alternatively, if the wrist view remains unannotated ($`{\overset{\sim}{I}}_{t}^{w,q} = I_{t}^{w}`$), the symmetric notation in line 150 and Equation (1) is inaccurate.
    - *Suggested Improvement:* Explicitly state whether the rendering operator $`R_{q}`$ operates strictly on the front view ($`v = f`$) with the wrist view remaining unprompted, or specify the exact geometric projection and extrinsic transformations used to render markers into the wrist-camera stream.

2.  **Omission of Implementation Parameters and Incomplete Appendices**

    - *Description:* Section 2.3 states that *"Demonstrations, action-expert capacity, horizons, and optimization are held fixed across interfaces; only the supplied condition changes. Parameterization is detailed in the appendix"* (lines 166–168). However, Appendix A (lines 646–647) contains only two lines defining the 5-skill vocabulary, while Appendices B, C, and D (lines 648–654) consist entirely of empty section headings.
    - *Potential Concern:* Key architectural and experimental hyperparameters necessary for independent reimplementation are missing from the manuscript, including:
      - DiT architecture dimensions (transformer layer count, hidden dimension, attention heads, and MLP expansion factor);
      - Action chunking horizons (observation history length $`T_{obs}`$, prediction chunk horizon $`T_{p}`$, and receding-horizon execution steps $`T_{a}`$);
      - Diffusion parameters (training noise schedule $`\beta`$, number of training diffusion steps, and DDIM sampling steps during inference);
      - Training configuration (optimizer, learning rate schedule, weight decay, and batch size);
      - Visual feature extraction details (whether ResNet-18 feature maps are globally average-pooled into a 1D vector before conditioning or retained as spatial tokens).
    - *Suggested Improvement:* Populate Appendix A with a dedicated hyperparameter table detailing the DiT policy architecture, diffusion schedule, and training settings.

3.  **Taxonomy Inconsistency Regarding the Unintroduced "Colored Grasp" Interface**

    - *Description:* The Abstract (line 021), Introduction (line 084), and Section 2.2 (line 139) state that the paper systematically compares *five* conditioning interfaces, as summarized in Table 1 (Skill condition, GP, GP+skill, TAGPoint, and 6D grasp annotation). However, beginning in Table 2 (line 204) and continuing through Tables 3 and 4 as well as Figures 3, 4, 7, and 8, a sixth condition—`RGB-D + colored grasp` (also labeled `grasp-part-colored`)—is reported.
    - *Potential Concern:* The information content, visual rendering specifications, and theoretical motivation for `colored grasp` are missing from the methodology in Section 2.2 and Table 1. While a reader can infer that it combines 6D grasp geometry with the color-coding scheme of TAGPoint, omitting it from the formal interface definition creates an internal discrepancy regarding the scope of the study.
    - *Suggested Improvement:* Formally define `colored grasp` in Section 2.2 and include it in Table 1, specifying how the binary semantic color is mapped onto the projected 6D pose glyph.

4.  **Underspecification of Visual Rendering Operator $`R_{q}`$ for Point and 6D Grasp Interfaces**

    - *Description:* Section 2.2 defines visual rendering abstractly via $`{\overset{\sim}{I}}_{t}^{v,q} = R_{q}(I_{t}^{v},z_{t}^{(q)})`$ (line 150). For the 6D grasp annotation, lines 088–089 state only that it *"renders a projected target position and end-effector orientation in the image."*
    - *Potential Concern:* Downstream policy representations directly depend on the rendered visual primitives. For point-based interfaces (GP and TAGPoint), the text omits marker radius, drawing geometry (e.g., solid circle vs. Gaussian blob), and alpha blending/opacity. For the 6D grasp annotation, the paper does not specify the geometric primitive used to render 3D orientation $`r_{t} \in \mathbb{R}^{6}`$ in 2D (e.g., coordinate axes, projected gripper wireframe, directional arrows, or bounding boxes) nor the projection parameters. Additionally, in tight-clearance assembly tasks (such as peg insertion or screw threading), rendering opaque glyphs directly over the interaction site risks occluding high-frequency contact features (such as chamfers, hole edges, or threads) required for closed-loop visual servoing.
    - *Suggested Improvement:* Provide formal rendering specifications for $`R_{q}`$ across point markers (diameter, color values, alpha blending) and 6D grasp annotations (geometric primitive, projection equations, line thickness). Clarify whether marker transparency was evaluated to avoid feature occlusion.

5.  **Operational and Kinematic Rationale for Binary Skill Partitioning in TAGPoint**

    - *Description:* TAGPoint collapses the five assembly skills into a 1-bit indicator $`m_{t} = g(c_{t}) \in {0,1}`$, grouping `Pick` and `Screw` into one code and `Place`, `Push`, and `Insert` into the other (lines 087–088, 147–148).
    - *Potential Concern:* The text characterizes this partition as separating "coarse target-site gripper modes" (line 087). However, kinematically and dynamically:
      - `Insert` requires maintaining a rigid prehensile grasp while applying continuous axial forces into tight mechanical tolerances—properties functionally aligned with `Screw` and `Pick`.
      - `Place` typically terminates in part release (gripper opening).
      - `Push` is a non-prehensile interaction executed with a closed or rigid gripper. Bundling `Insert` with `Place` and `Push`, while isolating it from `Pick` and `Screw`, lacks an explicit operational or physical justification. Furthermore, in Section 3.2 (lines 267–270), GP-based policies suffer an acute drop during screwing (pooled completion falls from 90.77% to 78.29%). Pairing `Screw` with `Pick` may contribute to ambiguity between grasping an unattached object and executing threaded rotation.
    - *Suggested Improvement:* Provide the functional or kinematic rationale behind grouping `Pick`/`Screw` versus `Place`/`Push`/`Insert`. Discuss whether alternative semantic clusterings (e.g., prehensile vs. non-prehensile) or assigning distinct colors to all five skills were evaluated.

6.  **Conflation of Information Content and Representation Medium in TAGPoint**

    - *Description:* Section 3.1 attributes the performance advantage of TAGPoint over GP (+4.94 percentage points overall in Table 2) to its "compact, image-aligned representation" (lines 213–215).
    - *Potential Concern:* TAGPoint and GP differ along two dimensions simultaneously: the amount of semantic information (1 bit for TAGPoint vs. 0 bits for GP) and the communication medium (in-image pixel color vs. standard observation). Because the action expert already supports vector conditioning via $`\eta_{t}^{(q)}`$ (Equation 1), the experimental design does not isolate whether the performance gain arises from spatial co-location in the ResNet visual feature maps or simply from providing an additional 1-bit semantic prior to the DiT backbone.
    - *Suggested Improvement:* Consider discussing or evaluating a baseline that pairs a spatial GP with a 1-bit discrete vector in $`\eta_{t}^{(q)}`$ representing the coarse action group to cleanly decouple the spatial co-location effect from the added semantic bandwidth.

------------------------------------------------------------------------

#### Minor Corrections and Typos

- **Line 020:** "unevitable VLM prediction errors" $`\rightarrow`$ Change "unevitable" to "inevitable".

- **Lines 134 and 150:** Notation overlap with the symbol $`v`$: $`v_{t}`$ is used for the vertical image coordinate in $`p_{t} = (u_{t},v_{t})`$ (line 134), while $`v \in {f,w}`$ is used as the camera view index in $`{\overset{\sim}{I}}_{t}^{v,q}`$ (line 150). Using a distinct symbol for the camera view (e.g., $`c \in {f,w}`$) would avoid ambiguity.

- **Line 150 vs. Equation 1:** Notational discrepancy in image superscripts: line 150 defines marked RGB observations as $`{\overset{\sim}{I}}_{t}^{v,q} = R_{q}(I_{t}^{v},z_{t}^{(q)})`$, whereas Equation 1 (line 159) references $`E_{f}({\overset{\sim}{I}}_{t}^{ef,q},D_{t}^{f})`$ and $`E_{w}({\overset{\sim}{I}}_{t}^{ew,q},D_{t}^{w})`$ with an extraneous index character $`e`$. Standardize the superscript notation.

- **Line 159 (Equation 1):** Formatting artifact: the action symbol appears with a displaced accent as $`\hat{a}t`$ or $`a\hat{b}t`$ (\text{a\textasciicircum{}bt} \sim \pi\_\theta). Correct to standard notation (e.g., \$\hat{a}*t \sim \pi*\theta(\cdot \mid x_t^{(q)})\$).

- **Line 206:** "GP+skill attains the highest observed mean on each task and overall (63.27% overall)." The repetition of "overall" is redundant.

- **Line 208:** The phrase "these valid runs do not support the earlier single-task-collapse interpretation of observation-only policies" refers to an "earlier interpretation" that is neither cited nor introduced previously in the text. Providing clarifying context or a citation would improve readability.

### \[Clean Guidance Evaluation and Skill-Level Dissection\] (Pages: 4-6)

#### Summary

This segment comprises Section 3 ("What Information Should Condition the Action Expert?", pages 4–6), evaluating policy performance under clean, scripted oracle guidance across five conditioning interfaces (Skill-only, Guidance Point \[GP\], GP+skill, Target–Action Guidance Point \[TAGPoint\], and 6D grasp annotations) alongside observation-only baselines (RGB and RGB-D). The evaluation is conducted across three multi-stage FurnitureBench assembly tasks: *one-leg chair*, *round table*, and *lamp*.

In Section 3.1, complete-task success rates (Table 2) show that combining 2D spatial targets with discrete skill semantics (`RGB-D + GP + skill`) achieves the highest observed mean success ($`63.27`$), followed by the proposed deployable representation `RGB-D + TAGPoint` ($`57.41`$). Both outperform unconditioned observation baselines (`RGB-D` at $`51.39`$) and single-channel interfaces (`RGB-D + skill` at $`53.70`$; `RGB-D + GP` at $`52.47`$). Conversely, adding 6D grasp annotations yields lower overall completion ($`46.30`$–$`47.53`$), driven primarily by performance degradation on *round table* ($`14.81`$–$`22.22`$).

In Section 3.2, multi-stage task rollouts are decomposed into pooled conditional completion rates ($`\sum C/\sum R`$) across constituent manipulation skills (Figure 2). The authors find that spatial guidance provides its primary performance gain during high-precision *Place* operations (+6.38 to +9.53 percentage points over RGB-D), while unconditioned RGB-D baselines are already near saturation on *Push* ($`97.69`$) and *Pick* ($`98.31`$). Furthermore, spatial guidance alone (`GP`) exhibits a marked shortfall on contact-rich *Screw* operations ($`78.29`$ vs. $`90.77`$ for RGB-D), which is mitigated when coarse or fine action cues are restored (`TAGPoint` at $`88.81`$, `GP+skill` at $`88.09`$).

------------------------------------------------------------------------

#### Potential Mistakes and Improvements

1.  **Omission of the Core Proposed Interface (TAGPoint) from Figure 2**

    - *Description:* TAGPoint is introduced in Section 1 and Section 2.2 as the central deployable conditioning interface proposed in this work, designed to unify spatial coordinates and coarse action modes into an image-aligned visual prompt. However, Figure 2 (*Skill-level changes relative to RGB-D*) plots conditional completion deltas for only three interfaces: `Skill`, `GP`, and `GP+skill`.
    - *Potential Concern:* While pooled completion rates for TAGPoint are cited in the body text for *Place* ($`80.15`$, line 260) and *Screw* ($`88.81`$, line 268), omitting TAGPoint from Figure 2 prevents direct visual comparison of the proposed interface against pure spatial guidance (`GP`) and the full-skill reference (`GP+skill`) across all constituent manipulation primitives. In particular, readers cannot visually inspect whether TAGPoint maintains baseline execution on *Push* and *Pick*, or how its 1-bit coarse action cue affects the entire primitive spectrum.
    - *Suggested Improvement:* Include `RGB-D + TAGPoint` as a fourth bar within each skill group in Figure 2 to enable direct visual inspection of the proposed method alongside the baseline and reference interfaces.

2.  **Unexplained Omission of the `Insert` Primitive from Section 3.2 and Figure 2**

    - *Description:* Section 2.1 (line 125) and Appendix A (line 647) state that task stages instantiate five manipulation primitives: *Pick*, *Place*, *Push*, *Insert*, and *Screw* ($`N = 5`$). Furthermore, line 227 explicitly notes: *"We therefore aggregate completed and entered counts for each task-specific stage into five skill types and report pooled conditional completion, $`\sum C/\sum R`$."* However, Figure 2 only plots four skills (*Push*, *Pick*, *Place*, *Screw*), and the narrative in lines 254–273 discusses only these four. (`Insert` reappears later in the perturbation breakdowns in Figures 9–12).
    - *Potential Concern:* Tight-tolerance insertion is highlighted as a primary contact-rich challenge in the Abstract (lines 014–015) and Section 1. Omitting *Insert* from the clean oracle baseline evaluation leaves an empirical gap regarding whether 2D spatial point guidance aids, degrades, or remains neutral during peg-in-hole alignment and insertion stages, or whether *Insert* was excluded due to data sparsity or merged into *Place*.
    - *Suggested Improvement:* Report the conditional completion rate and sample counts for *Insert* in Figure 2 and Section 3.2, or explicitly state in the text why *Insert* stages were excluded from this specific breakdown (e.g., if only one task instantiates insertion stages or if sample counts were insufficient).

3.  **Incomplete Mechanistic Explanation for the Screwing Shortfall under Point Guidance**

    - *Description:* In lines 270–273, the authors hypothesize that `GP` underperforms on *Screw* because *"a point specifies an interaction site but not the rotation-dependent contact sequence needed for screwing."*
    - *Potential Concern:* `TAGPoint` also provides only a single 2D spatial coordinate in image space without continuous rotation, trajectory, or torque parameterization, yet its Screw completion rate reaches $`88.81`$ (matching `GP+skill` at $`88.09`$ and approaching `RGB-D` at $`90.77`$). The primary operational difference between `GP` and `TAGPoint` is a binary color tag distinguishing Pick/Screw from Place/Push/Insert. If the absence of a rotation-dependent trajectory specification were the primary mechanism for failure, a static binary semantic tag would not be expected to resolve the deficit. A plausible alternative explanation is multi-task policy capacity or attention contention: absent an explicit action mode or skill identifier, a policy conditioned solely on an unlabeled 2D point may over-attend to visual centering relative to the point target, suppressing the rotational motor primitive.
    - *Suggested Improvement:* Expand the discussion in Section 3.2 to address why a coarse binary color tag restores screwing performance despite lacking rotational parameterization, discussing multi-task feature contention and mode disambiguation alongside the interaction-site hypothesis.

4.  **Confounding Entry-State Distributions in Multi-Step Skill Completion ($`\sum C/\sum R`$)**

    - *Description:* In Section 3.2, conditional skill completion rates are computed by pooling completed stages over entered stages across closed-loop rollouts executed sequentially from task start.
    - *Potential Concern:* As the authors note in lines 228–230 and 274–279, later-stage entry states are not matched across policies. In sequential multi-stage manipulation, downstream skill success (such as *Screw*) depends directly on the physical state distribution inherited from upstream executions (e.g., grasp alignment during *Pick* or seating depth during *Place*). Furthermore, policies enter downstream stages with substantially different sample sizes (e.g., $`R = 195`$ entered Screw stages for `RGB-D` vs. $`R = 304`$ for `GP`). The observed drop in Screw completion for `GP` ($`78.29`$ vs. $`90.77`$ for RGB-D) could stem from accumulated geometric misalignments inherited from prior placement attempts rather than an intrinsic failure of the policy to execute screwing rotations from a 2D point.
    - *Suggested Improvement:* While the authors acknowledge this limitation as diagnostic, evaluating policy checkpoints on downstream skills (specifically *Place* and *Screw*) initialized from standardized, matched stage-entry state distributions (or cached successful demonstration states) would causally isolate skill execution from upstream compounding errors.

5.  **Sample Size Disparity, Mixed Data Lineages, and High Variance in Table 2**

    - *Description:* Table 2 aggregates two training runs for the unconditioned baselines (`RGB` and `RGB-D`; 72 rollouts per task, 216 total), whereas conditioned interfaces use three training runs (108 rollouts per task, 324 total). Furthermore, lines 194–196 and lines 218–221 acknowledge that Table 2 mixes historical and supplemental data lineages, that `GP` lacks a corresponding two-run comparison, and that evaluations do not use paired reset seeds.
    - *Potential Concern:* Several conditions exhibit substantial run-to-run standard deviations on *round table* (e.g., $`\pm 22.22`$ for `RGB-D + TAGPoint`, $`\pm 20.85`$ for `RGB-D + grasp`, and $`\pm 12.11`$ for `RGB-D + GP`). Citing multi-point margins in lines 211–215 (e.g., TAGPoint exceeding GP by 4.94 points overall) where differences fall within one cross-run standard deviation ($`57.41`$ vs. $`52.47`$) risks over-interpreting run-to-run sampling variance.
    - *Suggested Improvement:* Standardize evaluations across an identical number of independent training seeds ($`N \geq 3`$) trained strictly under the unified supplemental data lineage and evaluated with paired environment initializations, accompanied by formal statistical interval estimates (such as 95% Wilson score intervals on pooled rollouts) to substantiate statistical separability.

------------------------------------------------------------------------

#### Minor Corrections and Typos

1.  **Incorrect Appendix Cross-Reference (Line 264):**

    - The text reads: *"...and +18.10 for lamp bulb placement (Appendix 6)."* The document appendices are organized alphabetically (Appendices A–F). The data discussed refers directly to **Figure 6** on page 14 (*Place performance by assembly step*). Update the reference from `(Appendix 6)` to `(Figure 6)`.

2.  **Table 2 Formatting and Missing Underlines (Lines 198–204):**

    - The caption of Table 2 states that *"second-best results are underlined; ties are marked equally."* In the `One-leg (%)` column, the second-highest success rate is $`87.04`$, tied across three conditions (`RGB-D + TAGPoint`, `RGB-D + grasp`, and `RGB-D + colored grasp`). None of these three entries are underlined.

3.  **Figure 2 Caption Formatting (Lines 250–251):**

    - The mathematical expression for pooled conditional completion is broken across a line split as `($` and `\sum C / \sum R$)`, leaving an isolated opening parenthesis at the end of line 250.

4.  **Missing Explicit Trial Count for Skill-Only on Screwing (Lines 267–270):**

    - Lines 267–270 report exact entered/completed counts and percentages for RGB-D ($`177/195`$, $`90.77`$), GP ($`238/304`$, $`78.29`$), TAGPoint ($`262/295`$, $`88.81`$), and GP+skill ($`281/319`$, $`88.09`$). The exact fraction and percentage for the `RGB-D + skill` interface are omitted from the text narrative. Reporting the explicit fraction for `skill` would ensure consistent reporting across all benchmarked interfaces.

### \[Spatial Perturbation Robustness and End-to-End VLM Guidance\] (Pages: 6-9)

#### Summary

Section 4 (pages 6–9) examines the behavioral robustness and closed-loop execution of the proposed conditioning interfaces—spatial Guidance Point (GP), semantic skill conditioning, GP+skill, Target–Action Guidance Point (TAGPoint), and 6D grasp annotations—under imperfect upstream guidance across three FurnitureBench tasks (`one_leg`, `round_table`, and `lamp`). The evaluation is structured across three investigations:

1.  **Controlled synthetic perturbations (Section 4.1, Figure 3):** Policies trained on clean ground-truth guidance are evaluated under 3D Gaussian position perturbations (levels $`n_{0}`$ to $`n_{7}`$, with per-axis standard deviations $`\sigma \in {0,3,6,12,24,48,96,192}\text{~mm}`$ clipped to $`2\sigma`$) and coupled end-effector orientation noise (up to $`90^{\circ}`$ for grasp interfaces), alongside a categorical `Shuffle` condition across 108 rollouts per cell. Complete-task assembly success remains broadly stable across the numerical perturbation range (varying by $`+ 4.0`$ percentage points for GP, $`+ 0.7`$ for TAGPoint, and $`+ 3.7`$ for GP+skill).
2.  **Target-tracking compliance (Section 4.2, Figure 4):** End-effector distance to the displayed target is measured at the final valid control step of each stage. As the synthetic offset grows, tracking error relative to the displaced marker increases monotonically up to $`\approx 25\text{~cm}`$ at level $`n_{7}`$.
3.  **Closed-loop evaluation under learned VLMs (Section 4.3, Table 3):** Scripted oracle guidance is replaced with closed-loop predictions from fine-tuned Point and Grasp Vision-Language Models (VLMs) queried every eight environment steps across 36 rollouts per task. Prediction residuals are mapped to position-equivalent 3D Gaussian scales via camera-matched Monte Carlo calibration (Table 5). In downstream task completion, point-based interfaces achieve $`59.3`$ (TAGPoint) and $`58.3`$ (GP) compared to the unconditioned RGB-D baseline ($`51.4`$), while uncolored 6D grasp annotations achieve $`63.0`$.

------------------------------------------------------------------------

#### Potential Mistakes and Improvements

1.  **Empirical Justification for Recommending TAGPoint over GP and 6D Grasp Under Real VLM Predictions**

    - *Observation:* Across the Abstract (lines 030–033), Introduction (lines 111–114), Section 4.3 (lines 456–460), and Conclusion (lines 615–617), TAGPoint is highlighted as the primary recommended deployable interface, motivated in part by achieving the best performance among point-based interfaces under actual VLM guidance. However, in Table 3, `RGB-D + TAGPoint` completes 64/108 rollouts ($`59.3`$) while `RGB-D + GP` completes 63/108 rollouts ($`58.3`$)—an absolute difference of exactly one rollout across the 108-trial evaluation suite ($`+ 0.93`$). At the individual task level, TAGPoint and GP tie on `one_leg` ($`86.1`$), GP outperforms TAGPoint on `round_table` ($`44.4`$ vs. $`41.7`$), and TAGPoint exceeds GP on `lamp` by two rollouts ($`50.0`$ vs. $`44.4`$). Furthermore, uncolored `RGB-D + grasp` achieves the highest overall success rate among all evaluated conditions at $`63.0`$ (68/108 rollouts), leading TAGPoint by $`3.7`$ percentage points overall and by $`11.1`$ percentage points on `lamp` ($`61.1`$ vs. $`50.0`$).
    - *Potential Concern:* While line 460 explicitly notes that *"the margin over GP is one rollout and is not presented as statistically significant,"* characterizing TAGPoint as empirically superior under real VLM deployment remains insufficiently supported. A single-rollout margin is well within expected Bernoulli sampling variance ($`p \approx 0.88`$ via a two-tailed Fisher's exact test) and run-to-run policy training variance (Table 2 standard deviations reach up to $`\pm 22.22`$). In addition, dismissing 6D grasp guidance (lines 462–465) because its *colored* variant dropped to $`50.9`$ conflates orientation conditioning with color encoding; uncolored grasp achieved the highest task completion despite operating under substantially higher upstream spatial prediction error ($`106.54\text{~mm}`$ pooled equivalent $`\sigma`$ vs. $`63.44\text{~mm}`$ for Point VLM in Table 5).
    - *Suggested Improvement:* Qualify the recommendation of TAGPoint. Frame TAGPoint and standard GP as performing comparably in closed-loop VLM evaluation, clarifying that the primary justification for TAGPoint rests on its inductive compactness (combining spatial and coarse action cues into an image-aligned representation) and clean-oracle synergy (Table 2) rather than a demonstrated statistical separation under VLM predictions. In addition, provide a more balanced discussion of why 6D grasp guidance achieved superior downstream completion despite higher upstream prediction residuals, identifying which assembly phases (such as the asymmetric lamp components) benefit from orientation cues.

2.  **Decoupled Spatial vs. Semantic Perturbations Masking GP+skill Vulnerability**

    - *Observation:* In Section 4.1, the controlled perturbation study systematically sweeps continuous 3D spatial offsets ($`\sigma \in \lbrack 0,192\rbrack\text{~mm}`$) and orientations while holding the discrete skill condition $`c_{t} \in {0,1}^{5}`$ fixed to ground truth. In Section 4.2 (lines 414–420), `GP+skill` shows little degradation across the spatial sweep (varying within $`6.5`$ percentage points from $`n_{0}`$ to $`n_{7}`$, and achieving $`88.0`$ Place completion at $`n_{6}`$), leading the authors to conclude that *"its limitation is interface extensibility... not an empirically established lack of robustness."* Under actual VLM predictions in Table 3, however, `RGB-D + GP + skill` drops to $`50.0`$ (54/108), underperforming unconditioned RGB-D ($`51.4`$), GP ($`58.3`$), and TAGPoint ($`59.3`$), falling $`13.27`$ percentage points below its clean oracle performance ($`63.27`$, Table 2).
    - *Potential Concern:* In real deployment, an upstream VLM generates joint continuous spatial errors and discrete semantic misclassifications. Because the controlled perturbation study in Section 4.1 perturbed only continuous spatial coordinates without injecting discrete classification noise into $`c_{t}`$, it created an experimental blind spot. The sharp drop of `GP+skill` under real VLM guidance indicates that feeding an explicit one-hot skill vector into the policy introduces acute vulnerability when upstream semantic classification errs.
    - *Suggested Improvement:* Incorporate a controlled perturbation experiment that independently corrupts the discrete skill vector $`c_{t}`$ across categorical misclassification rates $`\epsilon \in \lbrack 0,1\rbrack`$ alongside spatial offsets. In Section 4.3, report the Point VLM's classification accuracy and confusion matrix for both the 5-way skill vocabulary and the 2-way coarse action grouping, and evaluate how frequently discrete semantic errors directly caused downstream assembly failures.

3.  **Mechanistic Interpretation of Target-Tracking Error vs. Policy Invariance**

    - *Observation:* In Section 4.1 (Figure 3), complete-task success rates remain virtually flat across perturbation scales up to $`\sigma = 192\text{~mm}`$ ($`n_{7}`$), with GP shifting by $`+ 4.0`$ percentage points and TAGPoint by $`+ 0.7`$. Concurrently, Figure 4 shows that end-effector tracking error measured against the *displayed* target grows monotonically to $`\approx 25\text{~cm}`$ at $`n_{7}`$. Lines 404–406 interpret this divergence as being *"consistent with the action expert responding to the supplied semantic-spatial cue, although it does not identify an internal attention or gating mechanism."*
    - *Potential Concern:* In precision assembly tasks with millimeter-level clearances (such as insertion and screwing), an end-effector tracking a prompt displaced by $`20\text{--}25\text{~cm}`$ cannot physically succeed. For the assembly to complete successfully at $`n_{7}`$, the robot's end-effector must physically converge to the true workpiece coordinates. Consequently, measuring distance relative to the artificially displaced prompt is geometrically bound to increase as the synthetic offset grows, even if the policy entirely ignores or overrides the visual marker in favor of natural RGB-D features and proprioception ($`I_{t},D_{t},s_{t}`$). Asserting that the growth in tracking error demonstrates that the policy is responding to the cue is conceptually conflicting with the fact that task success is maintained at the true assembly site.
    - *Suggested Improvement:* Clarify this interpretation. Rather than suggesting that the policy tracks the prompt under severe displacement, evaluate whether the action expert exhibits phase-dependent prompt attenuation—using the visual marker during initial approach but overriding it in favor of local geometric depth cues during terminal mating. Measuring end-effector distance relative to the *clean ground-truth assembly target* across $`n_{0}\text{--}n_{7}`$, or evaluating policy rollouts with off-scene distractor prompts, would confirm whether the policy actively utilizes the prompt under nominal noise or operates largely invariant to it under large offsets.

4.  **Missing VLM Architecture Specifications and Confounded Syntax-Failure Accounting**

    - *Observation:* Section 4.3 states that two VLMs (Point VLM and Grasp VLM) were fine-tuned on scripted trajectories to output skill labels, 2D coordinates, and 6D rotation representations, and notes in lines 428–429 that *"An invalid structured output terminates the rollout rather than invoking oracle guidance."*
    - *Potential Concern:* The manuscript does not specify the underlying foundation model backbone (e.g., PaliGemma, Qwen-VL, Florence-2), model parameter count, vision encoder resolution, fine-tuning strategy (full fine-tuning vs. LoRA), training hyperparameters, or runtime inference latency. Without these details, the experiments cannot be independently reproduced, and it is difficult to determine whether the prediction error scales in Table 5 reflect standard open-source VLM capabilities. Furthermore, because invalid syntax terminates the rollout, task failures in Table 3 conflate text parsing and schema formatting errors with physical control failures by the DiT action expert.
    - *Suggested Improvement:* Document the foundational VLM architecture, parameter count, fine-tuning configuration, and inference latency in Section 4.3 or Appendix E. Report the proportion of rollouts terminated due to malformed structured syntax across each condition in Table 3 to decouple syntactic failure from physical manipulation failure.

5.  **Asymmetries in Evaluation Budgets and Replicate Lineages**

    - *Observation:* In Section 4.2 (lines 322–323 and 395–397), tracking data for $`n_{0}\text{--}n_{4}`$ and `Shuffle` pool 72 rollouts per task across two replicates after *"excluding an incompatible historical replicate,"* whereas $`n_{5}\text{--}n_{7}`$ pool 108 rollouts across three replicates. Concurrently, in Table 3, the unconditioned `RGB-D (no VLM)` baseline pools 216 rollouts across two training runs (72 per task), whereas each VLM-guided condition evaluates a single training run across 36 rollouts per task (108 rollouts total) with unpaired starting states.
    - *Potential Concern:* Plotting continuous tracking curves in Figure 4 across varying sample sizes ($`N = 72`$ vs. $`N = 108`$) introduces uneven statistical weighting across noise levels. Furthermore, given the large run-to-run standard deviations documented in Table 2, comparing a single VLM training run against a pooled two-run baseline with unpaired resets introduces confounding from seed variance and episode difficulty, particularly when assessing narrow performance deltas.
    - *Suggested Improvement:* Standardize sample sizes across all perturbation levels in Figure 4 by evaluating compatible third replicates for $`n_{0}\text{--}n_{4}`$, and describe the criteria that rendered the historical replicate incompatible. For Table 3, evaluate multi-seed checkpoints or report confidence intervals (such as Wilson score intervals) to ensure fair system-level comparison against the baseline.

------------------------------------------------------------------------

#### Minor Corrections and Typos

- **Page 1, Line 020 (Abstract):** Typographical error: *"unevitable VLM prediction errors"* should be corrected to *"inevitable VLM prediction errors"*.

- **Figures 3, 4, 7, 8, 9, and 10 Legends:** The plot legends display `rgbd+colored GP`, whereas the main text, Table 1, Table 2, and Table 3 designate this interface as `TAGPoint` (or `RGB-D + TAGPoint`). Harmonizing the legend labels to `TAGPoint` across all figures would eliminate visual ambiguity.

- **Page 8, Line 411:** The text cites *"Appendix 8"*. Because the appendices are lettered A through F, this cross-reference should be corrected to *"Appendix E.2"* (or directly to Figure 8).

- **Page 9, Line 448 (Table 3 Header):** Table 3 lists `"Round table (%)"` without a hyphen, whereas Section 2.1 (line 124), Table 2 (line 197), and Table 4 use the hyphenated form `"Round-table (%)"`. Standardizing spelling across tables will improve consistency.

- **Page 8, Line 407 (Metric Definitions):** *"pooled position, orientation, and total tracking errors increase from 14.86 to 25.12 cm, 98.4 to 124.8◦, and 34.5 to 50.1, respectively."* Stating the mathematical formulation or composite units for the "total tracking error" metric would clarify its interpretation.

### \[Cross-Family Scalability, Physical Grounding, Limitations, and Conclusions\] (Pages: 9-12)

#### Summary

This segment comprises Sections 5 through 8 (pages 9–12), covering task scalability via joint multi-dataset training, preliminary physical hardware execution, related literature, limitations, and the paper's conclusions. In Section 5.1, the authors scale policy learning beyond three FurnitureBench tasks by co-training with 99 single-step assembly tasks from the AutoMate benchmark. They report in-distribution (ID) success across 1,188 rollouts per condition, out-of-distribution (OOD) performance on one held-out CAD assembly (12 rollouts), and retention/interference on the original FurnitureBench tasks (Table 4). Section 5.2 presents qualitative front-camera image frames from a single physical rollout of a one-leg assembly under scripted guidance (Figure 5) and outlines an evaluation protocol for planned quantitative physical experiments. Section 6 reviews related work spanning data-efficient assembly, multitask policy conditioning, and visual keypoints. Sections 7 and 8 provide a transparent accounting of empirical constraints—including checkpoint lineage disparities, un-matched skill entry states, negative transfer during co-training, and simulation-only validation—while synthesizing final recommendations for the Target–Action Guidance Point (TAGPoint) representation.

------------------------------------------------------------------------

#### Potential Mistakes and Improvements

1.  **Discrepancy Between Introductory Claims and Section 5.2 Real-World Evaluation**

    - *Context:* In Section 1 (lines 116–118), the third contribution states: *"We implement and evaluate a complete VLM–TAGPoint–DiT pipeline for multitask furniture assembly, then test the interface under a larger set of assembly tasks and in a physical robot system."* Furthermore, line 106 states that Section 5 examines whether findings extend *"to a larger set of assembly tasks and to a physical system."*
    - *Potential Concern:* In Section 5.2 (lines 528–564), no quantitative physical evaluation is presented. Figure 5 depicts three qualitative frames from a single execution where guidance comes from *"online scripted annotation rather than VLM prediction,"* and line 534 explicitly notes that *"the selected frames do not establish full-task success."* The experimental protocol for physical benchmarking is written entirely in the future tense (e.g., *"The quantitative physical study will first compare...", "We will then replace scripted guidance with VLM-predicted TAGPoints...", "The physical condition comparison and the end-to-end test will be reported as task-level successes... once completed"*). Both the Limitations (line 603) and Conclusion (line 620) explicitly state: *"real-robot evaluation remains planned."*
    - *Suggested Improvement:* To avoid overstating the empirical status of the work, align the contribution statement in Section 1 and the heading of Section 5.2 with the completed evidence. Clarify that physical deployment currently serves as a qualitative feasibility proof-of-concept for the policy-facing visual interface under scripted annotations, while closed-loop, VLM-driven quantitative physical evaluations remain designated as future work.

2.  **Unanalyzed Negative Transfer and Degradation Pattern in Joint AutoMate Co-Training (Table 4)**

    - *Context:* In Table 4 (page 10), policies are jointly trained across 3 FurnitureBench tasks and 99 AutoMate assembly tasks.
    - *Potential Concern:* Co-training produces an asymmetric transfer pattern across interfaces on the original FurnitureBench tasks ($`\text{FB~}\Delta`$). While unconditioned RGB-D gains $`+ 10.65`$ percentage points (rising from $`51.39`$ to $`62.0`$) and RGB-D+skill gains $`+ 6.48`$ pp (rising from $`53.70`$ to $`60.2`$), all six spatially guided interfaces experience negative transfer (GP drops by $`- 6.17`$ pp to $`46.3`$; TAGPoint drops by $`- 3.70`$ pp to $`53.7`$; GP+skill drops by $`- 10.49`$ pp to $`52.8`$; grasp drops by $`- 2.78`$ pp to $`43.5`$; colored grasp drops by $`- 6.79`$ pp to $`40.7`$). Consequently, after joint training, the unguided RGB-D baseline ($`62.0`$) outperforms every spatially guided interface on FurnitureBench. Although line 521 acknowledges that joint training produces *"condition-dependent positive transfer or interference on the original tasks,"* the manuscript does not analyze why spatial conditioning channels actively degrade while unconditioned baselines benefit.
    - *Suggested Improvement:* Provide a mechanistic analysis of this negative transfer. Specifically, discuss whether the composition of AutoMate (which contains exclusively single-step `Insert` operations) biases visual feature extraction in the shared ResNet-18 encoders toward peg insertion, thereby interfering with the multi-step reasoning (`Pick`, `Place`, `Screw`) required by FurnitureBench.

3.  **Statistical Power in Out-of-Distribution (OOD) Scalability Assessment (Table 4)**

    - *Context:* AutoMate OOD performance is evaluated on a single held-out CAD assembly (`00755`) using 12 rollouts per interface condition (Table 4, lines 486–488).
    - *Potential Concern:* On 12 rollouts, GP and TAGPoint achieve $`10/12`$ ($`83.3`$), RGB-D achieves $`9/12`$ ($`75.0`$), and GP+skill achieves $`8/12`$ ($`66.7`$). While lines 515–516 and line 601 appropriately note that *"these observations do not establish a cross-geometry ranking,"* evaluating a single part instance with $`N = 12`$ trials yields wide, overlapping binomial confidence intervals (e.g., $`10/12`$ has an exact $`95`$ Clopper-Pearson interval of $`\lbrack 51.6`$, heavily overlapping with $`9/12`$ at $`\lbrack 42.8`$ and $`8/12`$ at $`\lbrack 34.9`$). A single assembly instance cannot decouple shape-specific geometric clearance effects from genuine out-of-distribution conditioning robustness.
    - *Suggested Improvement:* If computational resources allow, evaluate 3–5 diverse held-out assemblies from the AutoMate test suite with at least 20–30 rollouts per condition to report statistically meaningful aggregate bounds. If additional rollouts are not feasible, clarify in the text that the current OOD result is a preliminary single-asset check rather than a test of cross-geometry generalization.

4.  **Basis of TAGPoint Recommendation Under Real VLM Guidance (Sections 4.3, 7, and 8)**

    - *Context:* In Section 8 (lines 615–617) and the abstract (lines 031–033), TAGPoint is highlighted as performing *"best among point-based interfaces under real VLM guidance"* (64/108 simulation rollouts) and is therefore recommended as the primary intermediate representation.
    - *Potential Concern:* In Table 3, under actual VLM predictions, TAGPoint achieves $`64/108`$ ($`59.3`$) compared to GP at $`63/108`$ ($`58.3`$)—an absolute difference of exactly one rollout out of 108 trials ($`+ 0.93`$ pp). The authors explicitly note in line 460 that *"The margin over GP is one rollout and is not presented as statistically significant"* and in line 600 that evidence is bounded by *"a one-rollout TAGPoint–GP gap under the actual VLM."* Furthermore, uncolored 6D grasp achieves higher overall success ($`68/108`$, $`63.0`$). Recommending TAGPoint primarily on the basis of real VLM performance risks overinterpreting a 1-rollout margin.
    - *Suggested Improvement:* Refine the synthesis in Section 8 to clarify that TAGPoint's empirical justification over GP is primarily grounded in clean scripted guidance (Table 2: $`57.41`$ vs. $`52.47`$), controlled spatial perturbation stability (Section 4.1), and higher in-distribution AutoMate success (Table 4: $`65.1`$ vs. $`63.5`$), whereas under the tested real-VLM checkpoint in Table 3, both point interfaces achieve empirical parity.

5.  **Incomplete Bibliography and Missing Section Text (Section 6 & Backmatter)**

    - *Context:* The References list on page 12 (lines 636–641) contains only a single bibliographic entry (Sundaresan et al., 2023, *KITE*).
    - *Potential Concern:* Foundational benchmarks, architectures, and algorithms utilized and discussed throughout the paper lack formal bibliographic citations, including *FurnitureBench* (Heo et al., RSS 2023), *AutoMate* (Huang et al., 2024), *Diffusion Policy* (Chi et al., RSS 2023), *Diffusion Transformer / DiT* (Peebles & Xie, ICCV 2023), *DDIM* (Song et al., ICLR 2021), *ResNet-18* (He et al., CVPR 2016), and *Prompt Depth Anything* (Yang et al., CVPR 2024). Additionally, Section 6.3 discusses only KITE, omitting relevant mark-based visual prompting literature in robot manipulation (e.g., *MOKA*, Fang et al., RSS 2024; *PIVOT*, Nasiriany et al., ICML 2024). Furthermore, lines 622–634 feature five empty section headers (`AI USE STATEMENT`, `ETHICS STATEMENT`, `REPRODUCIBILITY STATEMENT`, `AUTHOR CONTRIBUTIONS`, `ACKNOWLEDGMENTS`) with no accompanying text.
    - *Suggested Improvement:* Expand the bibliography to include full citations for all referenced datasets, baseline methods, and model components; situate TAGPoint within mark-based visual affordance frameworks in Section 6.3; and populate the required conference policy statements.

------------------------------------------------------------------------

#### Minor Corrections and Typos

1.  **Typo in Abstract (Page 1, Line 020):** *"unevitable VLM prediction errors"* should be corrected to *"inevitable VLM prediction errors"*.
2.  **Table 4 Header Inconsistency (Page 10, Line 501):** The column header `FB overall` lacks percentage units, whereas the adjacent columns are labeled `AutoMate ID (%)` and `AutoMate OOD (%)`. Standardize the header to `FB overall (%)`.
3.  **Task Naming Capitalization Consistency:** The second task is written as `Round-table (%)` in Table 2 (line 197), `Round table (%)` in Table 3 (line 448), and `round_table` in Figures 3 and 8. Standardize capitalization and hyphenation across all tables and figures.
4.  **Table 4 Caption Clarification (Page 10, Lines 496–499):** The caption distinguishes between "paired checkpoints" and "formal checkpoints" without formally defining what constitutes a formal versus paired checkpoint in the text or appendix. A brief clarifying sentence defining these designations would aid reproducibility.

### \[Supplementary Noise Calibration and Diagnostic Tracking Breakdowns\] (Pages: 12-19)

#### Summary

This segment comprises the terminal sections of the main text and the supplementary material (Appendices A through F, pages 12–19). It provides the reference list, administrative disclosure headings, and supplementary empirical analyses. The technical contributions within this segment include:

1.  Appendix A, which defines the 5-channel one-hot skill condition.
2.  Appendix E.1 and Table 5, which specify a camera-matched Monte Carlo calibration procedure mapping 2D prediction residuals from fine-tuned Point and Grasp Vision-Language Models (VLMs) to 3D per-axis Gaussian noise scales ($`\sigma \in \lbrack 0,192\rbrack\text{~mm}`$).
3.  Appendix E.2 and Figure 6, which present conditional completion rates across four distinct sub-stages of the Place skill.
4.  Figures 7 through 12, which provide diagnostic breakdowns of complete-task success, skill-level conditional completion, and target-tracking error (decomposed into end-effector position, orientation, and composite total tracking error) across synthetic perturbation levels n0–n7 and categorical guidance Shuffle.

------------------------------------------------------------------------

#### Potential Mistakes and Improvements

1.  **Undefined Metric and Formulation for "Total Error"**

    - *Potential Concern:* In Section 4.2 (lines 407–410) and throughout Figures 8 and 12, the manuscript reports a scalar tracking metric termed "Total Error" (e.g., noting that pooled error increases from 34.5 to 50.1). However, neither the main text nor Appendix E provides a mathematical formula, weighting coefficients, normalization constants, or units for this composite measure.
    - *Impact on Clarity and Validity:* Because translational tracking error is measured in centimeters (or millimeters) and rotational tracking error is measured in degrees, combining them into a single scalar requires an explicit formulation (e.g., a specific weighted linear sum or a Riemannian distance on $`{SE}(3)`$). Without defining how these quantities are combined and weighted, the numerical values and trajectory curves in Figures 8 and 12 cannot be quantitatively interpreted or reproduced.
    - *Suggested Improvement:* Add the explicit mathematical equation for Total Error in Appendix E, specifying how position offset $`\Delta p`$ and orientation error $`\Delta R`$ are scaled, normalized, and summed.

2.  **Omission of Stated Model Parameterizations and Unpopulated Appendix Sections**

    - *Potential Concern:* In Section 2.3 (line 168), the text states: *"Parameterization is detailed in the appendix."* However, Appendix A contains only a two-line sentence defining the five one-hot skill channels ($`N = 5`$). Core architectural hyperparameters for the Diffusion Transformer (DiT)—such as hidden dimensions, feed-forward dimensions, number of self-attention heads, number of transformer layers, adaptive layer normalization parameterization, action chunk horizons, denoising steps, DDIM schedules, and optimizer configurations—are omitted. Furthermore, section headings for Appendix B (*Dataset and Task Details*), Appendix C (*Robot Hardware and Control*), Appendix D (*Evaluation Protocol*), and Appendix F (*Additional Qualitative Results and Failure Cases*) appear without accompanying text.
    - *Impact on Clarity and Reproducibility:* Without the architectural, optimization, and dataset specifications, the DiT action expert and experimental baseline configurations cannot be independently reproduced.
    - *Suggested Improvement:* Populate Appendix A with the specific network architectures and training parameters, and provide the technical details for Appendices B, C, and D.

3.  **Missing Methodological Specification for the Grasp-VLM p95 Noise Anchor**

    - *Potential Concern:* Figures 9, 10, 11, and 12 display vertical reference lines labeled *"Grasp VLM p95-equivalent"* (with several panels marking `p95>n7`). Although Appendix E.1 and Table 5 detail the Monte Carlo calibration methodology for matching root-mean-square error (RMSE) to Gaussian noise levels, there is no corresponding mathematical definition, percentile estimation protocol, or numerical table indicating how the 95th-percentile (p95) equivalent scale was calculated.
    - *Impact on Clarity:* While the caption of Figure 9 clarifies that this reference corresponds to point-error p95 rather than orientation error, readers cannot verify how the 2D empirical quantile was matched to the 3D per-axis noise levels.
    - *Suggested Improvement:* Document the quantile matching procedure in Appendix E.1 and include the numerical p95-equivalent values in Table 5 alongside the RMSE equivalents.

4.  **Isotropic Perturbation Assumptions vs. Empirical VLM Error Distributions**

    - *Potential Concern:* Appendix E.1 notes that real VLM residuals exhibit substantial spatial bias norms (7.27–8.78 pixels for Point VLM, 26.41–26.50 pixels for Grasp VLM), high covariance anisotropy (ratios from 2.27 to 5.73), and non-zero Wasserstein distances relative to synthetic noise distributions. In contrast, the controlled perturbation experiments (Figures 3, 7, and 9–12) evaluate robustness solely against zero-mean, isotropic Gaussian noise clipped to $`2\sigma`$.
    - *Impact on Validity:* Zero-mean isotropic noise introduces random symmetric jitter that can often be filtered or averaged across closed-loop timesteps and action chunks. In contrast, persistent directional bias or high anisotropy systematically displaces affordances away from physical mating features (e.g., along a single axis of insertion), which presents different operational failure modes.
    - *Suggested Improvement:* Clarify in Section 4.1 and Appendix E.1 that the synthetic noise levels match aggregate error magnitude rather than full distribution structure, or evaluate an ablation incorporating directional bias to test policy robustness under systematic off-axis drift.

5.  **Discrepancy Between Place Sub-Stage Performance and the Proposed Benefit of TAGPoint**

    - *Potential Concern:* Section 3.2 identifies Place as the primary beneficiary of spatial guidance, and TAGPoint is introduced to combine spatial and semantic guidance in a unified visual channel. However, Figure 6 shows that in three of the four evaluated Place sub-tasks, TAGPoint achieves lower conditional completion than the uncolored Guidance Point (GP): Round table: leg (80.8% for TAGPoint vs. 91.7% for GP), Round table: base (87.5% vs. 93.4%), and Lamp: bulb (53.8% vs. 61.7%). TAGPoint exceeds GP only on One leg: leg (96.0% vs. 89.5%).
    - *Impact on Narrative Consistency:* Comparing Figure 6 with Section 3.1 and Figure 2 indicates that TAGPoint's overall advantage over GP in Table 2 (57.41% vs. 52.47%) stems primarily from preventing the severe completion drop on Screw stages (where GP drops to 78.29% while TAGPoint achieves 88.81%), rather than from improving placement accuracy.
    - *Suggested Improvement:* Refine the discussion in Sections 3.1, 3.2, and E.2 to clarify that color-coding the guidance point primarily resolves mode confusion during rotational/fastening actions, rather than providing superior spatial precision during placement.

------------------------------------------------------------------------

#### Minor Corrections and Typos

1.  **Erroneous Internal Cross-References to Figures as Appendices:**
    - *Line 264:* The reference to *"lamp bulb placement (Appendix 6)"* directs to a non-existent appendix; it should point to **Figure 6** (or **Appendix E.2, Figure 6**).
    - *Line 411:* The reference to *"is provided in Appendix 8"* directs to a non-existent appendix; it should point to **Figure 8** (or **Appendix E.2, Figure 8**).
2.  **Incomplete Reference List (Page 12):**
    - The bibliography in Section References lists only a single citation (Sundaresan et al., 2023). External models, frameworks, and datasets referenced throughout the text (e.g., ResNet-18, Diffusion Transformers, DDIM, Prompt Depth Anything, FurnitureBench, AutoMate) lack bibliographic entries.
3.  **Empty Administrative Headings (Page 12, lines 622–632):**
    - The section headings `AI USE STATEMENT`, `ETHICS STATEMENT`, `REPRODUCIBILITY STATEMENT`, `AUTHOR CONTRIBUTIONS`, and `ACKNOWLEDGMENTS` contain no accompanying text.
4.  **Figure Axis Overlap (Figures 8, 10, 11, 12):**
    - The tick labels, subplot titles, and categorical subaxis markers in the dense $`5 \times 3`$ and $`3 \times 3`$ grid arrays have overlapping text and very tight margins, impairing readability without significant magnification.

## 附录 B：此前处理通知原文（note `1b8Fh1bxkR`）

OpenReview 标题：`LLM Feedback by Program Chairs`。页面显示时间：19 Sept 2026, 19:56。这条通知不是评审意见，但属于该页面保存的反馈记录。

> Hello!  
> You requested feedback on your paper submitted to ICLR using the Google Paper Assistant Tool (PAT).  
> We received your paper and are currently processing it. We will post the feedback here once it is ready.
>
> If you have not received feedback within 24 hours, please contact us at paper-assistant@google.com.
