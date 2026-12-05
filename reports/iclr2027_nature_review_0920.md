# ICLR 稿件 Nature-style 独立审稿与综合意见

评审日期为 2026-09-20。本报告是使用 `nature-reviewer` 形成的模拟同行评审，不是会议正式意见，也不预判录用结果。

## 1. 修改意见与补充实验计划

本章是审稿完成后新增的**作者侧修订计划**，分为论文写作与补充实验两部分。它整理既有意见，并只读检查当前 rr 实现以说明落地方式；不改变后文审稿包的材料边界，也不反向修改三份独立报告。下列实验均为建议方案，尚未实施，不预设结果支持 TAGPoint。

优先级定义如下。

- **P0** 先解决中心论证是否成立。可能通过核对现有材料、重分析或收窄主张解决，不等于全部必须重训。
- **P1** 强烈建议补充，主要决定 TAGPoint 推荐强度和具体设计解释能否保留。
- **P2** 完善呈现或拓展证据。若不保留相应强主张，可明确限定范围后暂缓。

### 1.1 论文写作修改

#### P0 中心主张、方法边界与主要结果

| 编号 | 修改位置 | 具体修改要求 | 完成标准与对应意见 |
| --- | --- | --- | --- |
| W01 | Abstract、Introduction contributions、Section 2.3、Table 2 | 核实“只改变 condition”是否成立。正文清楚区分同源受控对照与 historical/supplemental 混合结果；若只能形成同源子集，以子集承担核心结论，其余作为补充描述。不得一边承认谱系混合，一边把全部差值称为接口独立贡献 | 每个主张可以对应到实际控制成立的比较；与 E01 联动。R1-M1、R2-M1、R3-M1 |
| W02 | Section 2.2、4.3、VLM 附录 | 写出实际在线信息流，包括任务指令来源、VLM 输入视图与 robot state、skill/stage 决策来源、刷新规则、解析失败和终止规则、各视图 marker 的生成方式。区别 task-specific prompt 与运行时 stage-level instruction，不能混写 | 读者能判断任务分解、阶段切换和 grounding 中哪些能力被测到；与 E03 联动。R1-M3、R2-M4、R3-M3 |
| W03 | Section 4.2、Discussion、Conclusion、tracking 图注 | 将当前 tracking 定义为相对 displayed noisy target 的几何偏离。没有 E02 的反事实响应证据前，删除“曲线上升证明动作跟随或使用引导”的推断；保留观测到的成功率与距离变化 | 描述性指标、实际动作响应和有益控制效果三者分开。R1-M2、R2-M3、R3-M2 |
| W04 | Abstract、贡献段、TAGPoint 推荐结论 | 区分“最高观察值”与“稳定优选”。真实 VLM 下 64/108 对 63/108 不能独立承担推荐。保留 clean 下 GP+skill、VLM 下 grasp 等不利对照；推荐理由如包含实现简洁或输出成本，必须提供对应事实 | 推荐强度与 E04、E05、E07 的证据一致；证据不足时称紧凑候选，不用未验证的机制补足排名。R1-M4/M5、R2-M2、R3-M1/M4 |
| W05 | Section 3.2、Figures 2、6 及 Discussion | 明确 C/R 是策略自身到达阶段后的条件完成率。Place 改善写成阶段分布观察，不等同于固定状态下定位精度提高；Screw 下降可以报告，但 grasp pose、入口姿态或目标跟踪偏置只能先列为待检验解释 | 不把到达状态不同的比例差归为局部技能因果效应；与 E06 联动。R1-M1、R2-M1、R3-M1 |

**W02 的当前实现线索。** 本轮只读检查发现，`src/eval/rollout.py::_query_vlm_annotations` 向客户端传递 task、front/wrist 图像及 state_info；`services/vlm_guidance/engine.py::_collate` 的已读路径按 task 选择 system prompt。这里没有显式传入逐步 stage instruction 的字段。因此应先与 Table 3 当时部署的代码、manifest 和 prompt 对齐，不能把“论文没说清楚”直接写成“实验使用了正确 GT stage”。当前 `policy_bundles_from_vlm` 的点预测路径只填充 front 的 `color_image2`；同样需要核实历史运行实际启用的视图，不能默认双视图都画了预测点。

#### P1 可复现性、统计口径与设计解释

| 编号 | 修改位置 | 具体修改要求 | 完成标准与对应意见 |
| --- | --- | --- | --- |
| W06 | Reproducibility Statement、Appendices A/B/D、表图注 | 补齐逐 run 数据版本、split、示范数、训练 seed、优化配置、checkpoint hash/选择与排除规则、评估起始状态和成功判定。写清训练重复、rollout 重复、stage 观测三个层级，区分 pooled ratio 与 seed mean ± SD | 可从每个表格单元格追到运行清单；不能将三次评估称为三个训练 seed。R1-M1/M4、R2-M1、R3-M1 |
| W07 | TAGPoint 定义、Related Work、Discussion | 区分“语义从多类压缩为两组”和“由向量变为颜色”两个因素。说明实际 VLM 是直接预测 coarse mode，还是先预测完整 skill 再映射。未做等信息量对照前，图像绑定优势及扩展性写成动机而不是已证实规律 | 与 E04/E05 的变量一致，不把 GP+skill 称为 TAGPoint 的理论上限；至多是当前 richer-information reference。R1-M5、R2-M2、R3-M4 |
| W08 | Section 4.1、噪声图注、统计附录 | 报告相对 clean 的成功率差值与不确定性。区间重叠不写成“无影响”或“等效”；若要声称实用不劣，需预先定义可接受退化幅度。解释误差采样单位、保持时长、裁剪/越界规则及 Shuffle 与高噪声的分布区别 | 图与正文使用相同分母、checkpoint 和误差定义；与 E02/E07 联动。R1-M2/M4、R2-M3、R3-M2 |
| W09 | Section 5.1、Table 4、Abstract/Conclusion | 把 AutoMate 结果限定为装配身份规模扩展。99 个身份均为 Insert，不证明技能词表扩展；一个 OOD 身份不能支撑广泛几何泛化。解释 ×1、fixed-hardest、SBC-off，以及 AutoMate/FB 配套 checkpoint 的具体关系 | ID、单个 OOD、FB retention 三种结论分开，并保留负迁移；与 E08 联动。R1-M4/M5、R2-M2、R3-M4/m6 |

#### P2 图表、术语与局部表述

| 编号 | 修改位置 | 具体修改要求 | 对应意见 |
| --- | --- | --- | --- |
| W10 | Table 1、全文图例、接口定义 | 统一 GP、skill condition、GP+skill、TAGPoint、grasp、colored grasp；说明 colored grasp 是附加变体，噪声的五条曲线不是 taxonomy 的全部五类。首次出现“6D grasp”时说明是 2D target 加旋转的 6D 参数化，而非直接给 metric 6-DoF pose | R1-m2、R2-m1、R3-m2/m3 |
| W11 | Figure 1b、Figures 3/4/9、附录图 | Figure 1b 改为真实两类颜色及正确 skill 分组，标明概念示意；噪声横轴标出物理幅度，改善低噪声拥挤和字号；Figure 9 图注明确显示 C/R 百分比。所有误差线标明含义 | R1-m2、R2-m1、R3-m1/m3 |
| W12 | Section 4.2、tracking 附录 | 补 total error 的公式、归一化尺度与量纲。当前 `progress_schema.py::_tracking_error_at_frame` 使用位置误差除以位置尺度、角误差除以角度尺度后相加；须再核对历史运行实际尺度，不能直接用现有默认值代替。无独立解释价值则删除复合指标，保留位置/姿态分量 | R1-m1、R2-m3、R3-m6 |
| W13 | Sections 3/4/7 | 清理 earlier interpretation、previously suspected 等修订历史口吻，直接陈述当前观察、解释与边界；若作为正式假设保留，则交代可核查出处 | R2-m2、R3-m4 |
| W14 | Section 5 及 5.2 标题、Figure 5、Abstract | 当前真机部分限定为 qualitative physical-interface demonstration，明确 scripted guidance；未来实验与已有结果分开。只有完成 E09 后才能增加定量 VLM 真机效果表述 | R1-m3、R2-m4、R3-m5 |

### 1.2 补充实验与重分析

#### 工作量与依赖总览

| 编号 | 优先级 | 要回答的问题 | 工作类型 | 依赖与是否可暂缓 |
| --- | --- | --- | --- | --- |
| E01 | P0 | 主实验是否真正只改变接口 | 先审计与重分析，缺少有效对照时再训练/评估 | 核心比较的前提，不能仅靠润色替代 |
| E02 | P0 | 动作是否实际响应点，而不只是测量参照移动 | 固定轨迹重评分、离线推理；必要时短闭环 | 若完全删除 guidance-use 推断，可只保留描述性 tracking |
| E03 | P0 | VLM 在线系统究竟收到什么、决定什么 | 历史协议核查与日志审计，缺记录时诊断 rollout | 先补事实，不默认要求新增规划能力 |
| E04 | P1 | TAGPoint 的收益来自语义压缩还是颜色载体 | 新增等信息量条件训练与评估 | 保留颜色绑定优势/强推荐时重点补充 |
| E05 | P1 | 空间错误和语义错误分别如何影响执行 | 现有 checkpoint 的独立条件干预与 VLM 日志分析 | 补足空间扰动没有覆盖的错误类型 |
| E06 | P1 | Place 增益与 Screw 下降是否来自局部技能能力 | 固定 stage-entry 的局部 rollout | 若仅保留闭环 C/R 描述，可降级 |
| E07 | P1 | 排名及噪声鲁棒性是否跨训练重复稳定 | 现有逐 run 重分析，必要时新增 checkpoint 评估 | 不能用更多单 checkpoint rollout 代替 |
| E08 | P1 | AutoMate 增益分布如何，FB retention 是否可比 | 按身份和 checkpoint 重分析，必要时匹配复测 | 先利用已有日志，不默认扩建 benchmark |
| E09 | P2／主张依赖 | 真机中接口是否可用、真实 VLM 是否带来收益 | 新增物理实验 | 当前定性版本不是共同阻断项；要写定量真机结论时必须完成 |

#### 所有实验共用的实现与统计约束

1. **版本和样本身份。** 为每条结果保存 `experiment_id / condition / task / train_seed / checkpoint_hash / data_manifest_hash / init_state_id / policy_noise_seed / annotation_noise_seed / endpoint_definition`。代码 commit 之外还需记录实际工作区差异或快照哈希。不要仅凭文件夹名推断 condition。
2. **配对不是相同整数 seed。** 同一初始状态库及相同预生成干预序列才是配对基础。并行环境数、提前终止和 RNG 消耗都可能使相同 seed 产生不同后续样本。状态回放应核验实际初始 robot/object pose，而不是只检查命令行 seed。
3. **独立层级。** 先保留每训练 run 的结果，再汇总任务。配对差值按共享 `init_state_id` 对齐；若重采样，保留 trajectory 内相关性，并考虑训练 run 与起始状态的层级或交叉结构。只有少量训练 seed 时展示各 run 和区间限制，不能把复杂 bootstrap 当作精度保证。AutoMate 另按 assembly identity 分层。没有逐 episode 数据时，不从 pooled 分子分母伪造配对检验。
4. **预算与停止规则。** 以下不把任何 rollout 数称为已获功效保证的样本量。可用现有每任务 36 个状态作首轮工程对齐，再根据预先选定的差值区间精度确定正式预算。建议核心训练对照争取至少 3 个独立训练 seed，但这只是资源规划起点，不保证分辨 1 个百分点的差异。预算、主比较及排除规则应在观察新结果前固定，不能跑到显著就停。
5. **数据与标注来源。** 新生成训练/验证数据继续使用 scripted/geometry GT，遵循仓库的 `--annotation-source scripted`、几何核验及原始 RGB-D 保存约定。marker 仅在转换或 policy 输入阶段渲染。VLM 预测仅用于单独标识的在线评测，不混入 GT 训练集；GT 替换诊断必须明确标为 oracle ablation，不能计入实际端到端成绩。
6. **存放位置。** 一次性工具、运行 manifest、轨迹与诊断图先放 `logs/nature-review-followup/` 的独立子目录；`reports/` 仅放最终维护的摘要和小型源数据。下文列出的新增 hook/模式都尚未实现，不是已有 CLI。实验启动前另做机器、GPU、磁盘和环境核查，本次不启动任务。

#### E01 主表同源审计与核心对照重建

**对应意见** R1-M1、R2-M1、R3-M1。**目标** 是分离接口与数据/训练/评估契约的差异，而非让新结果接近预期排名。

**实现步骤**

1. 从 `reports/multi_task_condition_eval_0610.md`、`reports/skill_level_analysis_multiseed_0917.md` 的来源登记追到原始 task JSON 和 checkpoint 配置。建立逐行表，至少包含示范 episode 列表或哈希、split、相机视图与裁剪、depth 单位、图像标记模式、skill 映射、训练步数/优化设置、checkpoint 选择、成功判定和评估状态来源。
2. 把差异拆成三类。若只是报告口径不同，按统一定义重算；若训练一致但评估输入不同，使用原 checkpoint 做统一重评；若训练示范或预处理不同，不能靠重评消除，需要同源训练或仅分析有效同源子集。
3. 核心矩阵先覆盖 RGB-D、skill、GP、TAGPoint、GP+skill。RGB 和两种 grasp 若继续进入同一受控排名，也必须遵循同一契约，否则清楚分组。缺少的同源 GP 优先补齐。
4. 复用 `src/eval/evaluate_model.py` 的 checkpoint 注解配置解析及 `src/eval/rollout.py::rollout(init_states=...)` 的初始状态入口。该入口已有 `env.reset_to` 路径，但仍需验证回放后的实际状态。不要把为训练状态提取而写的 `scripts/extract_train_init_states.py` 不加核验地当成独立测试状态库。

**输出与判断** 每个 task × condition × train seed 的成功数/总数，固定任务权重的总体成功率，以及 GP−RGB-D、GP+skill−skill、TAGPoint−GP 等事先选定差值。保留排除原因和全部有效 run。同源与混合数据得到不同排序时，正文依同源结果修改，而不是再选择有利子集。

#### E02 点干预的行为响应验证

**对应意见** R1-M2、R2-M3、R3-M2。**训练需求** 无，优先使用 E01 可比 checkpoint；先做离线，再决定是否增加闭环。

**A. 零响应几何基线。** 读取有原始 robot state、clean target、相机信息和 stage 标识的 clean 轨迹。在完全不改变机器人轨迹的前提下，对 target 施加同一扰动计划并重新算距离。以 `scripts/recompute_saved_rollout_tracking.py` 和 `src/eval/progress_schema.py` 为入口复用指标逻辑。若 historical pickle 缺 clean target 或时间对齐信息，不从已带噪 target 反推 GT，而是补采一批诊断轨迹。

比较三种量，分别为固定轨迹到 clean target 的距离、固定轨迹到 noisy target 的距离，以及实际 noisy rollout 到 noisy target 的距离。前两者的差值给出纯测量参照移动的影响；第三项还包含状态分布变化，不可简单相减就称因果响应。沿用指标时必须注明最终帧、重复阶段选择及 workspace 过滤规则；主要比较采用共同有效样本，同时报告越界/无效比例，避免噪声越大删掉越多困难点。

**B. 同一观测的反事实 action chunk。** 从成功和失败轨迹预先分层抽取固定 observation，覆盖 task、skill 与关键 stage；不要只选容易看到移动的帧。对每个 observation 生成 clean、正/负方向小位移、较大位移、无 marker 等输入，只替换点的位置，保持颜色、depth、robot state 和其他像素完全相同。必须从未画点的原始图像重绘，不能在已画点图上再叠一个点。

本地可复用的入口为 `src/common/image_annotations.py::draw_guidance_point_on_image`、`src/eval/rollout.py::_apply_policy_visual_annotations`、`src/behavior/base.py::action_chunk`。离线适配器需新增，关键约束如下。

- 使用 `actor.eval()` 和无梯度推理，固定预处理及 Python/NumPy/Torch CPU/CUDA 随机状态。每个变体恢复同一 RNG 状态，保证初始扩散噪声及后续随机采样可比。
- 每个变体调用前 `actor.reset()`，用相同 observation history；不能直接连续调用 `actor.action()`，因为它可能只取上一次缓存的动作。
- 第一组隔离测试使用 `actor.action_chunk(obs, use_warmstart=False)`，该现有接口返回执行长度的 chunk，不是完整 prediction horizon。若分析完整预测序列，需在 `_normalized_action` 输出处另加只读记录。第二组若保留实际部署 warm start，应为所有变体复制相同历史和 `prev_naction`，不能让前一变体污染后一变体。
- 按 checkpoint 的 action type 转成同一物理坐标后，分别报告位置动作变化、SO(3) 旋转变化和夹爪指令变化。不把位置、旋转 6D 参数及夹爪数值直接相加成未定义的动作距离。
- 点超出视野应单独归类为 marker missing；不要通过裁剪把大幅扰动悄悄变成图像边界点。若有双视图点，以同一 3D 干预经标定投影保持一致；若只做 front 图像干预，明确它是 front-only 的 2D counterfactual，不能换算为未知的 3D 移动。

**C. 必要时验证短闭环效用。** 从可重现状态执行同长度 chunk，记录实际末端轨迹、相对固定 clean target 的误差及局部任务完成率。open-loop action 有变化只证明敏感性，不证明变化正确；若要写“有益地使用点”，还需要 clean guidance 相比移除/错点在控制结果上的收益。小扰动有效、大扰动无响应也应如实呈现，不能只选一种幅度。

**输出** 一张直接动作响应图和一张 clean/noisy-reference 误差对照，按轨迹和训练 run 汇总。无需先做 attention map 或 latent-distance 实验，它们不能替代这个行为鉴别。

#### E03 VLM 输入权限、阶段管理与历史协议审计

**对应意见** R1-M3、R2-M4、R3-M3。**性质** 首先是材料与实现审计，不自动要求重训 VLM 或新增规划器。

1. 对齐 Table 3 所用部署 manifest、checkpoint hash、模型版本及代码快照。沿 `src/eval/rollout.py::_query_vlm_annotations` → `src/eval/vlm_guidance.py::VLMGuidanceClient.predict` → `services/vlm_guidance/engine.py::_collate` 追踪实际 prompt 和输出。区分当前源码线索与历史部署事实。
2. 导出少量真实请求的可读样例，记录 task prompt、两路图像、robot-state 字段、是否含动态 stage instruction、输出 skill/point、request id、刷新步号、延迟与 invalid 状态。不要导出服务鉴权信息。
3. 检查 `policy_bundles_from_vlm` 中从 oracle bundle 复制的字段分别被谁消费。为 policy 输入、统计 GT、成功判定分别登记 allowlist，验证预测 skill/point 失效时不会借用 GT 补值。当前代码的 `oracle_*` 诊断字段存在不等于泄漏，关键是是否流入 action expert。
4. 单独说明 front/wrist 点的实际生成与渲染，以及 grasp 从像素、depth、rotation 到 pose 的转换。原始输出解析失败、可恢复解析、重试、缓存和终止分别统计，不笼统写“所有失败都立即结束”。

**输出与边界** 一张在线信息流/字段表、一组 prompt-output 示例、模型与 split 清单，以及按 rollout 汇总的解析/定位/语义失败记录。若现有日志足够，先离线整理；若不足，新增少量只为验证信息路径的诊断 rollout，不把它们当作新的成功率评测。脚本提供阶段时收窄能力范围，VLM 自行输出 skill 时则如实解释其更新方式。

#### E04 语义粒度 × 编码载体的等信息量对照

**对应意见** R1-M5、R2-M2、R3-M4。**主要新增训练条件** `RGB-D + GP + coarse-mode vector`。

核心对照为 GP、GP+完整 skill、GP+二类 mode vector、二色 TAGPoint。二类映射严格相同，组 A 为 Pick/Screw，组 B 为 Place/Push/Insert。GP+mode 使用无色位置点和独立二类 one-hot；TAGPoint 使用同一位置点及同一组标签对应的颜色。完整 skill 是 richer-information reference，不设为理论上限。

**实现入口与改动边界**

- `src/common/skills.py` 当前按固定 skill 索引编码，直接设 `skill_dim=2` 会让其他类别越界或语义错误。需新增显式 coarse 映射和配置标识，不能改写已有五类映射。
- 在 `src/data_processing/process_pickles.py` 的 skill 编码、LMDB 转换/读取路径以及 `src/eval/rollout.py::_attach_skill_tensor_to_obs` 中保证训练与推理使用同一映射。checkpoint 元数据保存标签词表与映射版本，输入维度校验必须仍然生效。
- 颜色与 marker 几何复用 `src/common/image_annotations.py`；位置、半径、透明度、视图及 depth 完全一致。两组语义的载体不同是研究变量，不能同时改颜色、点大小和绘制位置。
- 新二类向量条件需要独立训练，不能直接把现有五类 checkpoint 的权重截断当作训练好的二类策略。训练数据、优化预算和 checkpoint 选择跟 E01 对齐；如输入维度造成参数量小幅变化，报告它，而非声称严格相同参数量。
- 先验证每个 skill 在训练样本和在线输入中产生的组标签、颜色一致；再比较 clean 与预先指定噪声等级。是否增加五色点应由后续问题决定，不是本轮最小矩阵的必需项。

**可支持的不同结果** 两类 vector 与 TAGPoint 接近，则优势可能主要来自语义内容/压缩；TAGPoint 在匹配条件下稳定更好，才进一步支持其载体设计。若完整 skill 更好，则如实保留信息量与简洁性的取舍，不把结果包装为颜色必然优越。

#### E05 语义错误、点错误与真实 VLM 错误的分解

**对应意见** R1-M5、R2-M2/M4、R3-M3/M4。**训练需求** 现有 GP、TAGPoint、GP+skill 可先测；E04 新条件完成后加入。

**先做已有预测的诊断。** 将每个 VLM query 的预测与同帧 scripted GT 对齐，输出完整 skill confusion matrix、两组映射后的 confusion matrix、invalid 率，以及位置误差按正确/错误语义分层的分布。query 不是独立训练重复，长轨迹会产生更多 query，因此同时提供逐 rollout 汇总。错误与失败相关不能直接证明错误造成失败。

**再做独立干预。** 固定点和所有观察，只改变语义。完整 skill 条件区分“错 skill 但仍在同一 coarse group”和“跨 group 错误”；TAGPoint 只交换两种真实使用的颜色，GP+mode 交换两维 one-hot。以 clean point、一个预先选定的典型空间误差等级、一个较大误差等级，与正确/错误语义构成小型析因矩阵；不必重跑全部噪声曲线。

位置正确且语义错误的对照、位置错误且语义正确的对照必须都有。错误序列应按 guidance refresh 或实际保持单位预生成，所有条件共享同一记录；不能一组每帧重采样、另一组整阶段保持。当前 `annotation_noise.py` 主要处理几何且由 `phase_key` 管理保持，**没有现成的等价 skill/color 翻转模式**，需在 policy 专用 annotation copy 上新增 hook。

**关键防混杂要求** 改 semantic condition 时不能顺带改 GT annotator 的 FSM、几何目标选择或成功判定。先生成并冻结 clean geometry，再只修改 policy 接收的标签或像素；GT 和受扰动字段分开保存。错误颜色必须来自实际两色词表，无 marker/全零向量属于缺失输入或 OOD 诊断，不能当作普通预测错误。

可选做同一 action expert 的 `GT point/GT mode`、`VLM point/GT mode`、`GT point/VLM mode`、`VLM point/VLM mode` 四组。前三组涉及 oracle 替换，必须独立标注。离线诊断可重放同一观测上的缓存预测；完整闭环中轨迹分叉后须按各自当前图像重新查询，不能把另一轨迹同一步号的 VLM 点硬贴过来。

**输出** 点误差 × 语义错误的成功率及差值矩阵，外加实际 VLM confusion 分析。它回答真实错误有哪些及哪些错误有害，不保证粗化语义一定获益。

#### E06 固定阶段入口下的 Place 与 Screw 验证

**对应意见** R1-M1、R2-M1、R3-M1。**目标** 是区分局部条件作用与前置轨迹造成的入口状态差异。

1. 从预先确定的 GT/参考轨迹构建共同 stage-entry 状态库，先覆盖 Place 和争议最大的 Screw。状态选择不能按被比较策略是否成功筛选；共同状态库评估的是该参考分布上的能力，不是所有闭环状态。
2. 所有条件从完全相同的机器人关节与速度、夹爪状态、零件位姿与速度开始；恢复控制器内部状态、接触/装配约束和 scripted annotator/FSM 状态。仅保存 parts pose 或末端 pose 不足以恢复接触密集阶段。
3. 已有 `rollout(init_states=...)` 和 `env.reset_to` 是起点，但不是完整中途状态快照的保证。需新增 snapshot/restore 或从相同起点重放确定的参考动作前缀；两种方式都先检查重复恢复后的位姿、观测、contact/assembly 状态及短时无干预轨迹是否一致。
4. 固定局部时域和成功条件，记录所有进入状态的成功率。Place 用固定目标处零件/末端位置与姿态误差；Screw 用实际旋入进度、装配完成或经过核验的物理判定，不仅依赖标签切换。超时、接触失败、无效动作分别记录。
5. 指标按共享 `stage_state_id` 配对，并按 task、stage、训练 run 展示。比较时把条件改变前的抓取姿态和对齐误差列出，检验是否存在系统性入口差异。

**结果解释** GP 的 Screw 短板若在共同入口下仍存在，才支持局部接口限制；若明显减弱，应把闭环 C/R 下降更多归于前置轨迹/状态分布，而非断言 GP 本身不擅长旋拧。若完整接触状态无法可靠恢复，不宣称做成了匹配入口实验，可先保留较弱的观察性分层分析。

#### E07 跨训练重复的鲁棒性与真实 VLM 排名

**对应意见** R1-M4、R2-M1/M2/M3、R3-M1/M2。**实现策略** 先整理已有独立训练 checkpoint；不足时与 E01/E04 合并训练，不另起重复队列。

- 噪声评估优先覆盖 clean、与实际 VLM 典型幅度接近的一档和高噪声一档，使用相同 checkpoint 的配对初始状态。不要一开始把所有 n0–n7 在所有新 seed 上全跑。
- 复用 `scripts/run_clean_train_noise_eval.py` 的 manifest 与诊断校验，但新增维度必须明确区分 `train_seed`、`simulator_seed` 和 `annotation_seed`。现有 replicate 不会自动变成训练重复；每份结果绑定 checkpoint hash。
- 主指标为每个 seed、task 的成功率差 `Δ(σ)=SR(σ)−SR(clean)`，同时展示原始计数。实用不劣的可接受下降幅度 `δ` 需实验前确定；只有相应差值区间足够支持 `Δ>−δ`，才能作指定范围内的不劣结论。`δ`、正式预算及推断模型均待设计确认，不从现有图反向选阈值。
- 真实 VLM 评测锁定模型版本、prompt、解析规则、刷新设置和解码随机性，使用共同起始状态。可复用 `scripts/run_vlm_dit_eval.py` 的 checkpoint 审计和 manifest 思路。新增重复不能只挑当前最好 DiT checkpoint；需区分固定 VLM 下的 DiT 训练变异和上游模型变化。
- 配对任务结果用同一初始状态下的成功差值分析；按训练 run 展示，必要的区间计算须尊重层级。未配对历史数据只作未配对描述。多组接口/噪声差值先指定少数主要比较，其余标为探索性；需要显著性检验时再按该比较族选择并报告校正方法。

**输出** 带各 run 点与差值区间的噪声图，以及真实 VLM 的逐 seed/table。是否足以推荐 TAGPoint 由差值、稳定性和明确成本取舍共同决定，不以表格加粗次数为标准。

#### E08 AutoMate 按装配身份的收益分布与 FB 保持率

**对应意见** R1-M4/M5、R2-M2、R3-M1/M4/m6。**优先使用已有逐 episode 结果，无需先新增任务。**

从 Table 4 的原始 manifest 和评估记录整理 `assembly_id × init_state_id × condition × checkpoint`。分别报告每个身份的成功率和关键对照差值，给出正/负/零差值身份数量，以及预先定义权重的总体均值。99 个身份每个 12 次时，1188 次 rollout 不是 1188 个独立任务，更不是训练重复；单身份估计很粗，不作“某个身份显著更好”的逐项筛选。

能配对起始状态时做身份内配对，不能配对时明确使用非配对差值。身份层汇总及其区间应区别固定测试身份集上的表现与向新身份总体推广的推断。展示 TAGPoint 相对 RGB-D、GP、GP+skill 的差值分布，判断平均增益是否由少量身份驱动。

FB retention 的前后比较需匹配 condition、训练数据预算口径、checkpoint 选择和评估状态。若所谓 paired AutoMate checkpoint 与 formal FB checkpoint 不是同一组权重，先厘清再决定是否统一重评。一个留出身份只保留 case-level OOD 结果；只有保留广泛 OOD 主张时，才另行设计多个独立留出身份和无泄漏训练划分。

**输出** 一张身份级差值分布图、逐身份源表和可比的 FB retention 表。仍需多个训练 run 才能讨论训练稳定性，身份 bootstrap 不能替代这一层。

#### E09 定量真机评估，按主张决定是否启动

**对应意见** R1-m3、R2-m4、R3-m5。三份审稿没有共同要求必须新增大规模真机实验；本项服务于作者原本希望保留的真实系统贡献。

先固定相机/标定、RGB-D 预处理、控制频率、成功与安全终止标准、初始布局及操作人员干预规则。可采用 RGB-D baseline、GT/scripted TAGPoint、VLM TAGPoint 三组区分显式引导收益与上游误差代价；若要比较接口，再增加 GP 或 GP+skill，避免未经资源估算就扩成完整矩阵。

同一布局 block 内交错执行条件并记录顺序，以减小设备温漂、磨损和人员熟练度影响。GT 组的人工/脚本提示代价与 VLM 组的推理延迟分别登记。记录完整任务成功、skill 失败位置、VLM 格式/定位/语义错误、刷新与控制时延，以及人工恢复次数；失败、超时和安全停止都保留，不只展示成功片段。

完整物理对照先要经过安全审核和小规模低速验证，本章不授权运行机器人。若暂时没有足够 trials，就保留 Figure 5 的定性定位，不为满足章节标题而生成不可靠的定量结论。

#### 实施前仍需确认的字段

- `AUTHOR_INPUT_NEEDED` 哪些主实验运行实际使用相同示范集合、预处理和 checkpoint 选择流程，哪些只是文件命名不同。
- `AUTHOR_INPUT_NEEDED` Table 3 当时的 VLM 部署 manifest、完整 prompt、数据 split 与解码/解析配置。
- `AUTHOR_INPUT_NEEDED` 可用的未绘制 RGB-D 轨迹、同帧 clean geometry，以及能否恢复完整 stage-entry 状态。
- `AUTHOR_INPUT_NEEDED` 可接受的实际成功率下降幅度、正式训练与评估预算、主要比较族。

以上确认不阻塞当前文档整理，但决定后续哪些项目只需补材料，哪些确实需要新增实验。

## Review setup

### Input scope

评审对象为 *What Should a VLM Tell an Action Expert? Comparing Conditioning Interfaces for Long-Horizon Furniture Assembly* 的当前完整稿件。

- 来源为本地 Overleaf 项目 `D:/ZJU/研一春夏/ICLR2027/6a7d4969f0689c2688c6a46d`。
- 源码所在 Git HEAD 为 `ae41f28ed750541330f891a4bea2b7b8236c0033`。同时冻结工作区实际文件，不仅依赖提交号标识版本。
- `main.tex` 修改时间为 2026-09-19 19:47:16，SHA256 为 `928DA26A3CB8D20CC713549FD55D1F4B09C6D897BFF0A9358D585F2DD2E5C3F4`。
- 原有 `main.pdf` 早于该源文件。因此从冻结源码及直接引用的全部图件重新编译，审阅新生成的 21 页 PDF，而非旧 PDF。编译与逐页渲染均在忽略跟踪的 `logs/nature-review-20260920/packet/` 中完成。
- 共同证据包包括完整正文、附录、参考文献、表格、图件和新编译页面。

### Assessment boundary

三名模拟审稿人在三个隔离上下文中独立审阅同一材料。预先指定的侧重点不同，但都评价原创性、科学重要性、跨学科兴趣、技术可靠性与非专业可读性。三份报告完成并冻结后，才生成下方综合意见；综合意见未反馈给审稿人，也未用于反向修改独立报告。

评价对象是 ICLR 机器人学习论文。Nature skill 用于检查证据与主张的对应关系，不把 Nature 的跨学科影响力门槛当作额外的 ICLR 录用要求。既有 OpenReview/PAT 意见、作者讨论记录、实现代码、原始实验日志和写作规划均未进入独立审稿包。本轮没有另做外部文献检索，不能据此确认完整文献覆盖或全球优先权。

### Shared manuscript claim summary

稿件研究 VLM 应向共享 DiT action expert 提供何种条件，比较空间位置、技能语义及末端姿态信息，提出以颜色承载粗粒度语义的 TAGPoint，并通过引导扰动、实际 VLM 输出和任务规模扩展研究接口的性能与误差容忍。

### Visible evidence base

| 稿件材料 | 本轮核对的证据及边界 |
| --- | --- |
| Table 1、Section 2 | 接口分类、模型输入输出及训练目标 |
| Table 2、Section 3.1 | 三类家具任务的 clean-guidance 比较；不同训练运行及数据来源 |
| Figures 2、6、Section 3.2 | 闭环 rollout 中、以到达阶段为分母的条件技能完成率 |
| Figures 3、4 及附录 | 合成扰动下的成功率和相对显示目标的 tracking error |
| Table 3、Section 4.3 | 实际 VLM 预测驱动的仿真装配 |
| Table 4、Section 5.1 | FurnitureBench 与 99 个 AutoMate 装配身份联合训练，以及一个留出身份 |
| Figure 5、Section 5.2 | scripted guidance 下的定性物理序列，不是定量 VLM 真机评测 |

影响评审置信度的缺项主要为运行级数据与 checkpoint 清单、完整优化配置、VLM 模型与数据划分、阶段指令来源和切换协议。这里的“缺项”指稿件未充分提供，不等于断言作者没有这些材料或实现存在错误。

## Reviewer 1

[完整独立报告](iclr2027_nature_review_0920/reviewer_1.md)

侧重技术可靠性、实验设计与统计解释。报告包含 5 项 Major Concerns 和 3 项 Minor Comments；阻断项为 **R1-M1、R1-M2、R1-M3**。

总体判断是问题有价值，但受控比较基础、tracking 的行为解释和 VLM 系统信息来源尚未建立。接口可运行的证据应保留，接口独立作用及稳定优选需要进一步验证。

## Reviewer 2

[完整独立报告](iclr2027_nature_review_0920/reviewer_2.md)

侧重原创性、贡献定位与实证洞见。报告包含 4 项 Major Concerns 和 4 项 Minor Comments；阻断项为 **R2-M1、R2-M2**。

总体判断是比较型论文的贡献应来自可信的取舍发现。目前 TAGPoint 的语义压缩与颜色载体尚未分离，观察排名也不足以支持优先推荐。即使不提出新架构，可靠的接口对照仍可以构成有价值的贡献。

## Reviewer 3

[完整独立报告](iclr2027_nature_review_0920/reviewer_3.md)

侧重非本领域可读性、跨学科兴趣与工程证据链。报告包含 4 项 Major Concerns 和 6 项 Minor Comments；阻断项为 **R3-M1、R3-M2、R3-M3**。

总体判断是文章问题与分类框架容易理解，但“给定阶段后的 grounding 与控制”和“自主分解任务的完整系统”尚未区分，当前 tracking 指标也不能判定动作是否响应引导。另发现概念图的颜色词表与实际实现不一致。

## Cross-review synthesis (post-review; not shown to reviewers)

三份报告共包含 13 条 Major 与 13 条 Minor，存在独立重复，不代表 26 个不同问题。以下仅在综合层面归并，原报告及其严重程度保持不变。

### Overall readout

**最重要的问题不是英语润色，而是比较能否归因、指标能否支持解释，以及系统究竟评测了哪些能力。** 当前材料已经支持“这些条件接口在所测仿真系统中可以工作，并呈现任务相关差异”，尚未同等有力地支持“差异由接口本身导致”“tracking 曲线证明策略使用了点”及“TAGPoint 已成为可靠优选”。

三人均认为需要实质性修改，但并未要求换一个全新架构，或把大量新 benchmark 和定量真机实验一概设为接受前提。修订可以补充有判别力的证据，也可以实质性收窄相应主张；仅在 limitations 中再加一句保留意见，而让摘要和贡献保持原有强度，不足以解决问题。

### Consensus strengths

- **问题选择有价值。** 研究上游与连续控制之间传递哪些信息，而不是只比较整套系统的最高成功率，能够形成可检验的设计问题。
- **评测层次完整。** clean 条件、skill-level 行为、合成扰动、实际 VLM 和联合训练之间具有合理的递进关系。
- **保留了不利结果与边界。** clean 下 GP+skill 更好、实际 VLM 下无色 grasp 更好、联合训练存在负迁移，这些都具有研究价值。当前稿件已经如实限定了真机展示和单个 OOD 装配的范围。
- **可诊断接口本身值得继续研究。** 可以直接改变点与语义条件，为区分使用、纠正和忽略引导提供了实验入口；目前缺的是能完成这种区分的证据，而非研究问题本身。

### Consensus blocking concerns

这里区分“共同提出问题”和“共同认定阻断”。S1 获三人阻断判断，S2、S3 各获两人阻断判断；不将后两项写成三人一致阻断。

| 综合编号 | 共同问题 | 原始意见 | 原始 Blocking 判断 |
| --- | --- | --- | --- |
| S1 | 核心比较的数据与训练来源未充分控制或核明 | R1-M1、R2-M1、R3-M1 | Yes / Yes / Yes |
| S2 | 到移动目标的距离不等于动作对目标的响应 | R1-M2、R2-M3、R3-M2 | Yes / No / Yes |
| S3 | VLM 阶段指令来源及完整系统验证边界不清 | R1-M3、R2-M4、R3-M3 | Yes / No / Yes |

#### S1 受控接口效应尚未与训练来源差异分离

Section 2.3 与贡献段强调固定其他因素、只改变 condition，但 Table 2 同时披露 historical 与 supplemental 数据来源混合。缺少逐行运行清单和同源 GP 对照，使读者无法核验哪些差值真正隔离了条件因素。两个与三个训练 seed、未配对 resets 本身并不自动使比较无效；核心问题是其他因素是否相同尚不可核查。

skill-level 的 C/R 又以各策略自身到达的阶段状态为条件。因此 Place 完成率差异可以作有用的闭环诊断，却不能直接证明在相同进入状态下定位精度提高。

**能解决问题的证据** 是可核对的数据、训练、checkpoint 选择与排除清单，以及同源核心对照。应先判断现有数据能否组成有效子集，不必未经核对就重跑全部实验。若仍主张具体 skill 的独立收益，则需固定或匹配 stage-entry 状态；否则限定为描述性技能分解。

#### S2 tracking 曲线缺少排除“动作完全不变”的对照

Section 4.2 的距离参照就是被扰动的 displayed target。设末端位置为固定的 x，clean target 为 g，零均值扰动为 ε，即使动作没有响应，也有

$$
\mathbb{E}\big[\|x-(g+\epsilon)\|^2\big]
=\|x-g\|^2+\mathbb{E}\big[\|\epsilon\|^2\big].
$$

该式只是一个零行为响应反例，不是对真实 VLM 噪声分布或现有曲线的拟合。它说明“tracking error 随噪声增大”无法单独证明策略使用了点。成功率稳定同样兼容有效利用、纠正错误或忽略错误提示等不同解释。

**有判别力的最小验证** 是固定 observation、robot state、checkpoint 和采样随机性，只改变 marker，直接比较 action chunk；闭环则比较匹配起始状态下的末端变化。对同一条 clean 轨迹离线重算 noisy-target 距离，可以提供纯参照移动的基线。若暂不验证，应保留距离结果，但删除“它证明动作响应引导”的推断。n7 与 Shuffle 的目标位移分布未匹配，也不能代替这个控制。

#### S3 VLM 到底负责哪些决策，需要在协议中明确

摘要称 VLM 负责理解、任务分解和定位，而实际方法使用 stage-level instruction 作为输入。稿件没有充分说明该 instruction 由谁生成、阶段完成由谁判断、何时切换，以及哪些环节读取 scripted 或环境信息。

这不是已经发现 oracle 或数据泄漏，而是现有说明不足以判定 Table 3 验证的是自主任务分解，还是给定阶段后的 grounding 与 control。VLM 基座、版本、训练划分、prompt、输出规范及 front/wrist marker 对应关系也需补齐。

**能解决问题的材料** 首先是完整在线信息流与实际协议，而非自动新增一个规划模块。若 stage 来自外部调度，准确限定端到端范围即可；若确由 VLM 自主选择和切换，应展示相应协议与失败记录。

### Other consensus major concerns

#### S4 TAGPoint 的语义压缩与颜色载体尚未分离

对应 R1-M5、R2-M2、R3-M4，Blocking 分别为 No、Yes、No。三人均提出此 Major Concern，但只有 Reviewer 2 将它判为当前贡献定位的阻断项。

GP+skill 与 TAGPoint 同时改变了语义粒度和输入方式，不能据此归因于颜色绑定本身。最直接的等信息量对照是 **GP + 独立二类语义向量** 对 **二色 TAGPoint**，保留 GP 作无显式语义参照。实际 VLM 先预测完整 skill 再映射为颜色，尚不能证明上游预测任务因此简化。

五类 skill 与两类 mode 的混淆统计，以及固定点位置时正确、错误和缺失语义的测试，可以检验语义压缩的实际作用。AutoMate 新增身份全部是 Insert，支持装配身份数量扩展，不支持动作词表扩展或多种语义编码机制。若不分离这些因素，颜色绑定优势与扩展性应写为设计动机或待验证假设。

#### S5 最高观察值与可靠推荐之间仍有证据距离

对应 R1-M4，以及 R2-M1/M2/M3、R3-M1/M2 中的相关判断。它横跨上述问题，不额外计算成每名审稿人都单列的一项。

实际 VLM 下 TAGPoint 与 GP 是 64/108 对 63/108。AutoMate ID 下 TAGPoint 与 RGB-D 是 773/1188 对 761/1188。最高观察值是算术事实，但不能独立确立稳定优选；反过来，差异尚未确立也不意味着已经证明接口等效。

噪声实验的多个 evaluation replicate 不等于多个独立训练 seed，Wilson 区间重叠也不是等效或不劣证据。如果要强调实用鲁棒性，应说明可以接受的下降幅度，并估计相对 clean 的差值及其不确定性。推荐 TAGPoint 可以建立在可靠性能与明确成本取舍之上，不必要求所有表格都第一，但不能主要依赖一次成功的领先。

### Where emphasis differs across reviewers

- Reviewer 2 最强调 **TAGPoint 作为独立贡献的成立条件**，因此将 S4 判为阻断；Reviewer 1 与 3 更侧重核心对照、行为解释和系统范围。这是权重差异，不是对稿件事实的分歧。
- Reviewer 1 明确单列不确定性问题，并提出 AutoMate 按装配身份汇总差异、对实用鲁棒性定义可接受退化幅度。其他两人也担心观察排名，但没有将全部统计建议单列。
- Reviewer 3 单独指出 Figure 1b 的 TAGPoint 示意使用四种颜色，而正文实现是两类，以及“6D grasp”易被理解为完整六自由度抓取位姿。这些具体发现保留在下方清单，不能因缺少重复意见而删除。
- 三人都将当前真机问题主要归为 **标题与证据范围不匹配**，没有把“必须立刻完成定量真机”列为中心仿真研究的共同阻断项。保持定性定位即可避免扩大主张。

### Minor revision checklist

以下是去重后的呈现与局部定义问题，不替代上面的核心证据问题。

| 待修正项 | 稿件位置及要求 | 原始意见 |
| --- | --- | --- |
| total tracking error 定义 | 说明厘米与角度如何组合、权重及单位；否则删去未定义的复合量 | R1-m1、R2-m3、R3-m6 |
| 统一接口名 | 图例采用 TAGPoint、grasp 等正文术语，去掉 colored GP、grasp-part 等内部名 | R1-m2、R2-m1、R3-m3 |
| taxonomy 与实际曲线对应 | 明确 colored grasp 是附加变体，扰动中的五条空间接口曲线不是最初 taxonomy 的五类 | R2-m1 |
| 扰动坐标与字号 | 提高低噪声区可读性，标清实际 mm 数值，扩大附录字号并解释误差线 | R1-m2、R3-m3 |
| Figure 9 图注 | 明确显示 C/R 百分比，而不是直接显示原始 C、R 计数 | R1-m2 |
| Figure 1b 颜色词表 | 与实际两类一致，说明 Pick/Screw 和 Place/Push/Insert 分组；标明概念图性质 | R3-m1 |
| 6D grasp 命名 | 区分 2D target 加旋转的 6D 参数化，与完整 metric 6-DoF pose | R3-m2 |
| 删除隐含修订历史 | 直接讲当前结果，清理无出处的 earlier interpretation、previously suspected 等措辞 | R2-m2、R3-m4 |
| 真机标题与内容一致 | 限定为 qualitative physical demonstration，区分已有展示与未来计划 | R1-m3、R2-m4、R3-m5 |
| AutoMate 协议缩写 | 定义 ×1、fixed-hardest、SBC-off，说明各自的评测含义 | R3-m6 |

### Broad-interest / significance readout

这项工作的领域价值在于研究“不精确的高层决策以何种形式进入连续控制”，而非证明颜色点在所有任务上领先。若能建立可信控制，并区分策略在利用、纠正还是忽略引导，即使最后结果显示接口优势依赖任务与误差类型，也可能形成比单一排行榜更有价值的认识。

现有证据主要限于一个 action-expert 家族、三项长时程家具任务和 Insert-only 的规模扩展。它们不足以建立跨模型、跨技能词表或跨物理系统的普遍规律，但这不等于否认其作为 ICLR 领域研究的意义，也不构成必须增加所有类型 benchmark 的要求。

### Most important issues to resolve before a strong case is established

最先需要确认的是 **主表的核心对照是否能从现有同源数据中成立**，其次是 **tracking 的解释是否有直接动作响应证据**，以及 **VLM 的在线阶段管理范围是否与摘要一致**。这三项决定论文当前证据链能否成立。

在此基础上，是否保留强 TAGPoint 推荐取决于等信息量对照、不确定性和实际工程取舍。若这些证据暂不充分，仍可以保留 TAGPoint 作为具体候选，把中心贡献放在有控制支撑的接口比较发现上，而非把全部新实验都视为不可替代的投稿前提。

## Risk / unsupported claims

- 本轮是完整稿件审阅，不是实现与原始数据审计。没有据此判定数据造假、泄漏、实现错误或真实使用了 oracle。
- 所有共识都可回溯到独立报告；少数意见的严重程度未被改写成一致判断。模拟审稿人之间的重复也不是独立外部专家投票。
- 没有另查外部论文，不能确认 TAGPoint 的全球新颖性，或断言现有相关工作已经穷尽。对近邻工作的评价限于稿件自己的叙述。
- 未提供的定量真机结果、自主任务分解能力、颜色载体独立优势和跨技能词表扩展，不计入已建立的贡献；但不自动要求论文必须具备所有这些能力。
- 本次只新增审稿文件，不修改稿件、既有 OpenReview 意见文档或实验结果。独立报告冻结后未作共识导向的改写。

### Frozen report provenance

| 报告 | SHA256 |
| --- | --- |
| Reviewer 1 | `251EDA610B70D7B94E7C9567B1A59EEF7335E4BBB1D526FF6A28ACFB0832F46A` |
| Reviewer 2 | `CCC7211977B7AB96D3B05E645EA57831DBD7A499D29FE6D1681C4FC12C50ADCF` |
| Reviewer 3 | `58D7FF5042A0705A285FF2453AA999535A695D6915AE6184D44217A97B4482C3` |

新编译评审 PDF 的 SHA256 为 `17F891BB2A203E0E7904461F98459F6184B2E5A0656DB6B788C9781FD5F3EC2E`。该 PDF 是冻结评审材料，不替换 Overleaf 项目中的原文件。
