# 基底节如何压住多余动作：用运动障碍当"自然实验"，并找出可借给 RL 抖动问题的计算原理

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../运动神经科学对抑制抖动的启示.md)。疾病与机器人只作机制类比；题录核实不等于内容或因果核实，翻转率不能单独确定频率与振荡来源。

> **标注约定**
> - 【已核】：本次检索结果里看到了该文献的书目信息（作者、年份、刊名、卷期页或 DOI 至少大部分一致）。内容只看了摘要或摘要级转述，没读全文，除非另有说明。
> - 【记】：书目和内容凭记忆写，本次没有检索核对。写进 BibTeX 之前要再核一遍。
> - 【推测】：从文献推出来、但没有直接证据支持的想法，尤其是"机制 → RL 做法"的对应。
> - 名词：GPi = 苍白球内侧部（globus pallidus internus），GPe = 苍白球外侧部，SNr = 黑质网状部，STN = 丘脑底核，SPN = 纹状体投射神经元（又叫 MSN），D1/D2 = 两类多巴胺受体。GPi 和 SNr 合称"输出核团"，它们是 GABA 能的抑制性神经元，投射到丘脑和脑干运动中枢。

---

## 1. 直接、间接、超直接三条通路各做什么；GPi/SNr 的紧张性抑制怎样充当默认"刹车"；Mink 的"聚焦选择 + 周边抑制"现在还被接受吗

### Takeaway
基底节的输出核团（GPi/SNr）在安静时持续高频放电（猴 GPi 约 70 次/秒），一直抑制丘脑和脑干的运动中枢，所以**默认状态是"不动"**。要做某个动作，就让对应那一路输出暂停，也就是"去抑制"。经典模型里，直接通路负责去抑制（放行），间接通路和超直接通路负责加强抑制（刹车）；Mink 1996 把它概括为"对选中动作做聚焦的去抑制，对周围竞争动作做加强抑制"。这个框架今天仍是解释运动障碍的主流语言，但有三点争议：两条通路在动作时其实是**同时激活**的；苍白球输出的变化常常发生在动作开始**之后**；切除苍白球并不会产生预测中的大量多余动作。目前更稳妥的说法是：基底节既参与"选哪个动作"，也参与"动作做多快、多用力"。

### Cited Findings

**经典的"放行/刹车"模型**
- 经典的"速率模型"（rate model）：直接通路（表达 D1 的 SPN → GPi/SNr）抑制输出核团，从而放行运动；间接通路（表达 D2 的 SPN → GPe → STN → GPi/SNr）最终加强输出核团的放电，从而抑制运动。这个模型的预测是：输出核团放电太多 → 少动症（如帕金森）；放电太少 → 多动症（如舞蹈症、偏身投掷）。— [Albin, Young & Penney 1989, TINS](https://doi.org/10.1016/0166-2236(89)90074-X)【记】；[DeLong 1990, TINS](https://doi.org/10.1016/0166-2236(90)90110-V)【记】
- "去抑制"是基底节的基本工作方式：SNr 神经元持续放电，抑制上丘；扫视（眼跳）之前 SNr 放电暂停，上丘被放行，眼睛才跳。— [Hikosaka, Takikawa & Kawagoe 2000, Physiol Rev](https://doi.org/10.1152/physrev.2000.80.3.953)【记，内容凭记忆】；同一观点见 Chevalier & Deniau 1990, TINS 13(7):277–280, "Disinhibition as a basic process in the expression of striatal functions"【记，DOI 未知】
- 输出核团的紧张性放电有定量数据：两只猴子做"保持不动"任务时，GPi 平均放电约 69.8 次/秒，GPe 约 63.6 次/秒；用兴奋毒素损毁 STN 后分别降到 47.4 和 41.0 次/秒。作者据此认为 STN 是两个苍白球节段的主要兴奋性来源，多动来自 GPi 输出下降。— [Hamada & DeLong 1992b, J Neurophysiol 68(5):1859–1866](https://doi.org/10.1152/jn.1992.68.5.1859)【已核书目，DOI 按该刊格式推断】
- Mink 2018 对这套"刹车"说法的最新复述：基底节输出像一套刹车系统；某个动作开始时，供给该动作的模式发生器的那部分输出神经元放电减少，把它放出来；结果是对目标动作的聚焦选择，加上对竞争动作的周边抑制。他认为"同时压住竞争动作"至少和"选中目标动作"一样重要。— [Mink 2018, Eur J Paediatr Neurol 22(2):225–229](https://doi.org/10.1016/j.ejpn.2018.01.005)【已核】
- Mink 1996 原始假说：基底节不产生动作，而是广泛抑制竞争的运动机制，同时对选中的那个解除抑制；不能抑制竞争的运动程序，会表现为动作变慢、姿势异常和不自主的肌肉活动。— [Mink 1996, Prog Neurobiol 50(4):381–425](https://doi.org/10.1016/S0301-0082(96)00042-1)【已核】

**超直接通路：最快的全局刹车**
- 超直接通路（皮层 → STN → GPi）绕过纹状体，传导时间比经纹状体的两条通路短，给苍白球送来强兴奋输入。— [Nambu, Tokuno & Takada 2002, Neurosci Res 43(2):111–117](https://doi.org/10.1016/S0168-0102(02)00027-5)【已核书目；DOI 凭记忆】
- 刺激运动皮层时，GPi 神经元出现"三相反应"：早期兴奋（归因于超直接通路）→ 抑制（直接通路）→ 晚期兴奋（间接通路）。后来用免疫毒素选择性去掉超直接通路后，早期兴奋显著减小，后两相不受影响。— [Front. Neural Circuits 2013 综述, doi:10.3389/fncir.2013.00140](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2013.00140/full)（作者和标题本次未核）
**"聚焦选择 + 周边抑制"的证据现状**
- 支持一方：Boraud 等人的记录被引用为支持 Mink 假说的证据，理由是用经典"方框模型"解释不了。— [Mink 1996 检索摘要](https://opact.sdu.edu.tr/vufind/SummonRecord/FETCH-LOGICAL-c509t-37676323085b998bd6978c1a47209d8a5e38dee54405f30d2099b18be68181dd3)（转述，未看到 Boraud 原文）
- 支持一方：两条通路在动作开始时同时激活（见第 3 节 Cui 2013），常被解读为"直接通路放行选中动作，间接通路压住周边动作"，与 Mink 的中心—周边结构相容。— [Cui et al. 2013 评论汇总](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2013.00118/full)
- 反对或复杂化一方 ①：在正常猴子身上损毁苍白球，结果是反应时间正常、肌肉共收缩、动作变慢。这三点直接写在论文标题里，说明拿掉输出核团后，动作仍能按时启动，主要坏的是"动作质量"。— [Mink & Thach 1991, J Neurophysiol 65(2):330](https://doi.org/10.1152/jn.1991.65.2.330)【已核书目，DOI 按该刊格式推断；只核了标题】
- 反对或复杂化一方 ②：用蝇蕈醇（muscimol，GABA-A 激动剂）让猴子 GPi 感觉运动区失活后，单个伸手动作变慢、落点不准（dysmetria），但熟练序列和随机序列受影响的程度几乎一样，熟练序列流畅的预测性执行也保留了。作者的结论是基底节管的是"运动学参数，而不是习惯"。— [Desmurget & Turner 2010, J Neurosci 30(22):7685](https://pubmed.ncbi.nlm.nih.gov/20519543/)【已核】
- 同一组作者的综述认为，这些结果给"基底节负责选择动作、抑制不想要的反应、在线纠错、存储熟练技能"这些理论都带来了问题，提出基底节更像"有活力的导师"（vigorous tutor）：调节动作的活力，并教会皮层。— [Turner & Desmurget 2010, Curr Opin Neurobiol](https://pmc.ncbi.nlm.nih.gov/articles/PMC3025075)【已核标题；卷期页凭记忆：20(6):704–716】
- 反对或复杂化一方 ③（"立体定向手术悖论"）：按模型预测，损毁运动丘脑或苍白球应当损害自主运动；但帕金森病人做这类手术后，强直和震颤改善，运动迟缓不加重，也不经常出现异动。Marsden & Obeso 推测：真正让皮层动作得以执行的是 GPi/SNr 放电的"暂停"，而 GPi 放电"增加"可能主要用于抑制不想要的动作；整个回路属于一个分布式运动系统，没有纹状体—苍白球—丘脑—皮层反馈也能工作，只是不完美。— [Marsden & Obeso 1994, Brain 117(4):877–897](https://doi.org/10.1093/brain/117.4.877)【已核书目；DOI 凭记忆】
- 2011 年的综述仍把这一点列为基底节模型的"悖论"之一，并指出苍白球切除术反而减少异动，与模型预测相反。— [Obeso & Lanciego 2011, Front Neuroanat 5:39](https://www.frontiersin.org/articles/10.3389/fnana.2011.00039)【已核】
- 关于肌张力障碍中的周边抑制：周边抑制在局灶性手部肌张力障碍中减弱，这可能让运动指令难以"聚焦"并出现溢出；但目前**没有决定性证据**把这种抑制缺失归到基底节或小脑网络的某个具体功能障碍上。— [Quartarone & Hallett 2013, Emerging concepts in the physiological basis of dystonia, PMC4159671](https://pmc.ncbi.nlm.nih.gov/articles/PMC4159671)（题录已更正；本段内容仍沿用原核实等级）

### Inferences
- 三相反应的一种读法：超直接通路先给一个全局"停"，然后直接通路放行选中动作，最后间接通路再把其余动作压住，即"先全局停、再选择性放、再收紧周边"。【推测：这是对 Nambu 三相反应的功能解读，潜伏期数字见 Gaps】
- "默认刹车 + 选择性放行"作为**计算原理**仍然站得住：GPi/SNr 的紧张性抑制、扫视前的放电暂停、STN 损毁后输出下降并出现多动，这三类证据彼此一致。有争议的是**实现细节**：两条通路是不是"一油门一刹车"，以及基底节到底在"选动作"还是在"调活力"。
- 对机器人最有用的一点：在大脑里，"不动"是**结构上的默认值**，不是靠额外惩罚学出来的；任何动作都要主动解除抑制才能出现。相比之下，PPO 策略的"默认值"是 MLP 在当前观测下恰好输出的东西，网络结构里不存在一个"不动"的零点。这是第 5 节大部分建议的出发点。【推测】
- Mink & Thach 1991 的"拿掉 GPi → 共收缩、动作慢、但反应时间正常"说明：刹车系统坏了时，首先坏的是**动作的干净程度**（拮抗肌一起用力、动作拖泥带水），而不是"能不能启动"。这和机器人"能完成大动作，但附带大量小抖动和无用动作"的表现在形式上相似。【推测】

### Gaps
- 没有拿到 Nambu 三相反应的具体潜伏期（早期兴奋、抑制、晚期兴奋各多少毫秒）。需要查 Nambu 等 2000 年 J Neurophysiol 原文。
- 没有找到直接测量"周边抑制"在 GPi 单神经元层面是否存在的系统性研究（即：做一个动作时，与其他身体部位相关的 GPi 神经元是否放电增加）。Mink 1996 原文和 Boraud 的记录本次都没读到全文。
- Chevalier & Deniau 1990 的 DOI 没核到。

---

## 2. 运动障碍作为"自然实验"：亨廷顿舞蹈症、偏身投掷症、帕金森病、肌张力障碍、抽动障碍各自说明了什么

### Takeaway
五种病可以排在一根"刹车强度"轴上，外加两种"刹车失去选择性"的情况。**刹车太弱**：亨廷顿病早期先丢间接通路神经元，于是出现舞蹈样多余动作；偏身投掷症是 STN 受损，GPi 输出下降，出现大幅度的近端甩动。**刹车太强**：帕金森病缺多巴胺，间接通路占上风，出现运动迟缓、强直，以及 β 频段（约 13–30 Hz）的病理同步。**刹车失去选择性**：肌张力障碍是周边抑制减弱，表现为拮抗肌共收缩和向无关肌肉的"溢出"；抽动是纹状体局部去抑制，放出一个离散、刻板的动作程序。对机器人而言，最重要的教训有两条。一是**多余动作来自"刹车缺失或失去选择性"，不是来自"选错动作"**。二是**刹车过强本身也是一种病**：帕金森样的整体压制会让动作慢、启动难。

### Cited Findings

**亨廷顿舞蹈症（Huntington's disease, HD）：先丢间接通路**
- 17 例 HD 标本的免疫组化：在早期和中期，投射到 GPe 的含脑啡肽神经元（即间接通路 SPN）受损远重于投射到 GPi 的含 P 物质神经元（直接通路）；到最晚期，所有投射都减少。— [Reiner et al. 1988, PNAS 85(15):5733–5737](https://pmc.ncbi.nlm.nih.gov/articles/PMC281835)【已核】
- 症状前的基因携带者已经有选择性的纹状体—GPe 神经元丢失，而投射到 GPi 的神经元在症状前和症状早期相对保留。— [Albin et al. 1992, Ann Neurol 31(4):425](https://doi.org/10.1002/ana.410310412)【已核 DOI；卷期页凭记忆】
- 按经典模型，间接通路丢失 → GPe 去抑制 → STN 被更多抑制 → GPi 输出下降 → 丘脑去抑制 → 不想要的动作片段漏出来，表现为舞蹈样运动（不规则、短暂、在身体各处游走的多余动作）。— [Albin, Young & Penney 1989](https://doi.org/10.1016/0166-2236(89)90074-X)【记】

**偏身投掷症（hemiballismus）：STN 损毁 → 失去"刹车的油门"**
- 猴子 STN 被兴奋毒素损毁后 60–80 分钟，对侧肢体出现严重的不自主运动，**近端关节（肩、髋）比远端更严重**，持续不超过 4 小时（这是急性药物损毁模型）。— [Hamada & DeLong 1992a, J Neurophysiol 68(5):1850–1858](https://doi.org/10.1152/jn.1992.68.5.1850)【已核书目，DOI 按格式推断】
- 同一批损毁让 GPi 在"主动保持不动"时的放电从约 69.8 降到 47.4 次/秒，作者认为多动来自 GPi 输出下降。— [Hamada & DeLong 1992b](https://doi.org/10.1152/jn.1992.68.5.1859)【已核书目】
- 临床修正：偏身投掷长期被当作 STN 损伤几乎特有的体征，但后来的病例报告里 STN 直接受累的只占少数；非酮症高渗性高血糖、HIV 并发症等是常被忽视的原因；多数病例预后良好，很多会自发缓解。— [Postuma & Lang 2003, Lancet Neurol 2(11):661–668](https://doi.org/10.1016/S1474-4422(03)00554-4)【已核卷期页；DOI 凭记忆】
- 另一篇综述也说，偏身投掷最经典地与 STN 缺血有关，但多数病例的病灶在 STN 以外的基底节结构。— [PMC6472248 综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC6472248)（标题作者未核）

**帕金森病（Parkinson's disease, PD）：刹车太强，外加病理振荡**
- 用光遗传学在小鼠身上直接测试经典模型：双侧激活间接通路 SPN 产生类帕金森状态，表现为冻结增加、运动迟缓、运动启动减少；在帕金森小鼠模型中激活直接通路，可以完全挽救冻结、运动迟缓和运动启动的缺陷。— [Kravitz et al. 2010, Nature 466:622–626](https://pubmed.ncbi.nlm.nih.gov/20613723/)【已核】
- β 振荡与症状相关：9 名 PD 病人的 STN 局部场电位，用左旋多巴后 8–35 Hz 活动的下降幅度与对侧 UPDRS 运动评分改善相关（r = 0.811, P < 0.001），也与少动—强直分项相关。样本只有 9 人（17 个半球），属于初步结果。— [Kühn et al. 2006, Eur J Neurosci 23:1956–1960](https://doi.org/10.1111/j.1460-9568.2006.04717.x)【已核书目；DOI 凭记忆】
- β 被提出为"维持现状"的信号：当系统打算或预期保持当前感觉运动状态时 β 增强，预期变化时减弱；**病理性 β 增强会导致"现状"异常持续**，灵活的行为控制变差。这是 Opinion/综述性质的假说。— [Engel & Fries 2010, Curr Opin Neurobiol 20(2):156–165](https://pubmed.ncbi.nlm.nih.gov/20359884)【已核】
- 另一种表述：β 活动反映"马上需要一个新的自主动作"的可能性，并受作用在基底节皮层输入处的净多巴胺水平调节；多巴胺缺失会让这一功能失效，药物提高多巴胺能活动后可以恢复。— [Jenkinson & Brown 2011, TINS 34(12):611–618](https://doi.org/10.1016/j.tins.2011.09.003)【已核；作者自己说明是假说】
- 因果性证据：用 20 Hz 经颅交流电刺激增强皮层 β，健康人的动作变慢。— [Pogosyan et al. 2009, Curr Biol 19(19):1637–1641](https://doi.org/10.1016/j.cub.2009.07.074)【记，效应量未核】
- 闭环"按需刹车"比持续刹车好：8 名晚期 PD 病人用 STN 的 β 信号触发的自适应 DBS（aDBS），运动评分在非盲和盲评下分别改善 66% 和 50%，比持续 DBS 多改善 29% 和 27%，刺激时间减少 56%，也优于随机间歇刺激。— [Little et al. 2013, Ann Neurol 74(3):449–457](https://pubmed.ncbi.nlm.nih.gov/23852650/)【已核】
- 静止性震颤：经典教科书频率是 4–6 Hz，但本次检索看到的二手来源写的是 4–7 Hz，MDS 2018 共识原文中的数字没有核到。— [Bhatia et al. 2018 MDS 震颤分类共识, Mov Disord](https://doi.org/10.1002/mds.27121)（频率数字未在原文核实）
- 震颤的"调光开关"模型：基底节触发震颤发作（开关），小脑—丘脑—皮层回路产生并放大震颤（调光器）。也就是说，震颤是两个回路相互作用的结果，不是单一结构的输出。— [Helmich et al. 2012, Brain 135(11):3206–3226](https://pmc.ncbi.nlm.nih.gov/articles/PMC3501966)【已核】
- PD 的"慢"不等于"不能快"：PD 病人在速度—准确度任务中与对照组一样准，但需要更多次尝试才能达到规定的快速度，表现为不愿意快速移动。作者解释为：运动迟缓是一种隐含的决定，因为正常速度所需能量的成本/收益比在病人那里变了；多巴胺可能是一种隐含的"运动动机"信号。— [Mazzoni, Hristova & Krakauer 2007, J Neurosci 27(27):7105–7116](https://pubmed.ncbi.nlm.nih.gov/17611263/)【已核】

**肌张力障碍（dystonia）：失去周边抑制 → 共收缩和溢出**
- 拮抗肌共收缩、肌电"溢出"到不该参与的肌肉，是所有肌张力障碍动作（无论随意还是不随意）的典型特征；作者认为原发性肌张力障碍来自基底节功能紊乱，特别是纹状体对 GPi/SNr 的控制。— [Berardelli et al. 1998, Brain 121(7):1195–1212](https://doi.org/10.1093/brain/121.7.1195)【已核】
- 用随意屈食指触发 TMS 测周边抑制：局灶性手部肌张力障碍病人的周边抑制受损，支持"周边抑制受损是肌张力障碍主要病理机制"的观点。— [Sohn & Hallett 2004, Ann Neurol 56(4):595–599](https://doi.org/10.1002/ana.20270)【已核】
- 后续工作：Beck 等 2008 报告局灶性手部肌张力障碍在动作启动期选择性减少短间隔皮层内抑制和周边抑制；Kang、Hallett & Sohn 2012 发现练习同步动作会减弱周边抑制。— [Sohn & Hallett 2004 检索结果中的后续引用](https://ir.ymlib.yonsei.ac.kr/handle/22282913/178801?mode=full)（二手转述）
- Mink 认为，"肌张力障碍可能来自高度重复的熟练动作引起的异常用进性可塑性"这一想法，源于多巴胺调节纹状体对皮层输入的响应这类工作。— [Mink 2018](https://doi.org/10.1016/j.ejpn.2018.01.005)【已核】
- 争议：没有决定性证据把抑制缺失归到基底节还是小脑。— [PMC4159671](https://pmc.ncbi.nlm.nih.gov/articles/PMC4159671)

**抽动障碍 / Tourette：局部去抑制放出一段完整程序**
- Mink 2001 的模型：基底节负责选择并压住竞争行为；以此为基础，可以把具体神经机制和 Tourette 的具体症状对应起来。— [Mink 2001, Pediatr Neurol 25(3):190–198](https://www.qxmd.com/r/11587872)【已核书目；DOI 未核】
- 猴子模型：在纹状体局部注射 GABA-A 拮抗剂造成局部去抑制，诱发运动抽动；抽动时运动皮层和 GPe 出现明显的相位性放电兴奋，GPi 出现相位性抑制，即"GPi 局部松刹车 → 皮层放出抽动"。— [McCairn et al. 2009, Brain（PMID 19506070）](https://pubmed.ncbi.nlm.nih.gov/19506070/)【已核标题与 PMID；作者顺序凭记忆】；同组在大鼠上也做出了"纹状体去抑制诱发运动抽动"的模型 — [Bronfeld et al. 2013, Front Syst Neurosci 7:50](https://www.frontiersin.org/articles/10.3389/fnsys.2013.00050)【已核标题；作者凭记忆】
- 同组综述的概括：抽动伴随整个皮层—基底节通路上的相位性活动变化，最终是皮层被去抑制，放出一次抽动。— [Bronfeld/Bar-Gad 组综述, PMC3776161](https://pmc.ncbi.nlm.nih.gov/articles/PMC3776161)（标题未核）
- Tourette 是一种受发育调控的神经行为障碍，表现为不自主、刻板、重复的动作。— [Albin & Mink 2006, TINS 29(3):175–182](https://doi.org/10.1016/j.tins.2006.01.001)【已核】

### Inferences
- 把五种病按"刹车"整理成一张表，用来对照机器人的症状。【推测：这张表本身是整理，各行的神经科学部分见上面的引用】

| 疾病 | 坏在哪里 | 输出核团刹车 | 症状特征 | 对应的计算原理 | 机器人里最像的现象 |
|---|---|---|---|---|---|
| 亨廷顿（早期） | 间接通路 SPN 先丢 | 变弱，且不再按动作区分 | 不规则、游走的动作片段 | 缺少"对未选中动作的压制" | 等待时的随机小动作、原地踏步 |
| 偏身投掷 | STN（刹车的兴奋来源） | 明显变弱（GPi 约 70→47 次/秒） | 近端大幅甩动 | 没有紧张性默认抑制，肢体就自由乱动 | 左臂在等待时以 2–7 rad/s 乱挥 |
| 帕金森 | 多巴胺缺失 | 过强，且出现 β 同步 | 慢、难启动、强直、4–6(7) Hz 震颤 | 全局刹车过强、"维持现状"信号病理性持续；回路振荡 | 加罚项后机器人变"迟缓"、任务失败 |
| 肌张力障碍 | 周边抑制减弱（基底节和/或小脑） | 失去空间选择性 | 共收缩、溢出到无关肌肉 | 选中动作时没有同时压住"邻居" | 右臂挥拍时左臂和躯干跟着动（待验证） |
| 抽动 | 纹状体局部去抑制 | 局部、短暂地松开 | 离散、刻板、可识别的动作 | 选择层里的局部"热点"放出整段程序 | 特定观测下突然出现的一两步踏步（待验证） |

- 机器人的"每步方向翻转 15–25%"（按 Δa 的方向翻转统计；15–25% 不能推出 25 Hz，需测功率谱）在形式上更像**回路振荡**（PD 的 β 或震颤），而不是"选错动作"。在生物里，这类振荡来自有延迟、有增益的闭环；在机器人里，"上一步动作"作为观测输入，让策略本身变成一个离散时间的闭环 a_t = π(o_t, a_{t−1})。【推测】
- PD 和 aDBS 的对照给出一个重要的反面教训：**全局、常开的刹车**会让人变慢、难启动；**只在病理信号出现时才施加的刹车**（aDBS 用 β 触发，刺激时间少 56%，效果反而更好）才同时保住了功能。机器人加上全程罚项后任务失败，形式上很像前者。【推测】
- 偏身投掷的"近端重于远端"和机器人左臂主要是肩部大幅摆动的现象，形式上一致：近端关节惯量大、自由度少，一旦没有约束就会大幅度摆。这只是形式类比，没有机理上的对应证据。【推测】

### Gaps
- 舞蹈样动作和偏身投掷的定量运动学（频率、幅度、持续时间分布）没有找到可靠来源。
- 帕金森病人做 STN 损毁手术（subthalamotomy）后，持续性偏身投掷似乎少见（即 STN 层面也有类似 Marsden & Obeso 的"悖论"），但发生率的具体数字没有核到（印象中 Alvarez 等 2005 年在 Brain 上报告过相关数据，本次没有检索）。
- Tourette 的先兆冲动、抽动可暂时压制、抽动的典型持续时间，本次没有核到一手来源。
- 静止性震颤频率"4–6 Hz"还是"4–7 Hz"的权威出处（MDS 2018 共识原文）没有直接核实。
- β 的常用频段"13–30 Hz"是凭记忆写的；本次核实的 Kühn 2006 用的是 8–35 Hz。

---

## 3. Go/NoGo 学习、停止信号与超直接通路、动作选择模型，以及这些模型现在的证据状况

### Takeaway
三类计算模型各抓住一个侧面。①**动作选择模型**（Redgrave 1999；Gurney、Prescott & Redgrave 2001；Bogacz & Gurney 2007）：把基底节看成一个中央"开关"，多个动作通道按"显著性"竞争，输出核团对赢家去抑制；Bogacz & Gurney 证明这套解剖结构可以实现渐近最优的多假设序贯检验（MSPRT）。②**Go/NoGo 学习模型**（Frank 2005 及后续 OpAL）：D1 通路从正预测误差学"Go"，D2 通路从负预测误差学"NoGo"，两套权重分开存，选择时由多巴胺水平决定各自的分量。③**停止/保持模型**（Frank 2006 "hold your horses"；Aron；Schmidt 2013；Mallet 2016）：选项冲突或出现停止信号时，STN 通过超直接通路提高全局决策阈值，先"暂停"，然后由 GPe 的 arkypallidal 细胞向纹状体发信号"取消"。证据状况：选择和停止的电路证据比较扎实，但"两条通路一油门一刹车、彼此对立"这一点已被 Cui 2013、Tecuapetla 2016、Yttri & Dudman 2016 等证据修正：两条通路在动作时共同激活，二者之间的协调模式才是关键，而且两者都能双向调节动作速度。

### Cited Findings

**动作选择模型**
- Redgrave 等提出，基底节是脊椎动物对"选择问题"的解决方案：多个功能系统争夺有限的运动资源，基底节作为中央开关来仲裁。— [Redgrave, Prescott & Gurney 1999, Neuroscience 89(4):1009–1023](https://doi.org/10.1016/S0306-4522(98)00319-4)【记】
- GPR 模型（Gurney, Prescott & Redgrave 2001）：每个动作的倾向用一个标量"显著性"（salience）编码，选择问题因此变成信号选择问题；基底节被重新划分为"选择通路"和"控制通路"，取代传统的直接/间接划分。第二部分报告了容量随通道数扩展、选择性增强、多巴胺协同调制等性质，并与 GP 和 SNr 数据比较。— [Gurney et al. 2001 I, Biol Cybern 84(6):401–410](https://doi.org/10.1007/PL00007984)；[II, 411–423](https://doi.org/10.1007/PL00007985)【已核卷期页；DOI 凭记忆】；回顾见 [Humphries & Gurney 2021, Biol Cybern 115(4):323–329, arXiv:2104.14364](https://arxiv.org/abs/2104.14364)【已核】
- Bogacz & Gurney 2007：皮层各区积累支持各个备选动作的证据，基底节作为中央开关门控行为请求；皮层—基底节回路的许多解剖和生理特征恰好是实现 MSPRT（渐近最优的统计决策检验）所需要的；作者称该实现在结构和参数上都稳健，并优于其他神经决策候选方案。— [Bogacz & Gurney 2007, Neural Comput 19(2):442–477](https://pubmed.ncbi.nlm.nih.gov/17206871/)【已核】
- **机器人验证**：把基底节计算模型装进机器人，让它在一个受动物观察启发的任务中控制动作选择；模型在多种感觉和动机条件下都能有效选择，但**面对多个高显著性备选项时，机器人会出现"行为瓦解"**（behavioral disintegration），类似动物在冲突情境下的表现；模型还能解释行为切换和序列方面的神经生物学发现。— [Prescott, Montes González, Gurney, Humphries & Redgrave 2006, Neural Netw 19(1):31–61](https://eprints.whiterose.ac.uk/107037)【已核】

**Go/NoGo 学习（D1/D2）**
- Frank 的神经网络模型：多巴胺爆发强化 D1 的"Go"突触，多巴胺低谷强化 D2 的"NoGo"突触；PD 病人停药时更会从负反馈中学习，服药时更会从正反馈中学习。— [Frank, Seeberger & O'Reilly 2004, Science 306:1940–1943](https://doi.org/10.1126/science.1102941)【记】；[Frank 2005, J Cogn Neurosci 17(1):51–72](https://doi.org/10.1162/0898929052880093)【记】
- OpAL 模型：G（Go）和 N（NoGo）两套"演员"权重分别学习，选择时多巴胺水平决定收益和代价哪个权重更大。— [Collins & Frank 2014, Psychol Rev 121(3):337–366](https://doi.org/10.1037/a0037015)【记】
- OpAL*：对立通路分别记住每个动作的好结果和坏结果历史，多巴胺加强最适合当前环境的那条通路；多巴胺水平由一个"元评论家"根据整体环境有多"富"来设定；相比其他模型，它的优势在**奖励稀疏、动作空间大**时最明显，而且这些优势依赖于以前被看作病理性的对立和非线性 Hebb 可塑性；多巴胺升高让收益权重压过代价，降低时反过来。— [Jaskir & Frank 2023, eLife 12:e85107](https://elifesciences.org/articles/85107)【已核】
- 生物学上的"正负分开学"另有一种形式：不同多巴胺神经元对正、负预测误差的缩放比例不同，与分布式 RL 的预测一致。— [Dabney et al. 2020, Nature 577:671–675](https://doi.org/10.1038/s41586-019-1924-6)【记】

**停止信号、"hold your horses"与超直接通路**
- Frank 2006：STN 随选项冲突增大而提高决策阈值，给系统争取时间去挑最好的选项，从而防止纹状体过早选定。— [Frank 2006, Neural Netw 19(8):1120–1136](https://doi.org/10.1016/j.neunet.2006.03.006)【已核】
- 临床检验：接受 STN 深部脑刺激（DBS）的 PD 病人在高冲突选择中更冲动（反应更快、更易选错）。— [Frank, Samanta, Moustafa & Sherman 2007, Science 318:1309–1312](https://doi.org/10.1126/science.1146157)【已核标题；内容凭记忆】
- STN 刺激会逆转内侧额叶 θ 活动对决策阈值的影响，即切断"冲突时提高阈值"的信号通路。— [Cavanagh et al. 2011, Nat Neurosci 14(11):1462–1467](https://doi.org/10.1038/nn.2925)【已核 DOI；内容凭记忆】
- 人类 fMRI 停止信号任务中，STN 活动与成功停止相关，并与右侧额下回构成停止网络。— [Aron & Poldrack 2006, J Neurosci 26(9):2424–2433](https://doi.org/10.1523/JNEUROSCI.4682-05.2006)【记】
- **大鼠停止任务的时序**：STN 对停止信号的反应峰值约在信号后 15 ms，且成功停和失败停没有差别；SNr 的峰值约在 36 ms，显著晚于 STN（同场记录的配对中，STN 平均早 13.6 ms），而且 **SNr 只在成功停止的试次里对停止信号有反应**。作者解释为"竞赛"：STN 带来的停止兴奋要赶在纹状体的运动相关抑制之前到达 SNr，后者会造成一个"不可撤回点"。SNr 为运动输出提供紧张性抑制，多数快速停止反应的 SNr 单元在动作启动前也明显降低放电。— [Schmidt, Leventhal, Mallet, Chen & Berke 2013, Nat Neurosci 16(8):1118–1124](https://pmc.ncbi.nlm.nih.gov/articles/PMC3733500)【已核，读了正文的时序部分】
- **两步停止**：GPe 中 arkypallidal 细胞对停止信号的反应比 prototypical 细胞更早、更强，并且只对停止信号有选择性；时序与纹状体中正在发展的 Go 活动被压下去的时间吻合。作者提出两步模型：先经 STN→SNr 通路"暂停"正在准备的动作，再由 arkypallidal 细胞投射到纹状体"取消"它。— [Mallet et al. 2016, Neuron 89(2):308–316](https://pmc.ncbi.nlm.nih.gov/articles/PMC4871723)【已核】
- **全局性**：意外事件（动作错误、意外结果、意外的知觉事件）会招募同一个额叶—基底节停止网络，产生**全局性**的运动抑制；TMS 显示意外事件和明确的停止一样，会降低与任务无关肌肉的皮质脊髓兴奋性。— [Wessel & Aron 2017, Neuron 93(2):259–280](https://pmc.ncbi.nlm.nih.gov/articles/PMC5260803)【已核】

**证据现状：从"对立"到"协调"**
- 两条通路同时激活：在 D1-Cre 和 A2A-Cre 小鼠背侧纹状体中用 GCaMP3 光纤记录，两条通路的 SPN 在动作启动时都短暂激活，不动时都不激活；一侧半球两条通路的共同激活先于对侧方向的运动，并能预测 500 ms 内会出现哪种动作。这对"油门—刹车"比喻提出了挑战。— [Cui et al. 2013, Nature 494(7436):238–242](https://doi.org/10.1038/nature11846)【已核卷期页；DOI 凭记忆】；评论见 [Frontiers in Neurology 2013](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2013.00118/full)
- 两条通路互补：用状态依赖的光遗传学操作，发现两条通路都是平滑启动和执行熟练动作序列所必需的；启动前操作纹状体—黑质（直接）通路会**延迟**启动，操作纹状体—苍白球（间接）通路会**中止**启动；启动后，增强直接通路会轻微延续序列，操作间接通路则会让序列停下。作者提出"支持—许可"模型：起作用的是两条通路之间的协调活动模式，而不是各自的总量。— [Tecuapetla, Jin, Lima & Costa 2016, Cell 166(3):703–715](https://pubmed.ncbi.nlm.nih.gov/27453468/)【已核】
- 两条通路都能双向调速度：在动作进行中做闭环、按细胞类型的刺激，激活任一通路都能让速度持续、特异地上升或下降，而**不影响动作选择或动机**；效应在多次试次中累积，刺激停止后仍持续，被多巴胺拮抗剂消除。— [Yttri & Dudman 2016, Nature 533:402–406](https://pmc.ncbi.nlm.nih.gov/articles/PMC4873380)【已核】
- 纹状体以"亚秒级行为音节"为单位做选择：自由活动小鼠的背外侧纹状体（DLS）神经元编码亚秒级三维行为片段（音节）的身份和顺序，两条通路之间的快速去相关有助于这种编码；损毁 DLS 后，探索和气味诱发行为中的序列组装出问题。— [Markowitz et al. 2018, Cell 174(1):44–58](https://pubmed.ncbi.nlm.nih.gov/29779950/)【已核】
- 运动程序的整体开关：基底节通过中脑运动区（MLR）的谷氨酸能神经元控制行走；这群神经元编码运动状态和速度，对行走既必要又充分，并被基底节选择性支配；直接通路激活它，间接通路抑制它，这是基底节双向控制行走所必需的。— [Roseberry et al. 2016, Cell 164(3):526–537](https://pmc.ncbi.nlm.nih.gov/articles/PMC4733247)【已核】

### Inferences
- 修正后的图景对 RL 更有用："选择"不是一个油门对一个刹车，而是**每个时刻对一组动作程序的协调模式**：放行一个，同时压住与它竞争的。这更接近带门控的混合专家（mixture of experts）或"选择 + 抑制"的双头结构，而不是单纯在奖励里加一个负项。【推测】
- Prescott 2006 的"行为瓦解"值得重视：基底节式的选择器在多个高显著性选项势均力敌时会来回切换。机器人"该站却原地踏步"，可能就是策略在"走"和"站"两个模式的边界附近来回切换。GPR 一类模型靠丘脑—皮层正反馈给已选动作加"惯性"，以抑制这种抖动（这一点凭记忆，见 Gaps）。在 RL 里，对应的是**承诺/滞回**机制。【推测】
- Schmidt 2013 的"不可撤回点"和 Mallet 2016 的"先暂停、后取消"给出一个时序原则：停止要比"走"更快，而且越早越容易停。对 50 Hz 的策略（每步 20 ms）来说，一个"停"的决策需要在一两步内完成，否则动作已经被执行出去。【推测】
- Yttri & Dudman 说明"多快"可以和"选哪个"分开调。机器人加罚项后变慢，可能是把"活力"这一维压低了，而"选哪个动作"的问题（站还是走）并没有解决。【推测】

### Gaps
- GPR 或 Prescott 2006 是否明确用丘脑—皮层正反馈来防止来回切换，本次没读原文核实（只核了"高显著性竞争 → 行为瓦解"）。
- Frank 2007 Science 的具体效应量（冲突试次反应时缩短多少）没有核实。
- Aron & Poldrack 2006 的具体结果没有在本次检索中核实。
- 关于"两条通路共激活"能否解释周边抑制，本次没找到直接实验：即在同一动作中，压制竞争动作的间接通路 SPN 和放行目标动作的直接通路 SPN，是否属于不同的动作通道。

---

## 4. 多巴胺、活力与机会成本：大脑怎样决定"这时候不该动"

### Takeaway
规范性理论把"动不动、动多快"看成一笔经济账：动得快能更早拿到奖励，但要付出能量代价。时间本身也有价格，即机会成本，等于"本来每秒能赚到的平均奖励"。Niv 等 2007 提出，紧张性多巴胺报告的正是这个平均奖励率。平均奖励率高，慢下来的代价就大，所以动作更有活力；平均奖励率低或眼下没东西可赢，最优选择就是慢下来、少动、不动。Shadmehr 一系列工作把"活力"（vigor，1/(反应时 + 运动时间)，按距离归一化）当作主观效用的实时读数。Mazzoni 2007 把帕金森的运动迟缓重新解释为"动作的能量成本被高估"，而不是"不能动快"。对机器人的直接启示是：**"何时不动"应当来自"此刻动的收益小于成本"，而且这个成本应随"此刻有多少可赢"变化**，而不是在所有时刻施加同一个固定惩罚。

### Cited Findings
- Niv 等人的平均奖励 RL 模型：被试同时选择做什么动作和多久之后做；最优控制在"快动的代价"和"早拿奖励的收益"之间权衡；长期平均奖励率作为机会成本，介导动机对反应速率和活力的影响；作者提出平均奖励率由**紧张性**多巴胺报告。此前的计算模型集中于相位性多巴胺和离散选择，无法解释活力。— [Niv, Daw, Joel & Dayan 2007, Psychopharmacology 191(3):507–520](https://doi.org/10.1007/s00213-006-0502-4)【已核】
- Shadmehr 等：效用是选项的主观"好"，通常从选择中估计；改变效用的变量也会改变人朝该选项运动的活力，所以活力可以作为主观效用的实时测量；活力定义为（反应时 + 运动时间）的倒数，并按距离归一化。— [Shadmehr, Reppert, Summerside, Yoon & Ahmed 2019, TINS 42(5):323–336](https://pmc.ncbi.nlm.nih.gov/articles/PMC6486867)【已核】
- 活力的个体差异：不能归结为愿意接受更多不准确，而可能反映愿意付出努力的程度（Reppert 等 2018）；眼跳活力跟随被试赋予刺激的主观价值（Reppert 等 2015）。— [PMC6139450](https://pmc.ncbi.nlm.nih.gov/articles/PMC6139450)；[PMC4649007](https://pmc.ncbi.nlm.nih.gov/articles/PMC4649007)（二手转述，书目未单独核）
- 帕金森病的"成本误估"解释：准确度保留，但病人需要更多尝试才能完成规定的快速动作，表现为"不愿快动"；作者认为运动迟缓是因为正常速度所需能量的成本/收益比改变，从而隐含地决定不快动；对照组也有较弱但显著的类似关系；多巴胺被认为是隐含的"运动动机"信号。— [Mazzoni, Hristova & Krakauer 2007](https://pubmed.ncbi.nlm.nih.gov/17611263/)【已核】
- 机制层面：两条纹状体通路都能双向、持续地改变动作速度，且不影响动作选择或动机，依赖多巴胺。— [Yttri & Dudman 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4873380)【已核】
- GPi 失活造成单个动作变慢、落点不准，而序列结构保留，即"运动学参数"受影响。— [Desmurget & Turner 2010](https://pubmed.ncbi.nlm.nih.gov/20519543/)【已核】
- Jaskir & Frank：多巴胺升高时收益权重压过代价，降低时代价压过收益。— [Jaskir & Frank 2023](https://elifesciences.org/articles/85107)【已核】
- 机器人中的对应证据（四足，非人形）：用 PPO 训练机器人在运动时最小化机械能（奖励惩罚瞬时电机功率），平地上自然涌现出类似马、羊的结构化步态，崎岖地形上则出现非结构化的自适应运动，并在 Unitree A1 实机上验证。— [Fu, Kumar, Malik & Pathak 2021, CoRL (PMLR 164), arXiv:2111.01674](https://arxiv.org/abs/2111.01674)【已核】

### Inferences
- **"罚项 = 人为抬高动作成本"**。在 Mazzoni 的框架里，全程施加的二阶差分罚、静止罚、手臂姿态罚，相当于把机器人每一次动作的"能量成本"整体抬高。按活力理论，最优反应是**整体降低活力**：出发更晚、峰值速度更低。这与"机器人到击球时刻还在以 0.45 m/s 移动、没有站稳"可能有因果关系：不是它不会停，而是它出发晚或走得慢，按时到不了。这是一个可检验的假设：比较加罚项前后的"启动延迟"和"峰值速度"。【推测】
- **机会成本应当随状态变化**。在 Niv 的模型里，同一个动作在"有球可打"和"没球可打"时的机会成本不同，所以活力会自动随情境变化。PPO 的折扣回报里本来就有时间成本，但罚项的权重是常数，不随"此刻有多少可赢"变化。这就形成冲突：在等待时罚得不够、在追球时罚得太多。【推测】
- **"站稳"本身应该是有价值的结果**。活力理论里的最优运动是"在规定时间到达并停住"的权衡，"停住"是目标的一部分，而不是全程对运动的惩罚。在 RL 里，对应的做法是把"在击球时刻已到位且速度低"写进任务奖励（或作为成功奖励的乘子），而不是在每一步都惩罚运动。这和已经试过的"门控静止罚"的区别在于：前者让"停稳"带来收益，后者让"动"产生损失。两者在数学上未必等价，因为前者只在关键时刻起作用，不改变途中的活力。【推测】
- Fu 2021 说明"让能耗成为成本"可以在不手写步态的情况下自然得到经济的动作；但它是四足、速度跟踪任务，没有报告"等待时静止"或"抖动"指标，不能直接推到人形羽毛球上。【推测】

### Gaps
- 没有找到"活力/机会成本框架"用于人形机器人 RL 的发表工作。
- Fu 2021 是否报告了零速度指令下的静止行为或抖动指标，本次没有核实。
- Shadmehr & Ahmed 的专著《Vigor: Neuroeconomics of Movement Control》（MIT Press, 2020）和 Shadmehr, Huang & Ahmed 2016（Curr Biol, "A representation of effort in decision-making and motor control"）本次没有核实书目，只凭记忆。

---

## 5. 从机制到 RL：每条机制的计算原理、可借用的 RL 做法、证据等级，以及与"提交模型必须端到端、无手写决策、逐步无状态"约束的关系

### Takeaway
最值得尝试的一条是：**把"不动"做成网络结构的零点，而不是靠罚项学出来**。具体做法是让策略输出以"保持上一步目标"为基准的残差，并加一组按肢体分组的学习门；门默认关闭，训练时对"开门"收一个小代价。这直接对应"GPi/SNr 紧张性抑制 + 选择性去抑制"，在 obs 已含上一步动作的前提下完全可以写进网络 forward，不违反提交约束。其余几条是配套的训练期做法：①全局门，对应超直接通路的"全局停"；②把任务奖励和平滑/静止代价分成两个 critic，对应 Go/NoGo 分通道，已有腿足机器人的发表证据（N-P3O）；③代价权重随"此刻有多少可赢"变化，并把"到位且站稳"写成收益，对应活力/机会成本；④只惩罚"病理性"的高频方向翻转，对应 aDBS 的"按需刹车"。另外有几个诊断实验，可以先判断机器人的三种症状分别属于哪种"病"。**除 Lazy-MDP（离散 Atari）、残差 RL、N-P3O、能量最小化步态这几项外，所有对应都是推测**，没有人形机器人上的直接证据。

### Cited Findings

**已有发表的 RL/机器人做法（可作为对应物的出处）**
- Lazy-MDP：在标准 MDP 上加一个"懒惰"动作，选它就把控制权交给一个给定的**默认策略**；非懒惰动作要付代价，迫使 agent 只在关键状态接管。在 Atari 上，以均匀随机策略为默认时，agent 只在少数状态接管，性能就能接近、有时超过 DQN；接管发生的状态可以用来解释策略。— [Jacq, Ferret, Pietquin & Geist 2022, AAMAS, arXiv:2203.08542](https://arxiv.org/abs/2203.08542)【已核】
- TempoRL：agent 在一个状态下既选动作，也决定把它重复多久；在多种环境中，学习速度最多比普通 Q-learning 快一个数量级。FiGAR 学习一个与动作无关的重复长度。— [Biedenkapp, Rajan, Hutter & Lindauer 2021, ICML (PMLR 139:914–924), arXiv:2106.05262](https://arxiv.org/abs/2106.05262)【已核】；[Sharma, Lakshminarayanan & Ravindran 2017, FiGAR, ICLR, arXiv:1702.06054](https://arxiv.org/abs/1702.06054)【记】
- KL 正则化 RL 中的"默认策略"：默认策略从数据中学习，但限制它能看到的信息（信息不对称），以免它塌缩成 agent 自己的策略；目的是让默认策略学到在许多状态下都适用的行为；在部分任务上加速并改善学习。— [Galashov et al. 2019, ICLR, arXiv:1905.01240](https://arxiv.org/abs/1905.01240)【已核】
- 残差 RL：把常规反馈控制器的输出和 RL 策略的输出叠加作为最终指令，RL 只学残差（接触密集的部分）；在真实积木装配任务上验证。— [Johannink et al. 2019, ICRA, pp. 6023–6029, doi:10.1109/ICRA.2019.8794127](https://arxiv.org/abs/1812.03201)【已核】
- 多原语乘法组合（MCP）：策略输出一组门控权重，乘法组合多个预训练原语。— [Peng et al. 2019, NeurIPS, arXiv:1905.09808](https://arxiv.org/abs/1905.09808)【记】
- 哺乳动物和机器的分层运动控制综述：把 AI 中的分层设计原则与脊椎动物神经系统的层级联系起来。— [Merel, Botvinick & Wayne 2019, Nat Commun 10:5489](https://pmc.ncbi.nlm.nih.gov/articles/PMC6889345)【已核】
- 独立的代价通道：N-P3O 在 P3O 基础上把 reward advantage 和 cost advantage 分别标准化，防止违反很少时 cost advantage 消失；约束中直接包含命令平滑（关节命令一阶、二阶导数上限）；作者称独立的 cost critic 免去了调奖励系数的反复试错。— [Lee et al. 2023, arXiv:2309.15430](https://arxiv.org/abs/2309.15430)（本次未直接检索，引自同项目 `research_notes/机器人动作抖动的成因与抑制/reward_regularization.md` 的核对结果）
- 能量最小化让步态自然涌现（四足）。— [Fu et al. 2021](https://arxiv.org/abs/2111.01674)【已核】
- 同项目已有的相关结论，避免重复：Isaac Lab 默认 `JointPositionActionCfg(use_default_offset=True)` 的零点是"默认站姿"；在无状态导出下，EMA 滤波必须写进 forward，并且只能用 obs 里那个"实际下发的上一步动作"；滤波必须在训练时就存在；有人批评低通滤波会让策略学会"过度驱动"滤波器。— 见 `research_notes/机器人动作抖动的成因与抑制/policy_architecture.md` 第 3 节

**机制 → 原理 → RL 对应 总表**【整张表的"RL 对应"一列都是推测，除非"证据"列另有说明】

| # | 神经机制 | 计算原理 | RL 对应（具体做法） | 证据等级 | 与提交约束 |
|---|---|---|---|---|---|
| A | GPi/SNr 紧张性抑制 + 选择性去抑制 | 默认"不动"，动作需主动开门 | 以"保持上一步目标"为零点的残差动作 + 默认关闭的学习门 + 开门代价 | Lazy-MDP（离散、Atari）有"默认策略 + 接管代价"的证据；残差 RL 有"基准 + 残差"的证据；人形/连续门控无 | 兼容：写在 forward 里，只用 obs 中的上一步动作 |
| B | 聚焦选择 + 周边抑制；肌张力障碍的溢出 | 选中一个效应器时压住其他的 | 按肢体分组的门/输出头；非持拍手的头只看本体感觉和相位特征（信息不对称） | Galashov（信息不对称用于默认策略）、MCP（门控组合）有发表，但不是为了抑制抖动 | 兼容（仍是一个网络） |
| C | 超直接通路的全局停；冲突时提高阈值；意外事件的全局抑制 | 快速、全局、非选择性的"先停一下" | 一个标量全局门乘到所有肢体门上，由网络从观测（含手写的"距击球时间"等特征）算出 | 无 | 兼容；门必须由网络计算，不能写成 if |
| D | D1 Go / D2 NoGo 分开学；多巴胺在选择时调权重 | 收益和代价分通道学习，权重随情境变化 | 任务 critic 和代价 critic 分开、各自标准化（N-P3O/CMDP）；代价权重可随阶段调 | N-P3O 在腿足上有发表；OpAL* 在模拟任务上有发表 | 仅训练期，兼容 |
| E | 紧张性多巴胺 = 平均奖励率 = 时间的机会成本；活力 | 有东西可赢时值得用力，没有时不值得 | 代价权重由"此刻有多少可赢"调制；把"到位且站稳"写成收益；能量代价替代杂项罚 | Fu 2021（四足能量最小化）；其余无 | 仅训练期，兼容 |
| F | β = "维持现状"；aDBS 按需刹车 | 只在病理信号出现时施加抑制 | 只惩罚大幅度的方向翻转/高频能量，而不是全部加速度 | 无（aDBS 在临床上有证据） | 仅训练期，兼容 |
| G | 回路振荡（震颤、β 同步） | 闭环 + 增益 + 延迟 → 振荡 | 诊断 ∂a_t/∂a_{t−1}；用 A 的结构把它偏向 +1（保持） | 无 | 诊断和结构，兼容 |
| H | 共激活、亚秒级"音节"选择；MLR 整体开关步行 | 以整个程序为单位选择，并有惯性 | 显式的"就绪站姿"模式/原语 + 切换代价；"该不该走"的观测特征 | MCP/分层有发表；"站立模式"用于抑制踏步无 | 端到端训练、整体导出则兼容；用手写规则切换模式则**冲突** |
| I | 抽动：局部去抑制放出整段程序 | 选择层的局部热点 | 事件触发平均找触发特征；观测噪声/域随机化 | 无 | 诊断和训练期，兼容 |

### Inferences

**A. "保持现状"零点 + 学习门（最核心的建议）**【推测】
- 结构（两种写法，都只用 obs 里的上一步动作 a_{t−1}）：
  1. 增量式：a_t = clip(a_{t−1} + s · g(o_t) ⊙ Δ(o_t))。网络输出为 0 时 = 保持上一步目标。
  2. 插值式（像 GRU 的更新门）：a_t = a_{t−1} + g(o_t) ⊙ (μ(o_t) − a_{t−1})，g ∈ (0,1)^K，K 是肢体分组数（如左腿、右腿、躯干、持拍臂、非持拍臂），也可以每关节一个。g 相当于同项目已讨论过的固定 α EMA 的**状态依赖**版本：等待时 g→0，相当于时间常数很长，保持不动；追球、挥拍时 g→1，没有滞后。
- 训练：门的偏置初始化为"关"（如 sigmoid 偏置 −2，g≈0.12）；奖励里加一个小的开门代价 −λ·Σg，相当于 Lazy-MDP 的接管代价，也相当于"去抑制要付钱"。λ 可以随阶段调（见 E）。
- 为什么可能比罚项好：罚项要求网络**学会**在每个状态精确输出"不动"；而在这个结构里，"不动"是网络输出的一个大吸引域（g≈0 时 μ 的任何小误差都被乘掉）。非持拍手 2–7 rad/s 的乱挥，在 g_左臂≈0 时会被直接压掉，而不需要网络学会精确输出某个姿态。
- 风险：①门可能学成常开（λ 太小），或在需要时打不开（λ 太大，即"帕金森化"），需要扫 λ；②增量式会累积误差，必须裁剪，且 obs 中的上一步动作必须是**实际下发的、裁剪后的**目标，训练环境和 `player_cfg.py` 要同步（AGENTS.md 和 doc/09 的要求）；③PPO 的高斯探索噪声加在哪里很关键：加在最终 a_t 上，会破坏"g≈0 即不动"的结构；加在 μ 或 Δ 上，关门的肢体就几乎不探索，这可能是好事（像基底节只给选中的程序放行），也可能让需要学习的肢体学得慢；④Christmann 对低通滤波的批评（策略学会"过度驱动"滤波器）对门控同样可能成立。

**B. 按肢体分组与周边抑制**【推测】
- 先诊断左臂乱挥属于哪一型：计算左臂角速度与右臂、躯干动作的相关性，以及它在"什么都不动"时段的大小。①如果主要在右臂挥拍或步法时出现，更像肌张力障碍式的"溢出"，说明共享特征把别处的指令漏到了左臂；修法是让左臂的头只看本体感觉和相位特征，或者加 B 型门。②如果在静止等待时也大幅乱动，更像偏身投掷式的"无刹车"，说明左臂没有任何约束，A 型门直接针对这个问题。
- 注意：在真实羽毛球中，非持拍手常用于平衡和反向旋转，完全冻结它（例如从动作空间中移除）可能有代价。从动作空间移除属于动作空间设计，不是决策逻辑，但需要和评测接口确认是否允许，见下文冲突清单。

**C. 全局门 = 超直接通路**【推测】
- 在 A 的基础上，再乘一个标量 g₀(o_t)：a_t = a_{t−1} + g₀ · g ⊙ (μ − a_{t−1})。g₀ 由网络从观测算出。观测里可以放手写特征（如"预计还有多少秒球到击球区"、"到目标点的距离"），这是允许的。
- 训练信号来自 E 的机会成本：没东西可赢时，开门代价占主导，网络会自己把 g₀ 压低。
- Schmidt 2013 的"不可撤回点"提醒：挥拍一旦发动，不要在奖励里让"停"和"挥"互相打架。可以只在挥拍之外的阶段施加静止相关的代价。

**D. Go/NoGo 分通道 = 多 critic**【推测，N-P3O 部分有发表证据】
- 现在的做法相当于只有一条通路：任务奖励和各种罚项加成一个标量，共用一个 critic。各项罚的尺度不同，可能出现某些项的 advantage 被淹没，或者压倒任务项。分开 critic、分别标准化（N-P3O），在形式上对应"Go 和 NoGo 分别学，选择时再合成"。
- 亨廷顿病的教训：失去 NoGo 通路，就会漏出不规则的动作片段。如果代价信号被任务奖励淹没（例如任务 advantage 方差远大于平滑罚的 advantage），策略在等待时实际上"没有 NoGo 学习"。可以检查训练日志里各奖励项对 advantage 方差的贡献。

**E. 活力与机会成本**【推测】
- 诊断（检验"罚项 = 帕金森化"的假设）：在加罚项前后的检查点上，对比①收到球路信息后的启动延迟，②移动的峰值速度，③到达目标的时刻与击球时刻之差。如果①变长、②变小，那么"击球时仍 0.45 m/s"主要是活力被压低（出发晚、走得慢），而不是"不会停"。
- 修法方向：①所有"动作成本"类项（能量、动作率、静止）的权重乘以一个随"距击球时间"变化的系数：等待早期大，追球和挥拍阶段小。这是训练期的手写规则，允许。②把"击球时刻已到位且速度低于阈值"作为击球成功奖励的乘子，让"站稳"成为收益。③考虑用单一的机械功率代价（Fu 2021）替换多个零散的平滑罚，减少互相冲突的项。

**F. 按需刹车（aDBS 类比）**【推测】
- 二阶差分罚惩罚所有加速度，包括追球需要的合理加速度。更接近"病理信号"的量是**方向翻转**：sign(Δa_t) ≠ sign(Δa_{t−1}) 且 |Δa| 超过阈值。只罚这一项，对应"只在 β 爆发时刺激"。同项目笔记里的 CAPS 频谱平滑度指标（FFT 加权平均频率）可以作为评估量。

**G. 闭环振荡诊断**【推测】
- 在评测时对策略做雅可比 ∂a_t/∂a_{t−1}（对 obs 中"上一步动作"那几维求导）。如果对角元素接近或小于 −1，那么二步周期翻转是一个经由"上一步动作"输入的闭环振荡，类似回路振荡。修法是 A 结构：它把这个导数的基线放在 +1（保持），而不是让 MLP 自由决定。也可以在训练中对这部分雅可比加约束。这比对整个观测做 Lipschitz 约束（LCP，已试过，代价是任务失败）更有针对性。

**H. 程序级选择与原地踏步**【推测】
- Roseberry 2016 说明，步行在脑干层面是**作为一个整体**被开关的。原地踏步可能说明策略里没有"步行整体关断"的模式，或者在"走/站"边界附近来回切换（Prescott 2006 的"行为瓦解"）。对应做法：①加一个观测特征"到目标的距离/是否在击球就绪区"，让网络能清楚区分两种情境（手写特征，允许）；②在 A/C 结构中，把腿的门 g_腿 单独作为一个通道，让"站住"有一个明确的吸引域；③在奖励里给"步行模式切换"加一个小代价（类似滞回），抑制来回切换。

**I. 抽动式的局部触发**【推测】
- 用"事件触发平均"（神经科学研究抽动的方法）：把每次多余踏步或左臂突发动作的起点对齐，平均前 0.5 秒的观测，看是否有固定的触发特征（例如球的某个状态特征越过某值、对手动作特征突变）。如果有，就针对这些特征做观测噪声、域随机化或特征重设计。

**与提交约束的关系（冲突清单）**
- **兼容**：A、B、C 的门控和残差结构（只要写在网络 forward 内，并且只用当前观测，包括观测里的上一步动作）；D、E、F 的多 critic、代价调制、终点奖励、翻转罚（都只在训练期）；G、I 的诊断；在观测中加入手写特征。
- **需注意**：①改动作参数化或"上一步动作"的语义时，训练环境和 `player_cfg.py` 必须同步（doc/09）；②增量式参数化要求 obs 中的上一步动作是"实际下发的、裁剪后的"值。
- **冲突**：①TempoRL/FiGAR 原样使用时，需要"再重复 k 步"的计数器状态，违反"逐步无状态"；改写成"每步由门决定是否保持"（A2）才兼容。②部署时在网络外挂低通滤波器或状态机，违反"端到端"。③任何手写的"到点就冻结"、"球远时锁住左臂"规则，都只能变成奖励或观测特征，不能写进提交模型。④把左臂关节固定为常数目标（从动作空间移除）不算决策逻辑，但要先确认评测接口允许，并且两边同步。

### Gaps
- 没有找到任何把"基底节式默认抑制/学习门"用于连续控制、腿足或人形机器人抑制抖动的发表工作；Lazy-MDP 只在离散 Atari 上验证过。
- 没有找到"增量（delta）动作参数化 vs. 默认姿态残差参数化"在人形机器人上对抖动影响的对比实验（同项目 policy_architecture.md 也记为空白）。
- 正负 advantage 不对称处理（模仿 D1/D2 不同学习率）在 PPO 或机器人上是否有发表证据，本次没有找到；只有 Dabney 2020（神经数据）和 OpAL*（模拟任务）。
- Prescott 2006 之后，用基底节选择模型控制真实机器人的工作（如 Girard 等 2008 年的收缩性基底节模型）本次没有核实。

### 文献书目（供 BibTeX；按出现顺序；【已核】/【记】含义见文首）

| 键 | 作者 | 年 | 标题 | 刊物/会议，卷(期):页 | DOI / URL | 状态 |
|---|---|---|---|---|---|---|
| albin1989 | Albin RL, Young AB, Penney JB | 1989 | The functional anatomy of basal ganglia disorders | Trends Neurosci 12(10):366–375 | 10.1016/0166-2236(89)90074-X | 【记】 |
| delong1990 | DeLong MR | 1990 | Primate models of movement disorders of basal ganglia origin | Trends Neurosci 13(7):281–285 | 10.1016/0166-2236(90)90110-V | 【记】 |
| chevalier1990 | Chevalier G, Deniau JM | 1990 | Disinhibition as a basic process in the expression of striatal functions | Trends Neurosci 13(7):277–280 | DOI 未知 | 【记】 |
| hikosaka2000 | Hikosaka O, Takikawa Y, Kawagoe R | 2000 | Role of the basal ganglia in the control of purposive saccadic eye movements | Physiol Rev 80(3):953–978 | 10.1152/physrev.2000.80.3.953 | 【记】 |
| mink1996 | Mink JW | 1996 | The basal ganglia: focused selection and inhibition of competing motor programs | Prog Neurobiol 50(4):381–425 | 10.1016/S0301-0082(96)00042-1 | 【已核】 |
| mink2018 | Mink JW | 2018 | Basal ganglia mechanisms in action selection, plasticity, and dystonia | Eur J Paediatr Neurol 22(2):225–229 | 10.1016/j.ejpn.2018.01.005 | 【已核】 |
| mink2001 | Mink JW | 2001 | Basal ganglia dysfunction in Tourette's syndrome: a new hypothesis | Pediatr Neurol 25(3):190–198 | PMID 11587872；DOI 未核 | 【已核书目】 |
| minkthach1991 | Mink JW, Thach WT | 1991 | Basal ganglia motor control. III. Pallidal ablation: normal reaction time, muscle cocontraction, and slow movement | J Neurophysiol 65(2):330–351 | 10.1152/jn.1991.65.2.330（按格式推断） | 【已核标题/卷/起始页；末页和 DOI 未核】 |
| hamada1992a | Hamada I, DeLong MR | 1992 | Excitotoxic acid lesions of the primate subthalamic nucleus result in transient dyskinesias of the contralateral limbs | J Neurophysiol 68(5):1850–1858 | 10.1152/jn.1992.68.5.1850（按格式推断） | 【已核书目；DOI 推断】 |
| hamada1992b | Hamada I, DeLong MR | 1992 | Excitotoxic acid lesions of the primate subthalamic nucleus result in reduced pallidal neuronal activity during active holding | J Neurophysiol 68(5):1859–1866 | 10.1152/jn.1992.68.5.1859（按格式推断） | 【已核书目；DOI 推断】 |
| nambu2002 | Nambu A, Tokuno H, Takada M | 2002 | Functional significance of the cortico–subthalamo–pallidal 'hyperdirect' pathway | Neurosci Res 43(2):111–117 | 10.1016/S0168-0102(02)00027-5 | 【已核卷页；DOI 记】 |
| desmurget2010 | Desmurget M, Turner RS | 2010 | Motor sequences and the basal ganglia: kinematics, not habits | J Neurosci 30(22):7685–7690 | 10.1523/JNEUROSCI.0163-10.2010；PMID 20519543 | 【已核标题/PMID；DOI 记】 |
| turner2010 | Turner RS, Desmurget M | 2010 | Basal ganglia contributions to motor control: a vigorous tutor | Curr Opin Neurobiol 20(6):704–716 | 10.1016/j.conb.2010.08.022；PMC3025075 | 【已核标题；卷页 DOI 记】 |
| marsden1994 | Marsden CD, Obeso JA | 1994 | The functions of the basal ganglia and the paradox of stereotaxic surgery in Parkinson's disease | Brain 117(4):877–897 | 10.1093/brain/117.4.877 | 【已核卷页；DOI 记】 |
| obeso2011 | Obeso JA, Lanciego JL | 2011 | Past, present, and future of the pathophysiological model of the basal ganglia | Front Neuroanat 5:39 | 10.3389/fnana.2011.00039 | 【已核 DOI；标题凭记忆】 |
| reiner1988 | Reiner A, Albin RL, Anderson KD, D'Amato CJ, Penney JB, Young AB | 1988 | Differential loss of striatal projection neurons in Huntington disease | PNAS 85(15):5733–5737 | 10.1073/pnas.85.15.5733；PMC281835 | 【已核；第三作者起凭记忆】 |
| albin1992 | Albin RL, Reiner A, Anderson KD, et al. | 1992 | Preferential loss of striato-external pallidal projection neurons in presymptomatic Huntington's disease | Ann Neurol 31(4):425–430 | 10.1002/ana.410310412 | 【已核 DOI/标题；作者卷页记】 |
| postuma2003 | Postuma RB, Lang AE | 2003 | Hemiballism: revisiting a classic disorder | Lancet Neurol 2(11):661–668 | 10.1016/S1474-4422(03)00554-4 | 【已核卷页；DOI 记】 |
| kravitz2010 | Kravitz AV, Freeze BS, Parker PRL, Kay K, Thwin MT, Deisseroth K, Kreitzer AC | 2010 | Regulation of parkinsonian motor behaviours by optogenetic control of basal ganglia circuitry | Nature 466(7306):622–626 | 10.1038/nature09159 | 【已核；作者全名单凭记忆】 |
| kuhn2006 | Kühn AA, Kupsch A, Schneider GH, Brown P | 2006 | Reduction in subthalamic 8–35 Hz oscillatory activity correlates with clinical improvement in Parkinson's disease | Eur J Neurosci 23(7):1956–1960 | 10.1111/j.1460-9568.2006.04717.x | 【已核书目；DOI 记】 |
| engel2010 | Engel AK, Fries P | 2010 | Beta-band oscillations—signalling the status quo? | Curr Opin Neurobiol 20(2):156–165 | 10.1016/j.conb.2010.02.015 | 【已核】 |
| jenkinson2011 | Jenkinson N, Brown P | 2011 | New insights into the relationship between dopamine, beta oscillations and motor function | Trends Neurosci 34(12):611–618 | 10.1016/j.tins.2011.09.003 | 【已核】 |
| pogosyan2009 | Pogosyan A, Gaynor LD, Eusebio A, Brown P | 2009 | Boosting cortical activity at beta-band frequencies slows movement in humans | Curr Biol 19(19):1637–1641 | 10.1016/j.cub.2009.07.074 | 【记】 |
| little2013 | Little S, Pogosyan A, Neal S, et al. | 2013 | Adaptive deep brain stimulation in advanced Parkinson disease | Ann Neurol 74(3):449–457 | 10.1002/ana.23951；PMID 23852650 | 【已核书目/PMID；DOI 记】 |
| bhatia2018 | Bhatia KP, Bain P, Bajaj N, et al. | 2018 | Consensus statement on the classification of tremors, from the task force on tremor of the International Parkinson and Movement Disorder Society | Mov Disord 33(1):75–87 | 10.1002/mds.27121 | 【已核 DOI；卷页记】 |
| helmich2012 | Helmich RC, Hallett M, Deuschl G, Toni I, Bloem BR | 2012 | Cerebral causes and consequences of parkinsonian resting tremor: a tale of two circuits? | Brain 135(11):3206–3226 | 10.1093/brain/aws023 | 【已核】 |
| mazzoni2007 | Mazzoni P, Hristova A, Krakauer JW | 2007 | Why don't we move faster? Parkinson's disease, movement vigor, and implicit motivation | J Neurosci 27(27):7105–7116 | 10.1523/JNEUROSCI.0264-07.2007；PMID 17611263 | 【已核书目；DOI 记】 |
| berardelli1998 | Berardelli A, Rothwell JC, Hallett M, Thompson PD, Manfredi M, Marsden CD | 1998 | The pathophysiology of primary dystonia | Brain 121(7):1195–1212 | 10.1093/brain/121.7.1195 | 【已核】 |
| sohn2004 | Sohn YH, Hallett M | 2004 | Disturbed surround inhibition in focal hand dystonia | Ann Neurol 56(4):595–599 | 10.1002/ana.20270 | 【已核】 |
| mccairn2009 | McCairn KW, Bronfeld M, Belelovsky K, Bar-Gad I | 2009 | The neurophysiological correlates of motor tics following focal striatal disinhibition | Brain 132(8):2125–2138 | PMID 19506070；DOI 未核 | 【已核标题/PMID；作者、页码记】 |
| bronfeld2013 | Bronfeld M, Yael D, Belelovsky K, Bar-Gad I | 2013 | Motor tics evoked by striatal disinhibition in the rat | Front Syst Neurosci 7:50 | 10.3389/fnsys.2013.00050 | 【已核标题/DOI；作者记】 |
| albin2006 | Albin RL, Mink JW | 2006 | Recent advances in Tourette syndrome research | Trends Neurosci 29(3):175–182 | 10.1016/j.tins.2006.01.001 | 【已核】 |
| redgrave1999 | Redgrave P, Prescott TJ, Gurney K | 1999 | The basal ganglia: a vertebrate solution to the selection problem? | Neuroscience 89(4):1009–1023 | 10.1016/S0306-4522(98)00319-4 | 【记】 |
| gurney2001a | Gurney K, Prescott TJ, Redgrave P | 2001 | A computational model of action selection in the basal ganglia. I. A new functional anatomy | Biol Cybern 84(6):401–410 | 10.1007/PL00007984 | 【已核卷页；DOI 记】 |
| gurney2001b | Gurney K, Prescott TJ, Redgrave P | 2001 | A computational model of action selection in the basal ganglia. II. Analysis and simulation of behaviour | Biol Cybern 84(6):411–423 | 10.1007/PL00007985 | 【已核卷页；DOI 记】 |
| humphries2021 | Humphries MD, Gurney K | 2021 | Making decisions in the dark basement of the brain: a look back at the GPR model of action selection and the basal ganglia | Biol Cybern 115(4):323–329 | arXiv:2104.14364 | 【已核；副标题凭记忆】 |
| bogacz2007 | Bogacz R, Gurney K | 2007 | The basal ganglia and cortex implement optimal decision making between alternative actions | Neural Comput 19(2):442–477 | 10.1162/neco.2007.19.2.442；PMID 17206871 | 【已核书目；DOI 记】 |
| prescott2006 | Prescott TJ, Montes González FM, Gurney K, Humphries MD, Redgrave P | 2006 | A robot model of the basal ganglia: behavior and intrinsic processing | Neural Netw 19(1):31–61 | 10.1016/j.neunet.2005.06.049；预印本 eprints.whiterose.ac.uk/107037 | 【已核书目；DOI 记】 |
| frank2004 | Frank MJ, Seeberger LC, O'Reilly RC | 2004 | By carrot or by stick: cognitive reinforcement learning in parkinsonism | Science 306(5703):1940–1943 | 10.1126/science.1102941 | 【记】 |
| frank2005 | Frank MJ | 2005 | Dynamic dopamine modulation in the basal ganglia: a neurocomputational account of cognitive deficits in medicated and nonmedicated Parkinsonism | J Cogn Neurosci 17(1):51–72 | 10.1162/0898929052880093 | 【记】 |
| frank2006 | Frank MJ | 2006 | Hold your horses: a dynamic computational role for the subthalamic nucleus in decision making | Neural Netw 19(8):1120–1136 | 10.1016/j.neunet.2006.03.006 | 【已核】 |
| frank2007 | Frank MJ, Samanta J, Moustafa AA, Sherman SJ | 2007 | Hold your horses: impulsivity, deep brain stimulation, and medication in parkinsonism | Science 318(5854):1309–1312 | 10.1126/science.1146157 | 【已核标题；其余记】 |
| cavanagh2011 | Cavanagh JF, Wiecki TV, Cohen MX, Figueroa CM, Samanta J, Sherman SJ, Frank MJ | 2011 | Subthalamic nucleus stimulation reverses mediofrontal influence over decision threshold | Nat Neurosci 14(11):1462–1467 | 10.1038/nn.2925 | 【已核 DOI；其余记】 |
| collins2014 | Collins AGE, Frank MJ | 2014 | Opponent actor learning (OpAL): modeling interactive effects of striatal dopamine on reinforcement learning and choice incentive | Psychol Rev 121(3):337–366 | 10.1037/a0037015 | 【记】 |
| jaskir2023 | Jaskir A, Frank MJ | 2023 | On the normative advantages of dopamine and striatal opponency for learning and choice | eLife 12:e85107 | 10.7554/eLife.85107 | 【已核】 |
| dabney2020 | Dabney W, Kurth-Nelson Z, Uchida N, et al. | 2020 | A distributional code for value in dopamine-based reinforcement learning | Nature 577(7792):671–675 | 10.1038/s41586-019-1924-6 | 【记】 |
| aron2006 | Aron AR, Poldrack RA | 2006 | Cortical and subcortical contributions to stop signal response inhibition: role of the subthalamic nucleus | J Neurosci 26(9):2424–2433 | 10.1523/JNEUROSCI.4682-05.2006 | 【记】 |
| schmidt2013 | Schmidt R, Leventhal DK, Mallet N, Chen F, Berke JD | 2013 | Canceling actions involves a race between basal ganglia pathways | Nat Neurosci 16(8):1118–1124 | 10.1038/nn.3456；PMC3733500 | 【已核，读了部分正文】 |
| mallet2016 | Mallet N, Schmidt R, Leventhal D, Chen F, Amer N, Boraud T, Berke JD | 2016 | Arkypallidal cells send a stop signal to striatum | Neuron 89(2):308–316 | 10.1016/j.neuron.2015.12.017；PMC4871723 | 【已核书目；DOI 记】 |
| wessel2017 | Wessel JR, Aron AR | 2017 | On the globality of motor suppression: unexpected events and their influence on behavior and cognition | Neuron 93(2):259–280 | 10.1016/j.neuron.2016.12.013 | 【已核】 |
| cui2013 | Cui G, Jun SB, Jin X, Pham MD, Vogel SS, Lovinger DM, Costa RM | 2013 | Concurrent activation of striatal direct and indirect pathways during action initiation | Nature 494(7436):238–242 | 10.1038/nature11846 | 【已核卷页；作者全名单与 DOI 记】 |
| tecuapetla2016 | Tecuapetla F, Jin X, Lima SQ, Costa RM | 2016 | Complementary contributions of striatal projection pathways to action initiation and execution | Cell 166(3):703–715 | 10.1016/j.cell.2016.06.032；PMID 27453468 | 【已核书目；DOI 记】 |
| yttri2016 | Yttri EA, Dudman JT | 2016 | Opponent and bidirectional control of movement velocity in the basal ganglia | Nature 533(7603):402–406 | 10.1038/nature17639；PMC4873380 | 【已核书目；DOI 记】 |
| markowitz2018 | Markowitz JE, Gillis WF, Beron CC, et al. | 2018 | The striatum organizes 3D behavior via moment-to-moment action selection | Cell 174(1):44–58.e17 | 10.1016/j.cell.2018.04.019；PMID 29779950 | 【已核书目；DOI 与作者记】 |
| roseberry2016 | Roseberry TK, Lee AM, Lalive AL, Wilbrecht L, Bonci A, Kreitzer AC | 2016 | Cell-type-specific control of brainstem locomotor circuits by basal ganglia | Cell 164(3):526–537 | 10.1016/j.cell.2015.12.037 | 【已核】 |
| niv2007 | Niv Y, Daw ND, Joel D, Dayan P | 2007 | Tonic dopamine: opportunity costs and the control of response vigor | Psychopharmacology 191(3):507–520 | 10.1007/s00213-006-0502-4 | 【已核】 |
| shadmehr2019 | Shadmehr R, Reppert TR, Summerside EM, Yoon T, Ahmed AA | 2019 | Movement vigor as a reflection of subjective economic utility | Trends Neurosci 42(5):323–336 | 10.1016/j.tins.2019.02.003 | 【已核】 |
| jacq2022 | Jacq A, Ferret J, Pietquin O, Geist M | 2022 | Lazy-MDPs: towards interpretable reinforcement learning by learning when to act | AAMAS 2022 | arXiv:2203.08542 | 【已核】 |
| biedenkapp2021 | Biedenkapp A, Rajan R, Hutter F, Lindauer M | 2021 | TempoRL: learning when to act | ICML 2021, PMLR 139:914–924 | arXiv:2106.05262 | 【已核】 |
| sharma2017 | Sharma S, Lakshminarayanan AS, Ravindran B | 2017 | Learning to repeat: fine grained action repetition for deep reinforcement learning | ICLR 2017 | arXiv:1702.06054 | 【记】 |
| galashov2019 | Galashov A, Jayakumar SM, Hasenclever L, Tirumala D, Schwarz J, Desjardins G, Czarnecki WM, Teh YW, Pascanu R, Heess N | 2019 | Information asymmetry in KL-regularized RL | ICLR 2019 | arXiv:1905.01240 | 【已核】 |
| johannink2019 | Johannink T, Bahl S, Nair A, Luo J, Kumar A, Loskyll M, Ojea JA, Solowjow E, Levine S | 2019 | Residual reinforcement learning for robot control | ICRA 2019, pp. 6023–6029 | 10.1109/ICRA.2019.8794127；arXiv:1812.03201 | 【已核前三位作者、页码与 DOI；其余作者记】 |
| peng2019mcp | Peng XB, Chang M, Zhang G, Abbeel P, Levine S | 2019 | MCP: learning composable hierarchical control with multiplicative compositional policies | NeurIPS 2019 | arXiv:1905.09808 | 【记】 |
| merel2019 | Merel J, Botvinick M, Wayne G | 2019 | Hierarchical motor control in mammals and machines | Nat Commun 10:5489 | 10.1038/s41467-019-13239-6 | 【已核】 |
| fu2021 | Fu Z, Kumar A, Malik J, Pathak D | 2021 | Minimizing energy consumption leads to the emergence of gaits in legged robots | CoRL 2021, PMLR 164 | arXiv:2111.01674 | 【已核】 |
| lee2023np3o | Lee J, Schroth L, Klemm V, Bjelonic M, Reske A, Hutter M | 2023 | Evaluation of constrained reinforcement learning algorithms for legged locomotion | arXiv preprint | arXiv:2309.15430 | 【标题与作者凭记忆；arXiv 号引自同项目笔记】 |
