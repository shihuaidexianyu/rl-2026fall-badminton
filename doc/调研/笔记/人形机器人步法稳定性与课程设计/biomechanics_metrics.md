# Biomechanics of bipedal locomotion and badminton footwork → reward terms, constraints and evaluation metrics for a simulated Booster T1

> 整理说明（2026-11-12）：本文件是检索底稿，事实、摘要、记忆与推断沿用原标记。归纳及纠错见[统一结论](../../00-调研归纳与结论.md)与[主题报告](../../人形机器人步法稳定性与课程设计.md)。人体经验律和 LIP/刚腿模型只在各自假设下成立，不能作为 T1 的硬速度或稳定边界。

Legend (applies to every section): **[calc]** = my own calculation from the cited inputs (method stated); **[snippet]** = taken from a search-result summary, full text not read; **[unverified]** = could not confirm in a primary source. Times are given for adult human players unless stated. Compiled 2026-11-04.

## Q1. Walking (inverted pendulum) vs running (spring-mass), the Fr ≈ 0.5 walk–run transition, step length/cadence, double support, flight phase — and the speeds this implies for a 0.5–0.6 m leg

### Takeaway
Bipeds of very different leg lengths switch from walking to running at about the same Froude number Fr = v²/(gL) ≈ 0.5. For the T1 (hip-to-sole leg length ≈ 0.555–0.558 m from the official URDF) that is ≈ 1.64–1.66 m/s, and Fr = 1 (a limit within a rigid-leg circular-arc model, not a universal walking limit) is ≈ 2.3 m/s. The ±1 m/s command range in Booster's own training config is only Fr ≈ 0.18, i.e. slow walking. Whether a T1 task needs running or flight must be measured for its actual distance, deadline and dynamics; the Froude estimate alone does not establish this. Gait shaping that assumes walking (fixed swing period, fixed double-support fraction) should not be imposed at those speeds.

### Cited Findings
- **Froude number.** Fr = v²/(gL) is the ratio of centripetal to gravitational force, (m v²/L)/(m g) — [Wikipedia: Transition from walking to running](https://en.wikipedia.org/wiki/Transition_from_walking_to_running).
- **Walk–run transition at Fr ≈ 0.5.** Kram, Domingo & Ferris 1997 (J Exp Biol 200:821–826) report the following. In normal gravity, humans and other bipeds with different leg lengths switch from walking to running at different absolute speeds but at about the same Fr (≈ 0.5). In simulated reduced gravity the transition happened at lower absolute speeds but at roughly the same Fr. The authors read this as evidence that inverted-pendulum dynamics limit walking — [Kram et al. 1997](https://cob.silverchair.com/jeb/article/200/4/821/7425/Effect-of-reduced-gravity-on-the-preferred-walk) [snippet, abstract level]. The same source notes that "a simple mechanical model that predicts a transition at a Froude number of 0.5 remains elusive" [snippet].
- **Step length vs speed.** Kuo 2001 (J Biomech Eng 123(3):264–269) uses the empirical adult power law step length ∝ v^0.42, taken from earlier empirical work. A simple powered walking model reproduces the preferred speed–step-length relationship by minimising toe-off push-off work plus the cost of forcing the leg swing — [Kuo 2001 PDF](https://jychennk.github.io/papers/WalkModel/Kuo%20-%202001%20-%20A%20Simple%20Model%20of%20Bipedal%20Walking%20Predicts%20the%20Pre.pdf); [BibBase entry](https://bibbase.org/network/publication/kuo-asimplemodelofbipedalwalkingpredictsthepreferredspeedsteplengthrelationship-2001). The derivation of the 0.42 exponent was not read.
- **Double support (DS) vs speed.**
  - As walking speed decreases, DS gets longer, both in seconds and as a share of the gait cycle. Humans have more control over CoM motion during DS, so longer DS may change stability — [J Biomech 2019 (NSF PAR copy)](https://par.nsf.gov/servlets/purl/10101238) [snippet].
  - Sixteen young adults asked to cut DS% at a fixed treadmill speed did it mainly by lengthening single support/swing. Some also changed cadence — [Williams & Martin, ASB 2018](https://sites.psu.edu/golab/files/2019/05/WilliamsMartin_ASB2018.pdf) [snippet].
  - One tabulated dataset gives DS ≈ 10–12 % of the gait cycle at ≈ 1.1–1.24 m/s, and another population shows ≈ 21–23 %. Whether these are per-period or total values, and which paper they come from, was not verified [snippet; unverified].
- **Running as a spring-mass system.** Blickhan (1989) and McMahon & Cheng (1990) modelled running as a point mass on a linear leg spring, reproducing the roughly sinusoidal vertical GRF. Several studies find leg stiffness roughly constant across running speed, but the result depends on the estimation method — [Frontiers in Physiology 2023](https://www.frontiersin.org/articles/10.3389/fphys.2023.1224459) [snippet].
- **Crouched running.** Running with more joint flexion ("Groucho running", McMahon et al. 1987) increased ground contact time and lowered leg stiffness. This came from a search summary and was not mapped to a specific source — candidates are [Silder et al. 2015](https://swap.stanford.edu/was/20151211033644mp_/http://nmbl.stanford.edu/publications/pdf/Silder2015.pdf) or the Frontiers 2023 paper above [snippet; unverified].
- **T1 commanded speeds.** Booster's official training config (booster_gym) samples `lin_vel_x` and `lin_vel_y` in [−1.0, 1.0] m/s, yaw rate in [−1, 1] rad/s, and `gait_frequency` in [1.0, 2.0] Hz — [booster_gym envs/T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml) (read at commit da396a0, 2025-12-23).

### Inferences
- **T1 leg length [calc].** From the booster_gym URDF: hip-pitch axis → knee 0.236 m, knee → ankle 0.28 m, ankle → sole 0.042 m. Hip-pitch axis to sole is 0.558 m with straight legs and 0.555 m in the default crouch (hip −0.2, knee 0.4, ankle −0.25 rad).
- **Speeds implied by Fr = v²/(gL), g = 9.81 m/s² [calc]:**

  | L (m) | Fr = 0.25 | Fr = 0.5 (walk→run) | Fr = 1 (walking limit) |
  |---|---|---|---|
  | 0.50 | 1.11 m/s | 1.57 m/s | 2.21 m/s |
  | 0.55 (T1) | 1.16 m/s | 1.64 m/s | 2.32 m/s |
  | 0.56 | 1.17 m/s | 1.66 m/s | 2.34 m/s |
  | 0.60 | 1.21 m/s | 1.72 m/s | 2.43 m/s |

  Fr ≤ 1 as the walking limit follows from the inverted-pendulum argument: the centripetal acceleration v²/L over the stance leg cannot exceed g without the foot unloading. This is a standard derivation, not separately sourced.
- **Fr of published T1 speeds (L = 0.555 m) [calc]:** 0.8 m/s → Fr 0.12; 1.0 m/s → 0.18; 1.2 m/s → 0.26. All are walking.
- **Dynamic similarity (equal Fr) [calc].** Speeds scale with √L and durations with √L. For a human (L ≈ 0.9 m; Hof's example subject has L = 0.89 m) vs the T1 (0.555 m), speed scales ×0.78 and time ×1.28. Human elite lunge approach speeds of 3.4–3.9 m/s (Q3) are Fr ≈ 1.3–1.7 for humans, i.e. a bounding/running regime. The T1-equivalent is ≈ 2.7–3.0 m/s. The court does not shrink, so for a given distance a dynamically similar T1 needs ≈ 1.28× the human time, and it must cover ≈ 1.6× more leg lengths.
- **Gait shaping.**
  - With the 0.42 exponent, cadence ∝ v^0.58: doubling speed raises step length ×1.34 and cadence ×1.49. Footwork rewards should not fix a swing period (booster_gym uses `swing_period` 0.2 and a 1–2 Hz gait clock) when speeds above ~1.6 m/s are needed.
  - DS fraction falls with speed and becomes a flight phase in running. A reward or clock that forces DS or forbids flight will cap the reachable speed near Fr ≈ 0.5.

### Gaps
- Primary full texts of Kram 1997 and Kuo 2001 were not read; Fr ≈ 0.5 and the 0.42 exponent are from abstracts and summaries.
- I found no sourced human duty-factor or contact-time values vs running speed, and no sourced DS-vs-speed curve with exact values.
- No published walk–run transition or maximum-speed data for the T1 or similar 1.2 m humanoids were found.

## Q2. Stability measures (capture point, XCoM and margin of stability, support polygon, ZMP/CMP, trunk orientation, arm swing and whole-body angular momentum) and how to compute them from simulator state

### Takeaway
The extrapolated centre of mass (XCoM) ξ = x + ẋ/ω0, with ω0 = √(g/l), is mathematically the same as the instantaneous capture point of the linear inverted pendulum. Its signed distance to the support-polygon edge (the margin of stability b) is the most useful single stability quantity. It converts directly into the push needed to topple the robot (Δv = ω0·b) and into the foot placement needed to stop.

For the T1 (CoM ≈ 0.59 m, ω0 ≈ 4.1 s⁻¹), ξ leads the CoM by 0.245 m per 1 m/s, which is more than a whole foot length (0.223 m). "Arriving and stopping" therefore means the last step must land about v × 0.245 m beyond the CoM.

Humans walk with a lateral b of only about 2–3 cm. They keep whole-body angular momentum near zero through 70–95 % segment-to-segment cancellation. Free arm swing cuts vertical ground moments (63 % higher with arms bound) and saves 7–12 % metabolic cost.

### Cited Findings
- **XCoM and margin of stability.** Hof, Gazendam & Sinke 2005, *The condition for dynamic stability* (J Biomech 38:1–8, DOI 10.1016/j.jbiomech.2004.03.025) — [PDF](https://braceworks.ca/wp-content/uploads/2016/05/hof-condition-for-dynamic-stability.pdf). From the full text:
  - Static rule: the CoM projection must lie inside the base of support (BoS). Dynamic extension: "the position of (the vertical projection of) the CoM plus its velocity times a factor √(l/g) should be within the BoS", where l is leg length. The authors name r + v/ω0 the extrapolated centre of mass (XcoM), with ω0 = √(g/l).
  - Margin of stability: b = |u_max − (x + v/ω0)|, the minimum distance from XcoM to the BoS boundary, in m or cm. A temporal margin is the time to reach the BoS boundary without intervention, τ ≈ (u_max − (x + v/ω0))/v = b/v.
  - Impulse interpretation: adding Δv = ω0·b moves XcoM onto the BoS edge, so an impulse m·ω0·b toward the nearest edge unbalances the body. "The margin of stability is proportional to the impulse needed to unbalance a subject."
  - Three cases:
    - CoM < XcoM < CoP < BoSmax: no action needed.
    - CoM < CoP < XcoM < BoSmax: the CoP must move in front of the XcoM within a limited time.
    - XcoM > BoSmax: no CoP movement can prevent a fall. The options are a step, or trunk/arm movement, which the inverted-pendulum model does not describe.
  - Walking data: the stance-foot CoP is only ≈ 2.5 cm lateral to XcoM at foot contact, so lateral b is ≈ 2–3 cm. The CoM itself stays ≥ 5 cm from the CoP. The XcoM–CoM difference reaches 4 cm in walking, with ≈ 90° phase shift, which "suggests that balance in walking is more critical" than CoM–CoP distances imply.
  - Standing data: in quiet standing the XcoM amplitude is only ≈ 10 % larger than the CoM's and τ exceeds 10 s. Tiptoe standing gives a negative b on average, with large trunk and arm movements.
  - Limitation: a negative b can still be recovered by hip bending or arm motion.
- **Critiques of MoS.** Curtze et al. 2024 (J Biomech) argue that MoS is not a clean measure of instantaneous mechanical stability — [PubMed 38484652](https://www.pubmed.gov/38484652/); [preprint](https://cris.maastrichtuniversity.nl/files/177130543/Notes_on_the_margin_of_stability_2023_Curtze_Buurke_McCrum_Preprint_v2.pdf). Watson et al. 2021 (systematic review) find that MoS estimation and interpretation vary widely across studies — [UCL copy](https://discovery-pp.ucl.ac.uk/10130899/1/s12891-021-04466-4.pdf) [snippet].
- **Capture point.** Pratt et al. 2006, *Capture Point: A Step toward Humanoid Push Recovery* (IEEE Humanoids) — [record](https://typeset.io/papers/capture-point-a-step-toward-humanoid-push-recovery-12jssfk8t5) [snippet]:
  - A capture point is a ground point the robot can step to in order to come to a complete stop. The capture region is the set of all such points.
  - The model is the linear inverted pendulum plus a flywheel. Controlling centroidal angular momentum with that flywheel "significantly enlarg[es] the capture region".
  - If the CP lies inside the support polygon, the robot can recover without stepping. Failure occurs when the capture region lies outside the swing foot's reachable workspace — [arXiv 1710.10598](https://arxiv.org/pdf/1710.10598) [snippet].
- **N-step capturability.** A state is N-step capturable if at least one trajectory from it never reaches a failed state and uses at most N steps — [Posa et al. 2017](https://posa.seas.upenn.edu/assets/pdf/Posa2017.pdf) [snippet; the concept is credited to earlier capturability work, i.e. Koolen et al., not retrieved].
- **Whole-body angular momentum.** Herr & Popovic 2008, *Angular momentum in human walking* (J Exp Biol 211:467–481), 16-segment model, 10 participants — [MIT Media Lab abstract](https://www.media.mit.edu/publications/angular-momentum-in-human-walking/); [PDF](https://aspirin.media.mit.edu/biomechatronics/wp-content/uploads/sites/8/2013/07/Herr-2008_Angular-momentum-in-human-walking.pdf):
  - "Angular momentum is highly regulated throughout the walking cycle about all three spatial directions" (L ≈ 0).
  - Zero-moment model forces match measured GRFs (R² = 0.91 in x, 0.90 in y).
  - The centroidal moment pivot (CMP) "never leaves the ground support base".
  - Segmental angular momenta cancel by ≈ 95 % medio-lateral, ≈ 70 % anterior–posterior and ≈ 80 % vertical.
- **Follow-up on angular momentum.** Negishi & Ogihara 2023 (Sci Rep) find segment-to-segment cancellation is the main, but not the only, contributor to regulating whole-body angular momentum — [PMC10192365](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10192365/).
- **Arm swing.** Collins, Adamczyk & Kuo 2009, *Dynamic arm swinging in human walking* (Proc R Soc B 276:3679–3688), 1.25 m/s, n = 10 — [PMC2817299](https://pmc.ncbi.nlm.nih.gov/articles/PMC2817299):

  | Condition | Net metabolic rate | Peak vertical GRF moment | Peak vertical angular momentum |
  |---|---|---|---|
  | Normal | 3.09 W/kg | 3.0 N·m | 1.0 N·m·s |
  | Bound (arms strapped) | +7 % | 5.0 N·m (+63 %) | 1.7 N·m·s |
  | Held (arms held still) | +12 % | 4.8 N·m | 1.7 N·m·s (+77 %) |
  | Anti-normal | +26 % | 8.8 N·m | 2.8 N·m·s |

  - Arm swing is largely passive: peak shoulder torque is ≈ 2.5 N·m, under 25 % of the ≈ 11 N·m needed to hold the arm horizontal. Upper-limb positive work is < 0.013 W/kg, under 1 % of leg work.
  - Vertical CoM excursion did not change across conditions. The authors attribute the energy benefit to smaller vertical moments.
- **Trunk-orientation and stability reward examples.**
  - van Marum et al. 2024 (Digit): roll/pitch orientation exponential reward (weight 0.2), base height (0.05), base acceleration (0.1). They deliberately do not reward double-foot contact while standing, because that penalises recovery steps. They have no CoM or foot-slip term — [arXiv 2404.19173v2](https://arxiv.org/html/2404.19173v2).
  - Booster's T1 locomotion config uses `orientation` −5, `base_height` −20 (target 0.68 m), `ang_vel_xy` −0.2, `lin_vel_z` −2, `feet_slip` −0.1, `feet_roll` −0.1, `feet_distance` −1 (ref 0.2 m), `root_acc` −1e-4, `torques` −2e-4, `power` −2e-3 — [booster_gym envs/T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml).

### Inferences
- **Computing the measures from simulator state.** Per-body masses, CoM positions and velocities, orientations and angular velocities, and contact forces are all available in Isaac Lab-type simulators:
  - **CoM:** r_c = Σ m_i p_i / M and v_c = Σ m_i v_i / M.
  - **ω0:** √(g/z_c), using the live z_c or a constant z0 ≈ 0.59 m for the T1.
  - **XCoM / instantaneous capture point:** ξ = r_c,xy + v_c,xy / ω0. ξ and the instantaneous capture point are the same formula; that the literature calls them the same quantity is not verified here.
  - **Support polygon:** convex hull of the sole corners of feet in contact. For the T1 the corners are at x ∈ [−0.1015, +0.1215] m and y = ±0.05 m in the foot frame (booster_gym `feet_edge_pos`, z = −0.03 m). Contact can be detected with a force threshold; human stance studies use 15 N.
  - **MoS b:** signed distance from ξ to the polygon boundary (positive inside). Temporal margin τ = b/|v_c|.
  - **CoP/ZMP:** on flat ground, p = Σ f_z,k p_k / Σ f_z,k over contact points. With per-foot net forces only, using foot centres gives a coarse estimate. From the LIPM equation ẍ = ω0²(x − u), the CoP is u ≈ x − ẍ/ω0².
  - **CMP:** r_c,xy − (F_xy/F_z)·z_c. |CMP − ZMP| measures the moment about the CoM.
  - **Centroidal angular momentum:** L = Σ [m_i (p_i − r_c) × v_i + R_i I_i R_iᵀ ω_i]. Normalise, e.g. by M·√(g·l)·l, before using it in a reward.
- **T1 balance numbers [calc]**, from z_c = 0.588 m, M = 31.6 kg, ω0 = 4.08 s⁻¹, 1/ω0 = 0.245 s:
  - ξ leads the CoM by 0.12 / 0.245 / 0.37 / 0.49 m at 0.5 / 1.0 / 1.5 / 2.0 m/s.
  - b = 2 / 5 / 10 cm corresponds to Δv = 0.08 / 0.20 / 0.41 m/s, i.e. impulses of 2.6 / 6.5 / 12.9 N·s.
  - Velocity pushes of 0.32 / 0.5 / 1.0 m/s shift ξ by 0.08 / 0.12 / 0.245 m. A 1 m/s push moves ξ by more than one foot length.
- **Arrival rewards for footwork.** Score ξ rather than the CoM against the stand position:
  - "within 0.3 m" on the CoM does not mean the robot can stop. A CoM 0.3 m from target moving at 1.5 m/s has ξ ≈ 0.37 m further along and will overshoot or need extra steps.
  - Candidate terms: (a) ‖ξ − target‖ at the evaluation instant; (b) b ≥ 0, i.e. ξ inside the support polygon (capturable without a step) at and after arrival; (c) CoM speed at arrival.
  - These follow directly from the XCoM/CP definitions above.
- **Stance width [calc].** A wider stance increases the lateral BoS and so the lateral b.
  - The T1 foot is 0.10 m wide and the hip-pitch joints are 0.212 m apart. booster_gym's `feet_distance_ref` is 0.2 m.
  - The human elite split-step stance is ≈ 0.5 × body height (Q3), i.e. ≈ 0.59 m for a 1.18 m T1.
  - About 0.3 rad of hip roll per leg gives ≈ 0.212 + 2 × 0.555 × sin 0.3 ≈ 0.54 m between feet, inside the URDF hip-roll range. Real feasibility depends on torques and collision.
- **Angular momentum and arms.**
  - Humans keep whole-body angular momentum near zero. Restricting the arms raises vertical moments by 60–80 %, which matters for yaw slip of the stance foot under limited friction.
  - The T1's right arm carries the racket, so only the left arm is free as a counter-rotating mass.
  - A plausible shaping term is a penalty on the vertical (yaw) component of normalised centroidal angular momentum during movement phases, but not during the stroke. Whether this improves arrival or hitting success is untested.

### Gaps
- Normalised whole-body angular momentum magnitudes and CMP–ZMP separation values from Herr & Popovic were not obtained (the PDF fetch failed).
- No primary ZMP source (Vukobratović) and no Koolen et al. capturability paper were retrieved.
- That the literature treats CP and XCoM as the same quantity is inferred from the identical formula, not from a fetched source.
- No sourced data on trunk lean or trunk-orientation limits during badminton footwork.

## Q3. Badminton movement demands and footwork: court, shuttle flight times, distances, time budgets, ready stance, split step, chassé/crossover, lunges, GRFs, recovery, speeds and decelerations

### Takeaway
- **Court:** 13.40 × 5.18 m in singles; each half is 6.70 m deep.
- **Tempo:** in Olympic men's singles finals the shot frequency rose from ≈ 0.9 to ≈ 1.3 shots/s between 1992 and 2012. The average time from the opponent's hit to one's own hit is therefore ≈ 0.77–1.1 s [calc].
- **Per-stroke flight times [calc, drag model]:** smash ≈ 0.25–0.5 s; drive ≈ 0.6 s to descend to 1 m; drop and net shot ≈ 0.7–1.1 s; flat clear ≈ 1.0–1.2 s; high clear or lift ≈ 1.9–2.3 s. This matches the 0.5–2 s budget range targeted in the brief, with smashes below it.
- **Split step:** elite players hop when the opponent hits (14–37 ms after contact) and land 117–138 ms later. In world-championship play a foot leaves the ground ≈ 0.25 s after the opponent's hit, from a stance ≈ 50 % of body height wide. The paper calls this the "split-step reaction time"; reading it as the first movement step is my interpretation.
- **Front-court lunges:** male approach speeds are ≈ 3.4–4.4 m/s, with peak vertical GRF 2.0–2.95 BW, peak horizontal GRF 1.6–2.5 BW and ≈ 0.7 s of foot contact.

### Cited Findings
**Court geometry**
- Length 13.4 m. Short service line 1.98 m from the net. Net 1.524 m high at the centre and 1.55 m at the posts. Doubles long service line 0.76 m inside the back boundary; one guide says 0.72 m, which conflicts. Singles width 5.18 m, doubles width 6.10 m — [worldbadminton Laws](https://worldbadminton.com/laws/index.html); [BWF Laws Section 4.1 (29 May 2023 V2.1)](https://cob.org/wp-content/uploads/Section-4.1-Laws-of-Badminton-29-May-2023-V2.1.pdf); [badmintonfanatiker guide](https://badmintonfanatiker.com/badminton-court-size-height-and-all-you-need-to-know/) [snippet; the BWF court section itself was not opened].
- Chen et al. 2009 give the standard court length as 13.41 m (44 ft) — [JSSM 2009](https://jssm.org/jssm-08-657.xml-Fulltext).

**Shuttle speeds, aerodynamics, flight times**
- Chen, Pan & Chen 2009 (JSSM 8:657–662) — [JSSM](https://jssm.org/jssm-08-657.xml-Fulltext):
  - Elite initial speeds, citing Tsai et al.: smash 55–70 m/s (mean 62.12); jump smash 55–75 (68.16); clear 42–51 (47.76); drop 22–29 (25).
  - Quadratic drag (F = b·v²) fits best. Terminal velocity 6.51–6.87 m/s (6.86 m/s for the measured shuttle; Peastrel 1980: 6.80 m/s). Shuttle mass 5.19 g.
  - Model trajectories: 56 m/s at 30° reaches its apex at 0.88 s (6.81 m high) and lands after 2.33 s at 12.52 m. At 60° the apex is at 0.94 s and landing after 2.63 s at 10.65 m.
  - Landing is steep: 6.4 m/s vertical vs 1.5 m/s horizontal.
- Collet 2026 (arXiv, high-speed video of elite/international players) — [arXiv 2601.01412](https://arxiv.org/abs/2601.01412):
  - Shuttle speed halves about every 3.35 m, depending on a "speed index". Initial smash speed "can exceed 500 km/h". Time of flight grows exponentially with distance. Slice slows the shuttle.
  - Secondhand: a 300 km/h smash takes ≈ 0.44 s to travel 10 m, and flight time is ≈ +50 % for 11.5 m vs 10 m [snippet via a search result citing Collet; not verified in the full text].
- Cohen, Darbois Texier, Quéré & Clanet 2015, *The physics of badminton* (New J Phys 17:063001). Shuttle trajectories differ strongly from a parabola and approach a vertical asymptote, which summaries call an aerodynamic wall; at high speed the reach no longer depends on speed — [core.ac.uk PDF](https://core.ac.uk/download/47088083.pdf); [APS abstract](https://meetings-archive.aps.org/dfd/2011/m10/8/) [snippet].
- The ANYmal badminton work uses an aerodynamic length L = 4.1 m in its shuttle model — [Ma et al. 2025, arXiv 2505.22974v2](https://arxiv.org/html/2505.22974v2).
- World-class players produce shuttle speeds > 100 m/s. Successful returns depend on anticipation "because the flight time of the moving object is shorter than the physiologically required time for information processing" — [Hülsdünker et al. 2021, Front Hum Neurosci](https://frontiersin.org/articles/10.3389/fnhum.2021.779343/pdf) [snippet].

**Rally and tempo structure**
- Laffaye, Phomsoupha & Dor 2015 (JSSM 14:584–590), Olympic men's singles finals 1992–2012 — [JSSM](https://jssm.org/jssm-14-584.xml-Fulltext):

  | Final | Rally time | Rest time | Shots per rally | Shot frequency | Effective playing time |
  |---|---|---|---|---|---|
  | 1992 | 12.9 ± 1.0 s | 14.8 ± 1.4 s | 12.3 ± 0.9 | ≈ 0.9 shots/s | 34.7 % |
  | 2012 | 10.1 ± 0.7 s | 33.5 ± 1.5 s | 12.0 ± 0.9 (10.2 in the Discussion) | ≈ 1.3 (1.26) shots/s | 22.7 % |

  - Shot frequency rose about 34 %. "Stroke time" is defined as rally time divided by shots per rally.
  - The paper has internal inconsistencies, e.g. it calls the change in shots per rally a "twofold increase" while the reported values barely change.
- Other rally data:
  - Men's singles rally time 7.45 ± 1.60 s in 2006 vs 12.25 s in 2017 (+64 %), a preliminary study — [DSHS Köln record](https://fis.dshs-koeln.de/de/publications/does-a-decade-of-rally-point-system-impact-match-characteristics-/) [snippet].
  - Tokyo 2020 men's singles: rally 9.2 ± 7.15 s; the abstract numbers look garbled — [AASS](https://aassjournal.com/article-1-1161-en.html) [snippet].
- Shot mix, African Championships male singles: ≈ 6.5 shots per rally. Per-match stroke counts: drive 122.1, clear 118, smash 56.2, net 54.3, drop 24.2 — [ABU repository](https://kubanni.abu.edu.ng/handle/123456789/8972) [snippet].
- Women's singles, Japan Open 2017: 10.4 ± 1.2 shots per rally in the final eight vs 8.7 ± 1.1 in early rounds — [Sports 2020, PMC7077312](https://pmc.ncbi.nlm.nih.gov/articles/PMC7077312) [snippet; mapping of the numbers to this paper is uncertain].
- ShuttleArena (single-author preprint, Aug 2026): a physics-based badminton self-play environment with post-shot recovery targets. Ablations indicate learned recovery positioning is "competitively important" — [arXiv 2608.25246](https://arxiv.org/abs/2608.25246) [abstract only].

**Ready stance and split step**
- Shishido & Nishijima 2025 (PLOS ONE 20:e0316632), 2023 BWF World Championships, forehand rear-court movements, 148 scenes from 3 players, 30 fps video — [PMC11698525](https://pmc.ncbi.nlm.nih.gov/articles/PMC11698525/):
  - Split-step reaction time (opponent's hit → one foot leaves the ground): 0.24 ± 0.06 s, 0.24 ± 0.03 s and 0.25 ± 0.04 s for the three players.
  - Stance width (thenar-to-thenar distance / height): 0.52 ± 0.06, 0.51 ± 0.06, 0.52 ± 0.11. That is ≈ 88–93 cm for players 173–179 cm tall [calc].
  - Split-step positions cluster "close to the base", with 42–55 cm spread about the median position. The paper gives no base coordinates.
  - The paper's ANOVA reporting looks inconsistent.
- Hsueh, Pan & Tsai, ISBS 2016: 8 elite collegiate men, random opponent shots to 6 directions, 300 Hz motion capture and force plates — [ISBS 2016](https://ojs.ub.uni-konstanz.de/cpa/article/view/6891):
  - Hop at 0.014–0.037 s after the opponent's strike; landing at 0.117–0.138 s after. Neither differed between directions.
  - The foot opposite the movement direction produced the larger horizontal push-off force and is the main push leg.
  - Their conclusion: a hop simultaneous with the strike and a landing ≈ 0.18 s later lets the player "push off correctly in less than 0.3 sec after the shuttlecock is struck". They cite 0.18–0.2 s as the ideal landing time in tennis (Nieminen et al. 2014).
- Tennis comparison (Mecheri et al.): split-step take-off ≈ 40 ms before the opponent's stroke and landing ≈ 160 ms after, similar across expertise levels — [Mecheri et al.](https://pure.port.ac.uk/ws/files/13666713/Mecheri_et_al._Accepted.pdf) [snippet].

**Lunges and recovery**
- Lam et al. 2018 (PLoS ONE), 52 players (11 skilled and 15 unskilled per sex) — [PMC6185854](https://pmc.ncbi.nlm.nih.gov/articles/PMC6185854/):
  - Protocol: maximal "extreme" lunge onto a force plate to hit a shuttle hung 0.6 m high and 0.6 m from the plate centre, then return to the start within 3 s.
  - Approach speed (mean speed from the start to foot contact): male skilled 3.37 ± 1.22, male unskilled 4.37 ± 2.24, female 1.05–1.10 m/s (sex means 3.87 vs 1.08 m/s). The source itself flags the female value as odd.
  - Maximum lunge distance: 1.44–1.49 body heights (men) vs 1.14–1.17 (women).
  - Peak vertical GRF: male skilled 2.19, male unskilled 2.49, female skilled 2.01, female unskilled 2.95 BW (skilled 2.10 vs unskilled 2.72 BW).
  - Peak horizontal GRF: 1.57–2.47 BW (skilled 1.61 vs unskilled 2.40 BW).
  - Maximum vertical loading rate: 113–229 BW/s.
  - Foot contact time: 0.66–0.78 s (skilled 0.69 vs unskilled 0.75 s).
  - Footstrike angle: skilled 45.8° vs unskilled 32.4°.
  - The tables have copy errors: the knee-moment values duplicate the contact-time values.
- Kuntze, Mansfield & Sellers 2010 (J Sports Sci 28:183–191), 9 experienced men, kick vs step-in vs hop lunge. The hop lunge produced larger mean reaction forces in both the loading and drive-off phases. The step-in lunge had lower horizontal drive-off force than the kick lunge — [Loughborough repository](https://repository.lboro.ac.uk/articles/A_biomechanical_analysis_of_common_lunge_tasks_in_badminton/9349169) [snippet; full text returned 403]. Secondary sources cite its peak GRF as > 2.5 BW or ≈ 225 % BW [snippet].
- Hong et al. 2014 (J Appl Biomech 30:113–118), four lunge directions: the left-forward lunge had a higher first vertical impact force (2.34 ± 0.52 BW) than either backward lunge — [HKBU record](https://scholars.hkbu.edu.hk/en/publications/kinetics-of-badminton-lunges-in-four-directions/) [snippet].
- Mean peak GRF is ≈ 189 % BW for a single-foot lunge vs ≈ 225 % BW when both feet contact the ground — [Comput Methods Biomech Biomed Eng 2020](https://informahealthcare.com/doi/abs/10.1080/10255842.2020.1714958) [snippet].
- Lunges make up > 15 % of badminton movements (Kuntze 2010, Hong 2014, Mei 2017, as cited). Xie et al. 2025 used a lunge start distance of 1.5 × leg length and a 15 N stance threshold — [Frontiers Bioeng Biotechnol 2025](https://www.frontiersin.org/articles/10.3389/fbioe.2025.1558918/full).

**Movement speeds, accelerations and distances**
- Guo et al. 2025 (JSSM 24:901–909): 18 national-level male singles players, 110 sets, Catapult Vector S7 IMU at 100 Hz. Set winners had lower player load — [JSSM](https://jssm.org/jssm-24-901.xml-Fulltext). Per set:
  - 22.64 accelerations (> 2 m/s²) and 15.44 decelerations (< −2 m/s²).
  - 62.35 changes of direction (> 45° within 0.2 s): 45.77 to the left vs 16.57 to the right.
  - 21.58 jumps, 55.85 "explosive efforts" and ≈ 703.6 m covered (IMU estimate). Player load 74.06 au.
- In a maximum-effort forehand overhead footwork task, elite players moved at 3.51 m/s (fast) vs 3.17 m/s (90 % condition) — [MDPI Biology 2022](https://mdpi.com/2079-7737/11/10/1401) [snippet].
- Chiu et al. 2020 (Sensors), 30 university players, six-point footwork test: 14.8 ± 2.5 s overall. A waist accelerometer gave resultant mean values of 11.5–15.7 m/s² and maxima of 48–102 m/s². These include gravity and impact spikes, so they are not CoM decelerations — [PMC7660291](https://pmc.ncbi.nlm.nih.gov/articles/PMC7660291).

### Inferences
- **Average time budget per shot [calc].** 1 / shot frequency = 1/0.9 to 1/1.3 ≈ 1.1 to 0.77 s between successive hits in Olympic finals. Stroke time = rally time / shots: 12.9/12.3 ≈ 1.05 s (1992) and 10.1/12.0 ≈ 0.84 s (2012).
- **Per-stroke flight times [calc].**
  - Model: point-mass shuttle with quadratic drag, a = −g ẑ − (g/U_t²)|v|v, U_t = 6.8 m/s (Chen 2009). No spin or flip, adult contact heights, launch angles searched so the trajectory clears the net (≥ 1.6 m) and lands in court.
  - Consistency check: the drag length L = U_t²/g = 4.8 m agrees with Collet's half-speed distance (3.35 m / ln 2 = 4.83 m).
  - Drag-only straight-line flight time over 10 m, t = (L/v0)(e^{x/L} − 1): 0.54 s at 62 m/s, 0.41 s at 83 m/s, 0.34 s at 100 m/s. This is consistent with the secondhand Collet value of 0.44 s at 300 km/h.

  | Shot (v0, launch angle, contact height) | Time until shuttle descends through 1.0 m | Time to ground |
  |---|---|---|
  | Smash 62–83 m/s, −6° to −12°, 2.6 m | 0.23–0.47 s to the receiver plane 3.5 m past the net; 0.34 s to 1.0 m (62 m/s from the rear court) | 0.60 s |
  | Drive 30–35 m/s, +6–7°, 1.3 m | 0.61–0.62 s (≈ 4–4.6 m past the net) | 0.89–0.90 s |
  | Drop from the rear court, 15–20 m/s, +2–11°, 2.5 m | 0.72–0.91 s (lands 1.2–1.7 m past the net) | 0.94–1.11 s |
  | Net shot 4–6 m/s, +54–80°, 1.2 m, 0.4 m before the net | 0.68–1.08 s | 0.93–1.28 s |
  | Flat/attacking clear 45–48 m/s, +7–11°, 2.5 m | 1.03–1.16 s | 1.23–1.35 s |
  | High clear 45–48 m/s, +33–37°, 2.5 m (apex 6.4–7.1 m) | 1.95–2.10 s | 2.11–2.25 s |
  | Lift from the net 25–35 m/s, +53–64°, 0.8 m | 1.85–2.31 s | 2.02–2.46 s |

  These are model values, not match measurements. They bracket a realistic per-shot budget of ≈ 0.25–2.3 s.
- **Movement time left after the split step [calc].** Elite players start their first step ≈ 0.25 s after the opponent's hit (Shishido 2025; push-off < 0.3 s per Hsueh 2016). The remaining movement time is about flight time − 0.25 s:

  | Shot | Movement time |
  |---|---|
  | Smash | ≈ 0–0.25 s (essentially reach or lunge only) |
  | Drive | ≈ 0.35 s |
  | Drop / net shot | ≈ 0.5–0.85 s |
  | Clear / lift | ≈ 0.8–2.0 s |

- **Distances [calc from court geometry; the base position is assumed, not sourced].** With the base near the middle of the half-court (≈ 3.5–4 m from the net):
  - Front corners (≈ 0.3 m inside the sideline, 0.8 m from the net): ≈ 3.0–3.7 m.
  - Rear corners (≈ 6.0 m from the net): ≈ 3.0–3.3 m.
  - Sidelines: ≈ 2.3 m.

  Arm + racket reach (≈ 1.2–1.5 m for an adult, unverified) shortens the CoM displacement to ≈ 1.5–2.5 m. A shorter robot with less reach must move its CoM further.
- **Human lunge timing [calc].** A male maximal lunge in Lam 2018 covers ≈ 1.47 × 1.75 m ≈ 2.6 m at a mean 3.87 m/s, i.e. ≈ 0.65–0.7 s from start to front-foot contact. This is consistent with drop and net-shot movement budgets.
- **Robot feasibility frontier [calc].** Rest-to-rest trapezoidal profile with acceleration = deceleration = a: t_min(d) = d/v_max + v_max/a when d ≥ v_max²/a, otherwise 2√(d/a).

  | (v_max, a) | d = 0.5 m | 1.0 m | 1.5 m | 2.0 m | 2.5 m | 3.0 m | 3.5 m |
  |---|---|---|---|---|---|---|---|
  | (1.0 m/s, 2 m/s²) | 1.00 s | 1.50 s | 2.00 s | 2.50 s | 3.00 s | 3.50 s | 4.00 s |
  | (1.5 m/s, 2 m/s²) | 1.00 s | 1.41 s | 1.75 s | 2.08 s | 2.42 s | 2.75 s | 3.08 s |
  | (1.5 m/s, 3 m/s²) | 0.82 s | 1.17 s | 1.50 s | 1.83 s | 2.17 s | 2.50 s | 2.83 s |
  | (2.0 m/s, 3 m/s²) | 0.82 s | 1.15 s | 1.42 s | 1.67 s | 1.92 s | 2.17 s | 2.42 s |
  | Human-like (3.4 m/s, 5 m/s²) | 0.63 s | 0.89 s | 1.10 s | 1.26 s | 1.42 s | 1.56 s | 1.71 s |

  - A walking-speed T1 (≤ 1–1.5 m/s) can meet 0.5–1 s budgets only for ≲ 0.5–1 m.
  - A 3.2 m net displacement (3.5 m minus the 0.3 m tolerance) within 1.2 s needs ≈ 2.7 m/s average (Fr ≈ 1.3), plus acceleration and deceleration.
  - Implication: sample curriculum (distance, time) pairs relative to this frontier, e.g. by slack = T_budget / t_min(d), rather than independently. Time budgets should be counted from a launch event that the robot observes.
- **Lunge loads scaled to the T1 [calc].** For 31.6 kg, 1 BW ≈ 310 N.
  - Human peak vertical GRF of 2.0–2.95 BW → 620–915 N. Peak horizontal 1.6–2.5 BW → 490–770 N.
  - The ratio of horizontal to vertical peaks (≈ 0.77 skilled, ≈ 0.88 unskilled) suggests a required friction coefficient of up to ≈ 0.8–0.9. The peaks are not simultaneous, so this is an upper bound.
  - booster_gym randomises friction over 0.1–2.0, so foot-slip metrics matter.
- **Split-step analogue for the robot.** The functional content is (a) being in a wide, loaded, double-support stance at the opponent's hit, and (b) starting the push-off with the leg opposite the movement direction within ≈ 0.25–0.3 s of the hit.
  - In simulation the "hit" is the shuttle launch time, which can be exposed as time-since-launch.
  - Whether a hop (stretch–shortening benefit) helps a PD-controlled T1 is unknown. It should be tested rather than imposed.

### Gaps
- No measured per-stroke flight times in elite singles were found; the table above is a model.
- No measured time intervals by shot type, and no base-position coordinates, were found.
- No quantitative kinematic studies of chassé, crossover or scissor-kick steps were found. The only directional finding is that the leg opposite the movement direction is the main push leg (ISBS 2016).
- No CoM deceleration values in m/s² for lunges or stops were found. A study using IMU + UWB tracking at international tournaments reportedly found maximum accelerations of ≈ 3.5–3.9 m/s², but its source could not be identified.
- The Kuntze 2010 full text was inaccessible, so its exact peak forces are only secondhand.
- Recovery time after a lunge is not quantified beyond the 0.66–0.78 s foot contact time (Lam 2018), which includes the drive-off.

## Q4. Simulation evaluation metrics and test protocols for stability and agility in legged-robot papers

### Takeaway
Legged-RL papers mostly report:
- fall or success rate under standardised pushes — force pulses of 50–300 N for 0.1–0.5 s, or velocity impulses of 0.5–1.0 m/s, in ±x/±y with repeated trials;
- command-tracking error and drift;
- energy (cost of transport or J/m);
- task timing, such as speed vs a baseline, time to get up, and success under a fixed or shrinking time budget.

For footwork, the most decision-relevant are success maps over (distance × time budget), arrival-state stability (MoS / capture point in the support polygon, CoM speed, time to settle), foot slip, and post-arrival push tolerance.

### Cited Findings
- **van Marum et al. 2024** (IROS; Digit humanoid) — [arXiv 2404.19173v2](https://arxiv.org/html/2404.19173v2). The benchmark covers command following, disturbance rejection and energy efficiency.
  - **Disturbance rejection.** A weight on a rope attached to the base at 122 cm is released and then cut by a microcontroller after a set duration. This gives 79–214 N for 200–500 ms, in +X, −X, +Y and −Y. Up to 5 trials per impulse, stopping at the first failure. Metric: % of trials without a fall. The best policy passed all tested impulses, plus 258 N × 500 ms in all directions.
  - **In-place rotation.** 0.5 rad/s for 1, 5 or 30 s, starting inside a 2 ft circle. Metrics: angular error and lateral drift. The Agility controller drifted up to ≈ 2 m at 30 s.
  - **Velocity tracking.** A 1 m/s command for 10 s gave measured speeds of 0.74, 1.04 and 1.13 m/s for the three controllers.
  - **Energy.** ∫τ·ω from estimated torques, reported as J/m. The authors estimate the RL controllers spend at least 33 J/m on no useful purpose, and the model-based Agility controller used less energy than both RL controllers.
- **Variable-stiffness RL locomotion.** Trunk pushes of 50–300 N for 0.1 s; failure = fall; success rates per force band; the training range was 150 N — [arXiv 2502.09436](https://arxiv.org/pdf/2502.09436) [snippet].
- **RecoverFormer (2026).** Recovery success 100 % at 50–100 N, 85 % at 150 N, 79 % at 200 N and 68 % at 250–300 N — [EmergentMind summary of arXiv 2604.22911](https://www.emergentmind.com/papers/2604.22911) [third-party summary; unverified].
- **Biped push recovery.** Metrics are maximum detour distance and fall-over rate. Fall-over rate is more common in simulation because a wider range of push magnitudes can be tested — [arXiv 2007.15242](https://ar5iv.labs.arxiv.org/html/2007.15242) [snippet].
- **Default training pushes in common codebases.**
  - legged_gym: `push_robots = True`, `push_interval_s = 15`, `max_push_vel_xy = 1.0` m/s — [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), lines 126–128.
  - Isaac Lab v2.3.2 velocity task: `push_by_setting_velocity` every 10–15 s with x, y ∈ [−0.5, 0.5] m/s. The reset-time `base_external_force_torque` term has a zero force range — [velocity_env_cfg.py @ v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py), lines 186–227.
  - booster_gym (T1): push force range [0, 10] N with Gaussian distribution and push torque [0, 2] N·m, applied for 1 s every 5 s; "kick" velocity [0, 0.1] m/s (Gaussian) every 2 s — [envs/T1.yaml](https://github.com/BoosterRobotics/booster_gym/blob/main/envs/T1.yaml). Reading the range as a Gaussian σ is my interpretation.
- **Haarnoja et al. 2024** (Science Robotics; OP3 small humanoid with 20 actuated joints). Agility is reported against a scripted baseline: walking 181 % faster, turning 302 % faster, kicking 34 % faster, and 63 % less time to get up. The v1 preprint reported 156 % and 24 % instead — [arXiv 2304.13653](https://arxiv.org/abs/2304.13653).
- **Ma et al. 2025** (Science Robotics; ANYmal quadruped + arm, badminton) — [arXiv 2505.22974v2](https://arxiv.org/html/2505.22974v2):
  - **Success definition.** Level I: the racket centre is within 0.1 m of the interception point at the commanded time; failure rate in the service area was "negligible". Level II adds perception error. Success maps by court region use a robot starting at the centre.
  - **Fixed 1.6 s distance tests.** 0.5 m: no locomotion. 1.5 m: irregular gait with 3 feet in contact at the swing. 2.2 m: galloping-like gait with 1.0 m arm extension.
  - **Time-urgency test.** A 0.8 s budget was reachable with arm extension. At 0.4 s the target was physically unreachable, and the robot missed rather than make excessive base motion.
  - **Timing.** The perception system registers the trajectory 0.357 s after the opponent's hit, then the shuttle needs 0.654 s on average to reach interception height. Interception targets are 0.9–1.4 m above the base.
  - **Shuttle sampling.** Launch velocity vx ∈ [−19, −13], vy ∈ [−3, 3], vz ∈ [9, 15] m/s, launched from 6–7 m.
  - **Statistics and reward.** Error bars come from 6,600 trials. The reward includes "stand still without target" (+16). No fall rate is reported.
- **Cost of transport.** Specific cost of transport is power / (m·g·v). ASIMO is ≈ 3.2 (3.23). The Cornell passive-based biped is "comparable to a human walker", and ASIMO uses ≥ 10× a human's energy per unit weight and distance — [Wikipedia: Passive dynamics](https://en.wikipedia.org/wiki/Passive_dynamics); [Cornell news](https://news.cornell.edu/node/277206); [Collins et al. 2005, Science 307:1082–1085, TU Delft record](https://repository.tudelft.nl/record/uuid:14dd4e59-e9d3-4354-bf64-d979425e1a79). The human value of ≈ 0.2 was not confirmed in a fetched source.
- **Stability margins as metrics.** Spatial b and temporal τ are defined in Hof 2005, with the Curtze 2024 caveats (see Q2).

### Inferences
- **Proposed footwork evaluation suite (my synthesis of the above, for a fixed policy):**
  1. **Success over distance × time budget.** Success heatmap over distance d ∈ 0–3.5 m, 8 directions, and budget T ∈ 0.4–2.4 s. Success = within 0.3 m when the shuttle descends through 1.0 m, and not fallen.
     - Summarise as T50(d), the budget at which success = 50 %. This is the time-to-target-vs-distance curve.
     - Plot it against the kinematic bound t_min(d) (Q3 table) and against the per-stroke budgets (Q3).
  2. **Arrival-state stability at the evaluation instant.** |v_CoM|, signed MoS b (ξ vs support polygon), whether the capture point is in the polygon (capturable without a step), base roll/pitch, number of feet in contact.
  3. **Post-arrival hold (e.g. 1 s).** Maximum horizontal CoM excursion, time to settle (e.g. |v_CoM| < 0.1 m/s with no foot lift-off), number of extra steps, fall rate within 2 s.
  4. **Push tolerance at arrival [calc].** Velocity impulses Δv = 0.2, 0.4 and 0.6 m/s in 8 directions. For the T1, 0.2 m/s ≈ b of 5 cm; 0.5 m/s ≈ 0.12 m XCoM shift, about half a foot length; 1.0 m/s ≈ 0.245 m, more than a foot length, so a step is needed. Alternatively, force pulses of 30–150 N for 0.1–0.2 s (3–30 N·s, i.e. Δv ≈ 0.1–0.95 m/s for 31.6 kg).
  5. **Efficiency and hardware proxies.** Foot slip (horizontal displacement of in-contact feet, m per arrival), peak contact force / BW, energy per arrival in J or CoT, and the fraction of time with |τ| ≥ 0.95 τ_max.
  6. **Match level.** Hit success, rally length, win rate. These are the outcomes all of the above should predict.
- **Protocol hygiene.** Fall rate depends on push timing (gait phase), duration and direction. Fix these and report them, as van Marum does with direction × magnitude × duration and up to 5 trials each.

### Gaps
- RecoverFormer numbers are third-party. The robot mass in the variable-stiffness paper was not retrieved, so its pushes cannot be converted to Δv.
- I found no standard humanoid "agility benchmark" with published time-to-target-vs-distance curves.
- No CoT values for the T1 or for recent RL humanoids were found.

## Q5. Booster T1 physical specifications needed to apply these metrics

### Takeaway
- **Size and DoF:** ≈ 1.18 m tall, ≈ 30 kg (31.6 kg summed from the official URDF links), 23 DoF (12 leg, 8 arm, 1 waist, 2 head).
- **Geometry:** hip-to-sole leg length ≈ 0.555–0.558 m (thigh 0.236 m, shank 0.28 m); foot 0.223 × 0.10 m; hip-joint spacing 0.212 m; CoM ≈ 0.59 m above the sole in the default crouch.
- **Torque limits (official open-source model and deploy config):** knee 60 N·m; hip pitch 45 N·m (URDF) or 60 N·m (deploy); hip roll 25–30 N·m; hip yaw 30 N·m; ankle pitch 20–24 N·m; ankle roll 15 N·m; waist 30 N·m; arms 10–18 N·m. Reseller materials instead claim 130 N·m peak knee torque, a conflict that is not resolved.
- **Speed:** published walking speeds are 0.5–1.2 m/s, and booster_gym trains with ±1 m/s commands.

### Cited Findings
- **Reseller and RoboCup-team specs:**
  - 118 cm, 30 kg.
  - 23 DoF (legs 12, arms 8, head 2, waist 1); 31 DoF with grippers and 41 with dexterous hands.
  - Peak knee torque "up to 130 N·m".
  - Waist ±58°, knee −11° to 123°.
  - Dimensions 118 × 47 × 23 cm; arm reach 45 cm; calf + thigh length 57 cm.
  - Forward speed "> 0.5 m/s" (a distributor). UT Austin Villa's 2025 team specification lists 1180 mm, 30 kg and 0.8 m/s. Another RoboCup team sheet lists 1.2 m/s.

  Sources: [Generation Robots](https://www.generationrobots.com/blog/en/booster-t1-the-humanoid-development-platform-for-researchers-and-developers/); [RobotShop](https://uk.robotshop.com/products/booster-t1-humanoid-robot-standard); [QuakeLogic datasheet](https://quakelogic.net/datasheets/QL-Booster-T1-Humanoid-Robot-for-Developers.pdf); [UT Austin Villa 2025 spec](https://cs.utexas.edu/~AustinVilla/humanoid/assets/qualification_materials/2025/UT%20Austin%20Villa%20AdultSize%20Team%20Specification.pdf). These are search-snippet level: which number comes from which page was not checked page by page, and no official Booster spec page was retrieved.
- **Official Booster Robotics open-source model** — [booster_gym](https://github.com/BoosterRobotics/booster_gym), commit da396a0 (2025-12-23), files `resources/T1/T1_serial.urdf` and `T1_locomotion.urdf`:
  - 23 revolute joints. Link masses sum to 31.61 kg; the trunk link is 11.7 kg.
  - URDF effort and velocity limits:

    | Joint | Effort limit | Velocity limit |
    |---|---|---|
    | Head yaw / pitch | 7 N·m | 12.56 rad/s |
    | Shoulder pitch/roll, elbow pitch/yaw | 18 N·m | 18.84 rad/s |
    | Waist | 30 N·m | 10.88 rad/s |
    | Hip pitch | 45 N·m | 12.5 rad/s |
    | Hip roll | 30 N·m | 10.9 rad/s |
    | Hip yaw | 30 N·m | 10.9 rad/s |
    | Knee | 60 N·m | 11.7 rad/s |
    | Ankle pitch | 20 N·m (24 in T1_locomotion.urdf) | 18.8 rad/s |
    | Ankle roll | 15 N·m | 12.4 rad/s |

  - Joint ranges (rad):
    - Hip: pitch −1.8 to 1.57; roll (left) −0.2 to 1.57 (−0.3 in locomotion.urdf), roll (right) −1.57 to 0.2; yaw ±1.0.
    - Knee 0 to 2.34; ankle pitch −0.87 to 0.35; ankle roll ±0.44.
    - Waist ±1.57.
    - Shoulder pitch −3.31 to 1.22; shoulder roll (left) −1.74 to 1.57; elbow pitch ±2.27; elbow yaw (left) −2.44 to 0, (right) 0 to 2.44.
    - Head yaw ±1.57; head pitch −0.35 to 1.22.
  - Kinematics:
    - Hip-pitch joints at y = ±0.106 m.
    - Joint offsets down the leg: hip pitch → roll 0.02 m; roll → yaw 0.0819 m; yaw → knee 0.134 m (x −0.014 m); knee → ankle 0.28 m; ankle pitch → roll 0.012 m.
    - Foot collision box 0.223 × 0.10 × 0.03 m.
- **Deploy config** (`deploy/configs/T1.yaml`, same repo):
  - `torque_limit`: head 7/7; arms 10 each; waist 30; per leg: hip pitch 60, hip roll 25, hip yaw 30, knee 60, ankle pitch 24, ankle roll 15 N·m.
  - PD stiffness 200 N·m/rad (hips, knee), 50 (ankle), 20 (arms).
  - Default pose: hip −0.2, knee 0.4, ankle −0.25 rad; shoulder pitch 0.2, shoulder roll ∓1.35, elbow yaw ∓0.5 rad.
  - Ankles use a parallel mechanism (indices 15, 16, 21, 22).
- **Training config** (`envs/T1.yaml`, same repo):
  - Simulation dt 0.002 s with decimation 10, i.e. a 50 Hz policy.
  - Initial base height 0.72 m; `base_height_target` 0.68 m; `terminate_height` 0.45 m.
  - `feet_distance_ref` 0.2 m.
  - Randomisation: friction 0.1–2.0, base mass ×0.8–1.2, base CoM ±0.1 m. Commands and pushes as in Q1 and Q4.
- **Booster Gym paper.** An end-to-end RL locomotion framework validated on the T1, covering omnidirectional walking, disturbance resistance and terrain adaptability. The abstract gives no numbers — [arXiv 2506.15132](https://arxiv.org/abs/2506.15132).

### Inferences
- **Forward kinematics on T1_serial.urdf [calc]**, solving for the sole at z = 0:
  - Zero pose: CoM 0.605 m and hip-pitch axis 0.558 m above the sole.
  - Default stance: CoM 0.588 m; trunk-link origin 0.671 m, consistent with the 0.68 m target; hip axis 0.555 m.
  - The CoM is ≈ 0.06 m forward of the trunk origin. This gives ω0 = √(g/z_c) ≈ 4.08 s⁻¹ and 1/ω0 ≈ 0.245 s.
- **Quantities for applying the Q1–Q4 metrics [calc]:**
  - L ≈ 0.555 m: Fr = 0.5 at ≈ 1.64 m/s, Fr = 1 at ≈ 2.32 m/s.
  - 1 BW ≈ 310 N.
  - Single-foot support polygon 0.223 × 0.10 m.
  - Knee torque per body mass: 60 N·m / 31.6 kg ≈ 1.9 N·m/kg per knee. Human lunge knee-extension moments of 0.8–1.27 "Nm/BW" (Lam 2018) cannot be compared because the unit is ambiguous.
- **Torque, not joint speed, is likely the binding limit.** Joint velocity limits (≈ 11–12.5 rad/s at hip and knee) allow foot speeds relative to the hip of several m/s.
- **The 130 N·m vs 60 N·m conflict** may be the actuator's peak rating vs a software/continuous limit, or a different hardware revision; this is unverified. For simulation, use the URDF/deploy limits and say which limit was used.

### Gaps
- No official Booster T1 datasheet was retrieved. Maximum walking or running speed is not officially published; the 0.5 / 0.8 / 1.2 m/s figures come from third parties.
- No actuator torque–speed curves, real foot-sole friction, battery-limited power, or T1-specific push-recovery results were found.
- Whether the 130 N·m peak-torque claim applies to the current T1 version is unknown.
