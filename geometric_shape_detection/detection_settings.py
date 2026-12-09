# geometric_shape_detection/settings.py
# ================================================================
# 几何形状检测（Line / Ellipse / Arc 目标检测）的【全部可调参数】。
#
# 本文件是这三个检测程序唯一需要修改参数的地方：
#   · 预处理（二值化 / 去 margin）           —— ellipse_common / line_detection 共用
#   · RANSAC 与椭圆/弧的形状约束             —— ellipse_common（Ellipse / Arc 共用）
#   · 实心/空心、开口、position 等属性判定   —— ellipse_common
#   · 直线检测专属参数                        —— line_detection（统一加 LINE_ 前缀）
#   · Fake Arc Filtering 参数                 —— arc_detection
#
# 各检测模块只从这里 import 参数（并在自身命名空间保留旧名字，兼容原有调用方 /
# 诊断脚本），因此【只需改本文件】即可调整检测行为，不需要改各 .py 里的实现。
# 注意：模块内部仍有少量实现常量（正则、键名表、私有键等）不属于“可调参数”，
#       保留在各自模块中。
# ================================================================

# ================================================================
# ==========  ellipse_common.py：预处理 / RANSAC / 形状约束  ========
# ================================================================
# 说明：这些常量同时被 line_detection（预处理三项）、arc_detection、
#       ellipse_detection 复用；名称保持 ellipse_common 中的原样。
# ================================================================
# ==================  可调参数（预处理 / RANSAC）  ================
# ================================================================
BINARY_THRESH = 60        # 灰度二值化阈值：像素 > 该值视为前景（字符笔画）
MARGIN_DROP_MIN_PTS = 10  # 去 margin 后前景点最少数量，少于该值则跳过该样本
MARGIN_PAD = 8            # 去 margin 后向外补的像素边界

RANSAC_NUM_ITER = 500         # RANSAC 迭代次数
RANSAC_INLIER_THRESH = 0.04   # 内点判定阈值：椭圆代数距离绝对值小于它算内点
RANSAC_MIN_INLIER_RATIO = 0.2 # 椭圆候选最少内点占比
RANSAC_TOP_K = 15             # 最终返回条数上限 K（满足全部约束的候选中，按各 Object 口径排序后取前 K 条）
# 候选池大小：进入约束过滤之前的 RANSAC 候选数量。必须 >= RANSAC_TOP_K，且通常取更大值，
# 否则“过滤掉不满足约束的候选”后可能凑不够 K 条。最终 K 由 RANSAC_TOP_K / 调用方 top_k 决定。
# ★ 训练成本（2026-11 实测，tests/ab_pool60.py：10 个 digit rule × 自身 label 前 8 张 + digit_5
#   rule × label 7 前 8 张，pool=100 与 pool=60 各跑一遍）：
#     pool 100 → 60：总耗时 76.2s → 55.3s（-27.4%），自身 label 平均匹配概率 0.7649 → 0.7598
#     （-0.005），可检出张数持平（77/80），label-7 上 digit_5 rule 误匹配反而更少
#     （digit_7 rule 6/6 胜出，pool=100 时有 1 张被 digit_5 抢走）。
#   因此把候选池降到 60（与调用方 multi_rule_detection.CANDIDATE_POOL=60 对齐）：
#   RANSAC 之后每条候选都要做配准 / 覆盖 / 开口 / 突出判定，这一层是主要开销。
RANSAC_CANDIDATE_POOL = 60

# Radius（椭圆尺寸）只有【唯一】配置来源：调用方传入的 radius_range。
# 本库【不再提供任何硬编码默认半径】—— 严格一致要求默认值必须来自
# basic_concepts.json 的 radius.default，由消费者（multi_rule_detection.py）
# 读取该 JSON 后【显式传入】。若调用方传 None，radius_within 会报错而不是静默兜底，
# 从而彻底杜绝“代码里的值”与“JSON 里的值”再次失配。
# 不再有“RANSAC 内部硬编码比例”的第二道门槛，避免两套参数互相掩盖。

# ---- 几何退化门（Detected Object 口径，取代“内点个数门”）----
# 判定“这条候选还能不能度量”的标准不是 RANSAC 内点数，而是【映射回原图后的实弧几何】：
#   · MIN_POINTS_FOR_ARC      : 最少点数（2 点即可确定两个角位置，3 点以上才有块结构意义）；
#   · MIN_REPROJECTED_ARC_DEG : 实弧在原图上的【最小可测张角】。能包住所有几何极角的最小
#     连续弧长小于该值 → 弧退化（所有点挤在极小一段圆周上），开口/单值/覆盖都无从判定。
MIN_POINTS_FOR_ARC = 2
MIN_REPROJECTED_ARC_DEG = 5.0

# ---- 弧/椭圆【近直线（rim-grazing）拒绝】—— 形状约束（不是 Properties）----
# 典型失败模式（实测：digit_5_combined.json 的 Arc 在 MNIST label 7 上误检）：
#   一条【直】笔画可以被 RANSAC 拟合成“极扁椭圆”，它的两条长边同时压在同一条笔画的
#   两侧（rim-grazing，椭圆“贴着”笔画的边缘走）—— object_points 覆盖率、开口大小、
#   半径、位置全部满足 JSON 的硬约束，于是被当成一条真弧。
# 判据（两条都用 object_points 口径，不需要图像）：
#   ① aspect       = b/a（拟合椭圆自身的长短半轴比）；
#   ② straightness = 对象采样点相对自身最佳拟合直线的 RMS 距离 / 主轴跨度
#                    （见 object_straightness）：直线笔画 → ≈0；真弧 → 明显 > 0。
# 必须【两条同时过低】才判“近直线”：
#   · 只看 ① 会误杀细长真弧（digit 2 的钩、digit 9 的小环，aspect 本来就小）；
#   · 只看 ② 会放过“矮胖的短弧”（跨度小 → RMS/span 天然偏大）。
# ★ 阈值来自 object_points 口径实测（tests/diag_shape_stats.py / tests/diag_arc_joint.py /
#   tests/diag_arc_joint2.py：digit_5 rule × MNIST Test 前 10 张，只统计已通过 radius / opening /
#   position 的候选，real = label 5，fake = label 7）：
#     保持率网格（aspect × straightness，real 候选 / fake 候选）：
#       asp>=0.20~0.35 & str>=0.13 → real 91.4% 、fake 65.5%（假弧剔除 34.5%）
#       asp 在 0.20~0.35 之间移动几乎不改变结果（real 0.911~0.914，fake 0.653~0.655）
#       —— 真正起分辨作用的是 straightness；aspect 只作“极扁拟合”的快速否决。
#       放宽到 str>=0.10 时 fake 保留 87.5%（拦截明显变弱）；收紧到 0.15 real 只剩 86%。
#     取 ARC_MIN_ASPECT=0.30 / ARC_MIN_STRAIGHTNESS=0.13：real 候选保留 91.4%、
#     10/10 张图仍能检出、真弧覆盖（rule 级）94.7%；fake 候选剔除 34.5%、rule 级剔除 12.8%。
ARC_MIN_ASPECT = 0.30          # 弧拟合椭圆的长短半轴比下限：低于它 = 近直线拟合
                               # ★ 自 2026-11-27 起 Arc Detection 不再执行该约束（与 opening_size
                               #   重复，见 arc_not_straight 文档）；常量仅供该工具函数 / 对照分析使用。
ARC_MIN_STRAIGHTNESS = 0.13    # 对象采样点弯曲度下限（RMS/跨度）：低于它 = 采样点近似共线（同上，已不参与 Arc 判定）

# 椭圆（闭合环）同一判据，阈值更宽：digit 8/9 的环本身就是很扁的椭圆（不是近直线），
# 用弧的 0.30 会把真环一起杀掉。
# ★ 实测（tests/diag_ellipse_json.py：digit_0/6/8/9 的 Ellipse 定义 × 自身 label 前 10 张，
#   只统计已通过 radius / opening / position 的候选）：
#     aspect（b/a）P0/P5：digit 0 = 0.30/0.46；digit 6 = 0.22/0.37；digit 8 = 0.21/0.34；digit 9 = 0.28/0.36
#     straightness（RMS/跨度）P5：0.121 ~ 0.162
#     取 aspect>=0.20 且 straightness>=0.13：真环候选保留 89% (digit 8) / 92% (digit 9) /
#     95% (digit 6) / 99% (digit 0)，且【每张图都仍有候选】（10/10、9/9）；
#     若把 straightness 放宽到 0.10 可保留 >=98.6%，但对退化环的拦截明显变弱，故取 0.13。
#     假环侧（label 7）：digit 0/9 rule 在 label 7 上能通过全部硬约束的椭圆候选数 = 0，
#     digit 6 rule 仅 4 条（其中 2 条被本约束剔除）。
ELLIPSE_MIN_ASPECT = 0.20       # 椭圆长短半轴比下限：低于它 = 近直线拟合（退化环）
ELLIPSE_MIN_STRAIGHTNESS = 0.13 # 闭合环对象采样点弯曲度下限（RMS/跨度）

# ---- Detected Object 的【对象采样点 object_points】= 对象属性的唯一度量域 ----
# 【术语，必须先分清（严格）】
#   · inlier / consensus set / support set  —— CV 鲁棒估计（RANSAC）里的标准说法：
#     “支持该假设的数据点”。它是【拟合证据】，受采样与内点阈值影响、稀疏，**不是对象本身**，
#     因此【不能】作为对象属性的度量域（用它会量出 360°/N 的采样空档噪声）。
#   · object_points（Detected Object 的对象采样点）—— 把拟合几何【映射回原图】后，
#     真实落在该几何【附近】的前景像素（严格定义见下方【术语】与【Detected Object 的
#     严格定义】；2026-11-26 口径收敛：既不是等参数重采样，也不是 RANSAC inlier）。
#   本库所有 Object 属性（opening / 第二空档 / 开口方向 / 单值弧 / 圆周突出 / 覆盖率）
#   一律以 object_points 为度量域；RANSAC inlier 只用于拟合本身与诊断。
OBJECT_TOL_PX = 1              # 对象采样点判“落在笔画上”的像素邻域半径（取 0 会因栅格化产生伪缺口）
OBJECT_CONTOUR_SAMPLES = 720   # 椭圆整圈等参数采样点数（720 → 参数角 0.5°/点，足够分辨 1° 级缺口）

# ================================================================
# 【术语：Detected Object（检测对象）与 Detected Object Set（检测对象集）—— 必须先分清】
#   · Detected Object     —— 【一个】对象 = 把拟合几何（Line / Arc / Ellipse）映射回原图后，
#                            真实落在该几何【附近】的前景像素集合：
#                                object_points = { p ∈ 前景点 : dist(p, 几何) <= REPROJECT_EPS_PX }
#                            一条 rule 的 objects 里【每一个 object 条目】检出的就是一个
#                            Detected Object（ellipse_common 的 Object / object_points 均指它）。
#   · Detected Object Set —— 由【一个或多个】Detected Object 组成的组合：同一个 rule 的
#                            【全部 object】在同一个 rank 下各取一个 Detected Object，拼成
#                            一个 Set。因此 Set 内 Detected Object 的【数量由规则决定】
#                            （= 该 definition 的 objects 数量），与 Set 的个数 TOP_K 无关。
#   ★ 不可混用：Detected Object = 一个对象；Detected Object Set = 一组对象。
#
# 【Detected Object 的严格定义（2026-11 用户指定）—— 全部形状统一口径】
#   · Line / Arc / Ellipse 共用同一个 ε（不再各自一套容差）；
#   · RANSAC inlier（共识集）【不进入】Object 定义：inlier 只是拟合证据。实测（tmp/
#     diag_reproj_eps.py，MNIST）：椭圆代数阈值 0.04 的 inlier 到椭圆的欧氏距离 P50≈3.0px、
#     P95≈3.9px、max≈6.9px —— 直接并进来会把“看起来仍是这个形状”的几何丢掉；
#     ε 带内的前景像素已经完整包含“肉眼属于该形状的全部墨迹”，因此
#     object_points == ε 带（并集里被 ε 夹住的 inlier 已被包含）。
#   · 所有 Object 属性（开口 / 第二空档 / 单值弧 / 突出 / 覆盖率 / 实心）都只在这个
#     ε 带上度量，绝不退回 inlier、也不用“等参数重新采样”的点。
#
# ★ ε 取 1.5px 的实测依据（tests/diag_reproj_eps.py）：
#   · MNIST 笔画半宽 P50=1.0px / P95=1.41px → 1.5px 覆盖整根笔画（宽度 ≤3px 的墨迹全部属于对象）；
#   · 同时是“看起来还像不像这个形状”的上限：椭圆短半轴 b 若小于 ε，±ε 带会把整个内部
#     吞掉、形状语义消失 → 由下面的 MIN_SEMI_MINOR_PX / ellipse_band_valid 在 Detection
#     阶段硬挡（b >= ε，k=1；取 k=1 的实测理由见该常量处的注释）；
#   · 与历史口径 OBJECT_VISIBILITY_TOL_PX=1.5（“这笔墨迹算不算这条曲线的笔画”）同值，
#     Object 定义直接继承这个已标定容差，不引入新的标定。
REPROJECT_EPS_PX = 1.5
# 兼容别名（旧名只表达“容差”，语义已并入上面的统一 ε）。
OBJECT_VISIBILITY_TOL_PX = REPROJECT_EPS_PX

# ---- 小椭圆有效性：ε 带的几何下限 b >= ε（Detection 阶段硬门）----
# ★ 物理原因：b <= ε 时，椭圆【内部任意一点】到边界的距离都 <= ε → ε 带把内部整个吞掉，
#   于是“空心环”与“实心点”在 object_points 上不再可分（开口 / 覆盖率 / 单值弧全部失去
#   意义），短轴两端也会映射到同一段弧长。因此 b >= ε 是 Object 口径的【有效域】下限。
# ★ 为什么取 k=1（b >= 1.5px）而不是 k=2（b >= 3px）：实测（MNIST，n=40 张，
#   label 0/6/8/9，tests/d_small2.py 与 tests/d_small_gate.py 选同一批图、同一 RANSAC 随机流）：
#     · RANSAC 原始候选（n=2400）：b<1.5 占 5.6%（134 条，正好等于门的命中数），
#       b<3.0 占 32.5%；
#     · 通过 Ellipse 两条形状约束后（n=389）：b<1.5 已占 0.0%（一条都没有），
#       而 b<3.0 仍占 15.4%（60 条）—— 其中包含 digit 8 的内孔（半径 ≈3px）这类
#       【真实对象】，k=2 会实打实地伤召回；
#     · 换句话说：k=1 在这批数据上【不改变任何结果】（tests/d_gate_ab.py：ON/OFF 各 389 条、
#       逐样本候选集 0 差异；形状约束已先挡掉全部退化拟合），它只是把“ε 带必须还留有内部”
#       这条有效域保证显式化、不再依赖别的约束碰巧兜住；而 k=2 则是有代价的形状取舍，故不采用。
MIN_SEMI_MINOR_PX = REPROJECT_EPS_PX


def ellipse_band_valid(a, b, eps=None):
    """
    小椭圆【有效性】判定：短半轴 b（以及长半轴 a）是否不小于统一 ε。

    b < ε 时 ε 带覆盖整个椭圆内部，“空心环 / 实心点”不可分，Object 属性无意义。
    Detection 阶段据此拒掉退化拟合（计入 n_rejected_by_small），不再往下算属性。

    参数：
      a, b : 拟合椭圆半轴（b 为短半轴；a>=b 由 ellipse_get_axis 保证）
      eps  : ε（像素）；None 用 REPROJECT_EPS_PX
    返回 bool。
    """
    eps = MIN_SEMI_MINOR_PX if eps is None else float(eps)
    return bool(min(float(a), float(b)) >= eps - 1e-9)


# ---- 空档（gap / opening / 断块）的度量域：沿几何的【弧长 (px)】----
# ★ 为什么角度阈值在像素点域上会失效（实测 tests/diag_eps_angles.py）：
#   像素点在圆周上的切向间距恒为 ~1px，换算成【圆心角】是 atan(1/r)（r=5 时 ≈11°），
#   超过了旧的固定阈值（8° / 10°）—— 同一枚闭合环在像素点域上会被量出 10~20° 的“伪空档”，
#   仅仅因为采样变稀，与形状本身无关；分辨率一变阈值就失效，说明角度不是稳定度量。
# ★ 因此本库统一：空档先在【弧长 (px)】上测量（与分辨率无关），再用椭圆自身的 t→s→ang
#   映射换算成“开口多大”这类必须用角度表达的用户属性。
#   · 每个前景像素在切线方向占 ±OBJECT_SIGHT_HALF_PX 弧长（半像素足迹）；
#   · 相邻像素（含对角 1.41px）之间的自然缝隙都被这半个像素合并 → 连续笔画内部空档 = 0。
OBJECT_SIGHT_HALF_PX = 0.5
# 空档判定的弧长分辨率下限（px）：角度阈值换算到小对象上会退化成 0.n px，
# 取 max(角度阈值换算的弧长, ARC_GAP_FLOOR_PX)，与分辨率解耦。
ARC_GAP_FLOOR_PX = 1.0


# ---- 弧【单值弧 / 无折返】判定（属于 Candidate Arc Detection 阶段的几何约束）----
# 严格规范：Arc 必须是【某一条椭圆】上的一段。逆向弯曲（S 形，两段反向圆弧拼接）映射回
# 椭圆后会【折返】（走到极值再往回走），其对象采样点在原图弧上被切成 >=2 个分离块。
# 判定（Detected Object 口径）：把 object_points 映射回拟合椭圆、取椭圆上真实点相对圆心的
# 【几何极角】（见 ellipse_reprojection_angles，与 compute_gap 同一映射），去掉最大空档
# （=开口）后，实弧段若出现“块间间隙”超过下阈值，判为非单值弧（拒绝）。
# 真·单圆弧的几何极角单调连续，块间间隙接近采样缝隙，远小于该阈值。
# 该阈值取比 MULTI_OPENING_MIN_DEG 略大，区分的是“折返”而非“几何断开”。
#
# ★ 阈值来自【object_points 口径的实测分布】（tmp/diag_thresholds_object.py，
#   MNIST 每 digit 20 张 × 前 12 条 RANSAC 候选；ring_tight = coverage>=0.95 且 a/b<=3）：
#     真环（digit 0/6/8/9）实弧段内部间隙：P50≈1.0°  P90≈1.4°  P99≈5.1°  max≈8.2°
#   → 旧值 20° 是 inlier 口径的产物（inlier 稀疏，块间缝隙本来就大），换成几何采样后
#     20° 会让“折返/多块”候选几乎全部通过（等于没有这道门）。取 8°（观测最大值）：
#     仍放过所有实测真环，同时把折返候选挡在门口。
SINGLE_VALUED_MAX_GAP_DEG = 8.0    # 实弧段在【原图几何极角】上的“断块”间隙上限（度）：超过 → 判折返/S形

# ---- 弧【单开口】硬约束：弧只能有一个开口，不能有多个开口 ----
# 除最大空档（=开口）外的【第二大空档】若仍超过此阈值，说明弧上有第二个明显断开 →
# 判定为“多开口”，该候选被拒绝（soft-gap：采样缝隙造成的小缝不算真断开）。
# 阈值取“角度 + 相对开口的比例”二者较宽者：既放过极小的采样缝隙，又严格拦截真正的第二开口。
#
# ★ 阈值来自【object_points 口径的实测分布】（同 tmp/diag_thresholds_object.py）：
#     真环（digit 0/6/8/9）第二空档：P50≈1.0°  P90≈1.4°  P99≈5.1°  max≈8.2°
#     开放弧候选（coverage∈[0.4,0.9)，digit 2/3/5）第二空档：P50≈16°
#   → 旧值 12° 低于“弧候选”的典型第二空档，拦不住多开口；而真环最大也只到 8.2°。
#     取 6°（≈真环 P99 再留一点余量）：真环照过，弧上的第二个真开口会被拦下。
MULTI_OPENING_MIN_DEG = 6.0         # 第二大空档的绝对角度下限（度）：低于它视为稀疏缝隙，不算第二开口
MULTI_OPENING_MAX_OF_OPENING = 0.5  # 第二大空档 / 最大开口 的比例上限：超过视为第二个真开口

# ---- Ellipse【形状约束：不能有明显突出】----
# 原理：把拟合椭圆的圆周按角度等分成若干箱，统计“哪些角度箱被【对象采样点】覆盖”。
#   真·椭圆（字符的一圈笔画）应几乎让每一箱都有点撑；若圆周上存在【连续一大段空箱】，
#   说明拟合椭圆的那一段没有被真实笔画覆盖 —— 别处存在明显的“不规则突出”（凸起把拟合
#   椭圆挤偏，导致相对方向的一段圆周落空）。这与 Line 的 Gap、Arc 的开口是同一套“空档”思想。
#   实测：正常椭圆（含小开口/噪声）最大连续空 ≈ 0°；有明显突出时可达 60°+，区分度很大。
# ★ 度量域（Detected Object）：用 object_points（椭圆轮廓上被笔画覆盖的采样点），
#   不用 RANSAC inlier（inlier 是拟合证据，密度决定“空档”大小，会量出 10~15° 的伪空档）。
# 判定阈值：圆周最大连续空角度 <= ELLIPSE_MAX_PROTRUSION_GAP_DEG 才算“无突出”。
#
# ★ 阈值来自【object_points 口径的实测分布】（同 tmp/diag_thresholds_object.py）：
#     真环（digit 0/6/8/9，coverage>=0.95 且 a/b<=3）圆周最大连续空箱：P90=5°  P95=10°  P99=18°
#     开放弧候选（coverage∈[0.4,0.9)）：P50≈45°  P90≈125°
#   → 旧值 30° 在两组分布之间（真环 max≈25°、弧候选 P50≈45°），区分度很差：既放过一部分
#     不规整的环，又拦不住开口较小的弧。取 10°（真环 P95；分箱粒度 5° 即 2 个空箱）：
#     真环几乎全过，开放的弧（圆周一大段没有笔画）被明确拒绝。
ELLIPSE_PROTRUSION_NBINS = 72              # 圆周角度分箱数（72 箱 = 每箱 5°）
ELLIPSE_MAX_PROTRUSION_GAP_DEG = 10.0      # 最大连续空角度上限（度）：超过视为有明显突出

# ---- Ellipse【filled】实心/空心判定（原始图像像素口径） ----
# 人类视觉判定“实心/空心”看的是【原图墨迹本身】：
#   · 实心：墨迹填满自己实际的外轮廓，内部没有被墨迹包围的可见孔洞；
#   · 空心：墨迹围出一个被包围的可见孔洞，或墨迹明显没有填满自己的外轮廓
#           （细缝把孔洞泄漏到外部时属于后者，由 solidity 兜底）。
#
# ★ 口径（严格）：不再使用拟合椭圆 (cx,cy,a,b,theta) 去划“内圈”采样区。
#   拟合椭圆只用于产生候选；实心/空心判定用候选的【实际笔画采样点 object_points】：
#     1) 用 object_points 的凸包作为“这个对象实际的外轮廓”（它由真实笔画点决定，
#        不是 RANSAC 拟合出来的 a/b/theta）；
#     2) 在该外轮廓内直接数原图二值像素：
#          · solidity = 被墨迹填满的像素数 / 外轮廓面积；
#          · 外轮廓内被墨迹包围的空白（可见孔洞）量面积与最大内切直径；
#          · 与 hull 边界相连的缺口不算孔洞；缺口大时由 solidity 下降兜底。
#   这样即使 RANSAC 拟合的中心/半轴有偏差，也不会改变实心/空心的判定结果。
ELLIPSE_FILLED_WINDOW_MARGIN = 2          # 局部窗口：object_points 包围盒向外扩的像素
ELLIPSE_FILLED_MIN_HOLE_AREA = 4          # “可见空白”最小像素面积（大对象的绝对下限）
ELLIPSE_FILLED_MIN_HOLE_DIAMETER = 3.0    # “可见空白”最小内切直径（像素；大对象的绝对下限）
# ★ 为什么孔洞下限必须【随对象尺寸缩小】：粗笔画小圈（digit 8 的下圈、digit 6 的下圈）
#   外轮廓只有 12~18px，圈内真实孔洞只有 1~2px；若一律用 4px² / 3px 的绝对下限，
#   这些【真正闭合的环】会被判成 filled=True（实心），于是"Detected Ellipse"不存在，
#   Fake arc filtering 无对象可比 → 整个环被当成 Arc（known_issues.md 18.11）。
#   新口径（尺寸自适应，向下放宽、向上不超过绝对下限）：
#     min_hole_area = max(1, min(ELLIPSE_FILLED_MIN_HOLE_AREA,
#                                round(REL_AREA × hull 面积)))
#     min_hole_dia  = max(1, min(ELLIPSE_FILLED_MIN_HOLE_DIAMETER,
#                                REL_DIAMETER × hull 短边))
#   大对象（digit 0 的环、hull 短边 >= 25px）行为与旧值完全一致；
#   小对象（hull 短边 12~18px）按比例降低下限，1~2px 的真实孔洞才算"可见"。
#   1px 栅格噪点孔（内切直径恒为 2.0px）在大对象上仍低于下限，不会被当成空心。
ELLIPSE_FILLED_HOLE_SCALE_ENABLED = True  # False → 退回旧的绝对下限（A/B、回归用）
ELLIPSE_FILLED_MIN_HOLE_REL_AREA = 0.005     # 孔洞面积 / 外轮廓面积 的比例下限
ELLIPSE_FILLED_MIN_HOLE_REL_DIAMETER = 0.12  # 孔洞内切直径 / 外轮廓短边 的比例下限
# solidity 下限：实测（本口径，MNIST 28x28）空心 digit_0 环候选
#   P50≈0.57、P90≈0.69、max≈0.79；合成实心/带尾实心候选 ≈0.95~1.00。
# 取 0.85 留出余量：实心块/带尾巴的实心块也能过，明显没填满外轮廓的环判空心。
# 注：digit 6/8/9 的候选池会混入“落在粗笔画内部”的局部椭圆（solidity 可接近 1），
#     那是候选本身不在可见外轮廓上的问题，不属于实心/空心判定放宽。
ELLIPSE_FILLED_MIN_SOLIDITY = 0.85

# ---- 弧开口方向判定的退化保护 ----
# 缺口跨度接近整圈（几乎全空）时，“缺口中心方向”失去几何意义，方向硬约束不应在无意义的角上
# “侥幸通过”。opening_deg 超过此上限视为退化候选，direction 硬约束直接判失败。
OPENING_DIR_MAX_VALID_DEG = 330.0   # 缺口跨度超过此值 → 开口方向无效（退化候选，方向约束判失败）

# position（探测区域）几何约束相关常量：
# 探测出的 Object（椭圆/弧）【实弧段】的几何轮廓必须落在 position 区域内，越界即判定失败。
# 【严格边界】：不再允许任何像素级容差，实弧轮廓一旦越出 position 边界即判失败。
POSITION_TOL_PX = 0.0            # 实弧轮廓允许越出 position 边界的最大像素数（0 = 不允许容差）
POSITION_CONTOUR_SAMPLES = 180   # 校验实弧轮廓时沿整圈采样的点数（越大越精确、越慢）
POSITION_CLOSED_OPENING_DEG = 5.0  # opening_deg 低于此值视为闭合环(Ellipse)，校验整条轮廓；
                                   # 高于此值视为 Arc，仅校验开口以外的实弧段。

# ---- 预处理 / 扶正 ----
# 扶正退化保护阈值：最大连通域面积太小 / 长宽比太接近 1（近方形，方向不可靠）时不旋转
DESKEW_MIN_AREA = 20          # 最大连通域像素数下限，低于则认为前景不足、不旋转
DESKEW_MIN_ASPECT = 1.15      # 主轴长宽比下限（max/min 半轴），低于认为接近圆形、方向不可靠、不旋转


# ================================================================
# ==============  line_detection.py：直线检测专属参数  ===========
# ================================================================
# 原文件里的 TOP_K / RANSAC_* 等名字统一加 LINE_ 前缀，避免与
# ellipse_common 的同名常量混淆（两者阈值不同，必须各自独立可调）。

# ---------- 输出 ----------
LINE_TOP_K = 15                # 最终返回条数上限 K（满足全部约束的候选中，取【可见长度】最长的前 K 条）
# 候选池大小：进入约束过滤之前的 RANSAC 候选数量。必须 >= LINE_TOP_K，且通常取更大值，
# 否则“过滤掉不满足约束的候选”后可能凑不够 K 条。最终 K 由 LINE_TOP_K / 调用方 top_k 决定。
#   保持一致（训练成本实测见本文件椭圆段的 RANSAC_CANDIDATE_POOL 注释：100 → 60 约省 27% 总耗时，
#   自身 label 平均匹配概率只降 0.005、可检出张数持平）。
LINE_RANSAC_CANDIDATE_POOL = 60

# ---------- 预处理：二值化 / 去 margin ----------
# 与 ellipse_common 共用上面已定义的 BINARY_THRESH / MARGIN_DROP_MIN_PTS / MARGIN_PAD，
# 不再重复定义（line_detection 会从本文件引入这三项）。

# ---------- RANSAC 拟合（算法内部参数） ----------
LINE_RANSAC_NUM_ITER = 500     # RANSAC 迭代次数
LINE_RANSAC_INLIER_THRESH = 1.0   # 内点判定阈值：点到直线距离（像素）小于它算内点
# 候选生成阶段的比例（宽松下限）：候选的内点占比达到该值才会被 RANSAC 收进候选池。
# 该值故意设得较低，保证候选池足够大；最终是否返回由下面的逐条【几何属性】约束
# （position / length / angle）严格决定。不再额外设“内点占比硬门槛”——
# 因为 Top-K 只按覆盖率 coverage_ratio 排序，额外设“内点占比硬门槛”是多余且会误杀
# （详见 detect_lines_topk）。
LINE_RANSAC_MIN_INLIER_RATIO = 0.02

# ---------- 有效直线的最小门槛 ----------
# 碎线过滤（★对象口径，取代旧的内点个数门 MIN_INLIERS_FOR_LINE = 22）：
#   · 旧门是 RANSAC 记账口径（“内点像素数 >= 22”），与 Object 的几何无关：笔画一细，
#     一条 15~20px 的真线只有十几个 ink 像素，就被当成碎片误杀（实测 13076 个候选里
#     有 30 个属于此类，其对象长度中位 17.1px —— 全是真线，不是碎片）。
#   · 新门是几何口径：直线对象【映射回原图后真实可见的线段长度】不足该值才算碎片。
#     实测：该门不会拒掉任何原先通过的真线（旧门放过的候选最短 11.3px）。
LINE_MIN_OBJECT_LENGTH_PX = 8.0

# ---------- 直线连续性（Gap）硬约束 ----------
# 直线【中间不能有任何断开】：把候选直线【映射回原图】后，取落在直线 ±ε 带内的真实
# 前景点（Detected Object = ε 带内的前景像素，不是 RANSAC inlier），沿主方向投影成弧长
# 坐标，每个像素覆盖 ±0.5px（半像素足迹），未被覆盖的弧段 = 断口（EC.path_gap_structure，
# 与椭圆/弧同一套“弧长空档”口径）。只有下面两个 Gap 判定都通过，候选才算连续的直线；
# 任一超限则整条候选被拒绝（计入 n_rejected_by_gap）。
# ★ 弧长口径（不是“相邻点投影差”）：后者会把 √2 的对角像素间距（1.41px）当成断口，
#   与分辨率相关；半像素足迹吸收这层量化误差后，与拟合直线共线的连续笔画 gap = 0。
# ★★ 阈值 = 0（严格“无断口”，2026-11-26 用户口径）★★
#   与拟合直线共线的连续笔画 gap 恒为 0（半像素足迹 + cell=0.5px 量化已吸收 8-连通栅格缝隙），
#   因此任何 > 0 的空档都是【真实断开】→ 该候选“不是一条直线”，必须在 Detection 阶段
#   直接剔除，不允许进入 Filtering / Set / Similarity 等后续步骤。
#   历史值是 3.0px / 0.15：允许短线中间断掉几像素，导致 digit_7_combined 在 label 2/7 上
#   把“跨过空白的两段墨迹”当成 line 送入下一步（有 gap 的 line）。已收紧为 0。
LINE_MAX_GAP_PX = 0.0        # 线段中间“空档”（弧长，像素）的上限：0 = 不允许任何断口
LINE_MAX_GAP_RATIO = 0.0     # 最大空档 / 直线跨度 的比例上限：0 = 不允许任何断口
# ★★ 2D 连通性（弧长口径的补丁，2026-11-28）★★
#   弧长 gap 只看【沿主方向的 1D 投影】：ε=1.5px 点带里若是几段【互不相连】的墨迹，
#   只要纵向投影相互重叠，1D 投影就量不出空档（实测 digit_4_combined 在 label 9 idx=2648：
#   rule#4 的横向 Line_2 穿过 9 的圈内空白，点带 = 左圈壁 + 右圈壁 + 右侧竖笔 3 段，
#   gap_px 仍 = 0 → 被当成一条连续直线，P(Set)=0.729 赢下该图）。
#   直线 = 一段连续笔画，因此【严格】要求 ε 点带只有一个 8-连通分量（不能靠“各段投影
#   都覆盖全程”蒙混过关 —— 两条平行笔画就满足那种宽松判据）。多一个孤立墨点也不算线：
#   它在 2D 上就是另一段墨迹，不属于这条直线。
# ε（Detected Object 的统一容差）：与 Ellipse / Arc 共用 REPROJECT_EPS_PX（1.5px），
# 不再单独用 LINE_RANSAC_INLIER_THRESH(1.0) 当“对象带宽”—— 后者只是拟合证据的判定阈值。
LINE_OBJECT_EPS_PX = REPROJECT_EPS_PX


# ================================================================
# ==============  line_detection.py：Fake Line Filtering  ========
# ================================================================
# Fake line filtering（fake_line_filtering）：同一个 Detected Object Set 里的三条 Line
# 如果两两相交、交点落在三条线段的端点上（= 闭合），把一块空白围在中间，而且三个顶点
# 都在弦外侧鼓出圆弧（= 内侧是平滑曲线），那它们就不是三条直线，而是【同一个闭合环
# （椭圆 / 弧）的三条弦】。
# 判据分三段（全部满足才剔除）：
#   ① 闭合：三角形每个顶点到对应线段两端的"未覆盖长度" <= JOIN_TOL（= 2ε）；
#   ② 内部真的有一块空白：三角形内切圆半径 >= INNER_MARGIN + MIN_CLEARANCE = 3.3px；
#      ★ 真 4 的三条线正是那三条粗笔画本身，笔画厚度把三角内部的空白"吃"到只剩亚像素
#        （rin <= 3.08px）→ 不命中；环的三条线是弦，圈内孔洞整块都是空白（rin 3.41~4.10px）。
#   ③ 内部是平滑曲线（没有锐角）：闭合环（椭圆 / 弧）被拆成三条弦时，弦在顶点处是尖角，
#      但环的墨迹在弦【外侧】鼓出一段圆弧 —— 也就是顶点外侧（越过顶点 >= CORNER_OUT_PX、
#      距离顶点 <= CORNER_RADIUS_PX 的区域）有墨迹。三条真正的直线在顶点处只是两条线段
#      相交的尖角，弦外几乎没有墨迹（最多半个笔宽）。因此：
#        · 三个顶点外侧都鼓出圆弧（没有一个是尖角）→ 内部是平滑曲线 → 更像 arc / ellipse
#          → 这三条线是同一个环的弦 → 剔除；
#        · 只要有一个顶点是尖角（外侧没有鼓出）→ 它就是真正的三条直线 → 保留。
#      ★ 这一条取代旧的"内部不是实心（墨迹占比 <= 5%）"判据：圆弧 vs 尖角的区别才是
#        "椭圆的三条弦"与"三条直线"的本质区别。
LINE_FAKE_FILTERING_ENABLED = True     # 总开关：False → constraint_filtering 不做该过滤（A/B 用）
LINE_FAKE_CLOSED_JOIN_TOL_PX = 3.0     # ① 顶点与线段端点的最大未覆盖长度（= 2×LINE_OBJECT_EPS_PX）
LINE_FAKE_CLOSED_MIN_JOIN_ANGLE_DEG = 15.0  # 两线夹角下限：再小就是近似平行/共点细缝，不成三角
LINE_FAKE_CLOSED_MIN_AREA_PX2 = 12.0   # 三角形面积下限（≈ 3px × 4px）
LINE_FAKE_CLOSED_INNER_MARGIN_PX = 3.0  # ② "内部空白"的口径：离三条边都 >= 3px（= 2ε）
LINE_FAKE_CLOSED_MIN_CLEARANCE_PX = 0.3  # ② 上述空白区还要再净空 0.3px（见上面实测）
LINE_FAKE_CLOSED_CORNER_RADIUS_PX = 6.0  # ③ 每个顶点向外搜索"圆弧鼓出"墨迹的半径 (px)
LINE_FAKE_CLOSED_CORNER_OUT_PX = 2.0     # ③ 墨迹必须越过顶点沿外角平分线 >= 该值才算"鼓出"
LINE_FAKE_CLOSED_CORNER_MIN_POINTS = 3   # ③ 每个顶点至少这么多"鼓出"墨迹点才算"平滑（无锐角）"
# ★ 本段常量只被 fake_line_filtering 使用；fake_arc_filtering（Arc Detection）与
#   overlapped_detected_object_filtering（Set 内视觉重复）各有自己的一套，互不引用。

# ================================================================
# ==============  arc_detection.py：Fake Arc Filtering  ==========
# ================================================================
# ★ 阈值：Arc 足迹中 >= 90% 落在 Detected Ellipse 内即剔除（要调节只改这一行）。
ARC_ELLIPSE_CONTAINMENT_RATIO = 0.90
# 总开关：False → detect_arcs_topk 不做该过滤（A/B 用）。
FAKE_ARC_FILTERING_ENABLED = True
# ★ 本段常量只被 fake_arc_filtering 使用；multi_rule_detection 的
#   overlapped_detected_object_filtering 有它自己的一套常量，互不引用。
ARC_ELLIPSE_CONTAINMENT_EPS = 1.0     # "落在 Ellipse 足迹内"的判据 = 像素集合成员关系 + 1px 栅格容差：
                                      #    Arc 的像素点必须落在 Ellipse 像素点的 1px 邻域内
                                      #    （曼哈顿/K-D 距离 <= 1px）。
                                      #    ★ 为什么是 1.0 而不是 0：Arc 与 Ellipse 虽出自同一批
                                      #    ink 像素，但 object_points = inliers + ε 合并 outliers，
                                      #    两条拟合各自合并到的离群点不同；再加上栅格量化（floor），
                                      #    同一条笔画上"偏离 1px"的像素在 0 容差下会被判成两个集合，
                                      #    导致真正闭合的环（digit 8 的上下圈）漏杀 → 整个环被当成
                                      #    Arc（known_issues.md 18.11：digit_3_combined 把 8 判成 3）。
                                      #    ★ 为什么不能再大：>=2px 已经够到旁边【另一条】平行笔画
                                      #    （digit 3 上下两道弧间距常只有 2~3px），会把"另一条笔画"
                                      #    算进包含率，误杀真开环弧。1px = 栅格量化误差本身，
                                      #    2.5px 只作诊断对照（A/B）。
ARC_ELLIPSE_CONTAINMENT_MIN_UNIQUE = 5  # Arc 侧唯一像素数下限：低于它不做判定（退化 → 0.0）
