# image_recognition/settings.py
# ================================================================
# 图像识别（多规则探测 / 概念匹配 / 分类 / VIC 主程序）的【全部可调参数】。
#
# 本文件是 image_recognition 包唯一需要修改参数的地方：
#   · Multi Rule Detection 参数        —— multi_rule_detection.py
#   · Concept Matching 参数             —— concept_matching.py
#   · Classification 结果键名           —— classification.py
#   · VIC 主程序运行参数 / 默认路径      —— vic_main.py
#
# 各模块只从这里 import 参数，因此只需改本文件。
# 说明：解析用的私有键名 / 正则 / schema 表（如 _POSITION_KEY、OBJECT_PROPERTIES、
#       KNOWN_OBJECTS 等）不是“可设置参数”，仍保留在各自模块中。
# ================================================================

# ================================================================
# ======  multi_rule_detection.py：多规则 / 单规则探测参数  =======
# ================================================================
# ================================================================
# ==================  可调参数  ==================================
# ================================================================
# 【不读任何文件】：Digit JSON 与 basic_concepts.json 都由 vic_main.py 读取后以数据传入，
# 本模块只接收 digit_node（定义列表）与 basic_props（properties 字典）。
DIGIT_KEY = "multi-rule"          # 顶层键：所有 Digit JSON 统一用 "multi-rule"（不带数字）

# ---------- Top-K 参数（集中放顶部，方便调整） ----------
# (0) 候选池大小：传给三个检测程序作为候选生成上限（RANSAC 取多少个候选进入约束过滤）。
#     必须足够大，保证“过滤掉不满足约束的候选后”仍能凑够最终返回条数 TOP_K。
#     本值同时作为三个检测程序 top_k 传入；检测程序内部另有各自的 RANSAC_CANDIDATE_POOL
#     下限（已统一为 60，见 geometric_shape_detection/settings.py），二者对齐后
#     候选池才真正生效。
#     ★ 训练成本（实测 tests/ab_pool60.py）：RANSAC 之后的配准 / 覆盖 / 开口 / 突出判定是主要开销，
#       候选池 100 → 60 总耗时 -27.4%，自身 label 平均匹配概率 0.7649 → 0.7598（-0.005），
#       可检出张数持平（77/80），label-7 上 digit_5 rule 的误匹配反而减少。
CANDIDATE_POOL = 60


# (1) Detected Object Set 数 K 本体。
#     【术语（必须先分清）】
#       · Detected Object     —— 一条 rule 的 objects 里【某一个 object 条目】检出的【一个】对象；
#                                它的本体 = object_points（拟合几何 ±ε 带内的真实前景像素）。
#       · Detected Object Set —— 同一个 rule 的【全部 object】在同一个 rank 下各取一个
#                                Detected Object 组成的组合；Set 内 Detected Object 的
#                                【数量由规则决定】（= 该 definition 的 objects 数量，不是 K）。
#       · K                   —— Set 的【个数】：每个 object 各取第 i 名候选拼成 Set#i
#                                （i = 0..K-1）。K 不是“每条 Single Rule 的 Object 数”。
#     本值同时被 detect_object_by_properties 用来截断每个 Object 的
#     candidate_pool（见下方单条 Object 的 Top-K）。Line / Ellipse / Arc 共用该值。
#     ★ 训练成本：K 是 Set 组合数与后续相似度打分的乘数（K^2 级），40 → 20 把这一层减半；
#       由于候选池按 coverage_ratio 降序，前 20 名已覆盖真实对象（实测 best 全部落在前 20）。
TOP_K = 20

# ---------- 第二步 Visual Similarity Measurement 参数 ----------
# 覆盖判定半径（像素）：原图前景点在该半径内有【对象点】视为被覆盖。
# ★ 【用户口径（2026-11-27 确认，唯一权威）】Visual Similarity 的分子 =
#     Detected Object Set 里【所有 Object 的像素点】的并集 —— 每个 Object 的像素点就是它的
#     object_points = inliers + 按覆盖系数 Epsilon 纳入进来的 outliers，与 Detected Object 的
#     计算方法完全一致（换句话说：分母之外不该再出现任何 ε）；
#   分母 = 【原图像】的前景像素点（prep["pts_all"]）；相除即 Probability ∈[0,1]。
#   ⇒ 于是本参数必须是 0.0 —— 分子已经含 ε，覆盖判定里再加一次半径就是把 ε 计两遍。
# ★ 必须是 0.0：object_points 本身就是【距拟合几何 <= EC.REPROJECT_EPS_PX(1.5px) 的真实前景
#   像素】（Line / Ellipse / Arc 同一口径，见各 detector 的 object_points 说明）。再拿 1.2px
#   去膨胀这批点，等于把 ε 计两次：被判定为"覆盖"的实际条件是
#       ink 距物体几何 <= 1.5 + 1.2 = 2.7px，
#   于是【松拟合】也能拿到 1.0 —— 典型翻车（Image 1048，seed=0）：
#     · digit_4 用 3 条长弦切过 Digit 9 的空心环：125/125 = 1.000（按对象足迹只有 104/125 = 0.832）
#     · digit_9 的真·椭圆 + 竖线：123/125 = 0.984（按对象足迹 109/125 = 0.872）
#   → log 里"digit_4 的 Visual 比 digit_9 还高"，与可视化效果相反（用户报的 bug）。
#   置 0 后 Visual = |ink ∩ 各对象 ε 带足迹的并集| / |ink|，与"对象在图上覆盖了多少真实前景点"
#   这一口径严格一致（eps 只由 object_points 自身的构造提供，不再重复膨胀）。
#   ★ 实测（Image 1048 = Digit 9，修复后）：digit_9 = 0.896 > digit_7 = 0.880 > digit_4 = 0.872，
#     分类随之变成 digit_9（CM 0.8923 > digit_4 0.8585），与可视化一致。
SIM_COVER_EPS = 0.0

# ---------- Overlapped Object Detection & Filtering（全流程唯一的重复判据） ----------
# 【判据只有一个】两个 object 的【检测对象足迹】：
#     contain(A→B) = |A∩B| / |B|          （A 把 B 包住了多少）
#     contain(B→A) = |A∩B| / |A|
#     ratio = max(contain(A→B), contain(B→A)) = |A∩B| / min(|A|, |B|)
#   ratio >= SHAPE_OVERLAP_RATIO(θ=0.80) → 判为重复复现，该 Set 被过滤。
#   ★ 用户口径（2026-11-27）：任意一个 shape 对另一个 shape 的包含程度超过【对方】的 80%
#     即判 Duplicate；上式取两个方向的最大值，正好等价于“较小的一侧被另一侧包住 ≥ 80%”。
# 「检测对象」= 该 object 在该 rank 的 object_points（Detected Object 在图上采样到的点），
#   ★ 一律不用 RANSAC inlier（inlier 只是拟合证据，长度 / 端点都会系统性偏短）。
# 足迹（Detected Object Footprint）的定义：把 object_points 按 SHAPE_OVERLAP_EPS 膨胀后，它在图上
#   “占住的笔画区域”，重合比例按上式在足迹面积上计算。
# ★ 执行位置只有一个：Constraint Filtering（constraint_filtering 的 ⓪ Overlapped Objects Removal）。
#   2026-11-27 起 Rejection Function 不再做 Visual Duplication —— 两处原本调用的是同一个函数、
#   同一组参数，而 Rejection 先跑，Constraint Filtering 那一遍恒为空（纯重复计算），已合并。
#   reason 统一为 "overlapped-objects:<name_i>&<name_j>=<ratio>;..."。
# ★ 历史上这里还有一套 50% 的点覆盖率判据（VISUAL_OVERLAP_EPS=2.0 / RATIO=0.5）；
#   它既不是“检测对象足迹”口径，阈值也与 θ 不一致 → 已删除，仅保留同名兼容别名。
# ★ 阈值沿革：0.70（2026-11-26 前）→ 0.50（2026-11-26 用户指定）→ 0.80（2026-11-27 用户指定，
#   判据改为“任一方向包含率 ≥ 80%”，与假弧过滤的 80% 口径一致）。0.50 的实测代价见
#   known_issues.md 16.1：正确样本里 digit 2 max=0.683 / digit 6 max=0.689 也会被判重复；
#   0.80 正是为放行这批“同一块墨迹被不同尺度拟合”的 Set。
#   0.85（2026-11-29 用户指定）：进一步放行 0.80~0.85 的边界 Set，用于评估是否能提升
#   rule 1（Arc_1 + bottom downward_opening Arc_2）的检测成功率。
#   0.80（2026-11-29 用户指定，恢复原样）：撤销上面的 0.85，回到 0.80。
SHAPE_OVERLAP_EPS = 2.5      # 足迹膨胀半径（像素）：object_points → “这条笔画被它占住的区域”
SHAPE_OVERLAP_RATIO = 0.80   # 任一方向包含率阈值 θ：max(|A∩B|/|A|, |A∩B|/|B|) >= 即过滤该 Set

# 旧名兼容（旧诊断脚本仍会读）：Rejection / Constraint Filtering 现已统一为同一口径、同一阈值。
VISUAL_OVERLAP_EPS = SHAPE_OVERLAP_EPS
VISUAL_OVERLAP_RATIO = SHAPE_OVERLAP_RATIO
# 足迹的“可度量下限”：一侧的唯一像素数少于该值时，它的“形状”没有意义（例如退化成一个点），
# 此时不做重合判定（ratio=0）。理由：真实 object_points 是 720 点等参数采样，唯一像素通常
# 有 60~120 个；唯一像素 < 5 的只能是退化检出，它该由 AND / no-position 等上游约束处理，
# 不能因为“一个点落在别人身上”就判重复复现。
SHAPE_OVERLAP_MIN_UNIQUE = 5

# ---------- Constraint Filtering（relations）参数 ----------
# ★ 统一口径：几何 relation（above / onLeft / inMiddle / inBetween）一律【只度量检测对象
#   object_points】（RANSAC inlier 不参与）；no_warping_rules 是零参数相似度标记，不参与几何判定。
#   above / onLeft 比较【两个完整矩形】的边界（不再比较中心）：
#     · above(obj_1, obj_2)  ：y 轴，obj_1 的最低点不低于 obj_2 的最高点（允许 ε 重叠）
#                              → y_lo(obj_1) - y_hi(obj_2) >= -ε；
#     · onLeft(obj_1, obj_2) ：x 轴，obj_1 的最右点不越过 obj_2 的最左点（允许 ε 重叠）
#                              → x_lo(obj_2) - x_hi(obj_1) >= -ε；
#     · inMiddle(obj_1, obj_2)：obj_1 的完整区间落入 obj_2 的居中带 —— 只判 obj_2 的
#       【主轴】（x / y 里跨度更长的那条；两轴等长时两轴任一），默认居中带
#       [0.25, 0.75] × obj_2 在该轴的跨度（IN_MIDDLE_FRACTION = 0.5），
#       不额外放宽 ε；JSON "middle" 可调带宽、"axis" 可强制单轴；
#     · inBetween(obj_1, obj_2, obj_3)：x / y 任一轴上，两个参照对象必须在该轴上分离
#       （或相切），obj_1 的完整区间落在两者相对的边界之间，两端各允许 ε 重叠；
#       没有“居中带”概念，也不使用 middle。
# relations 谓词的【默认容错系数 ε】（epsilon = 0.12，即 12%）：
#   · above / onLeft / inBetween：归一化坐标（0~1，相对 crop 尺寸）上的边界重叠容差；
#   · inMiddle：不使用 ε（严格按 [0.25, 0.75] × obj_2 跨度判定）。
# 每条 relation 仍可用 JSON 的 "eps" 覆盖该条谓词的容差（inMiddle 除外）。
RELATIONS_EPS = 0.12

# inMiddle 的【默认居中带】（可由 JSON relations 的 "middle" 覆盖）：
#   · 语义（basic_concept_defintions.txt）：
#       inMiddle = obj_1 的完整区间落入 obj_2 的居中带；
#     ★ 默认居中带是参照跨度的 [0.25, 0.75]（即中间 50%，middle = 0.5）；
#     不再使用额外的 eps 容差。
#   · ★ 比较轴：inMiddle 缺省只判 obj_2 的【主轴】（x / y 里跨度更长的那条，
#     与定义原文 “the axis is obj_2's main axis by default (the longer of x / y)” 一致）；
#     两轴跨度完全相等（正方形 / 退化点）→ 无法分主次，两轴任一满足即通过。
#   · middle = 居中带的【宽度】占参照跨度的比例（0.5 = [0.25, 0.75]；
#     0.7 = 中间 70%；1.0 = 整块跨度）；JSON relation 里可用 "middle"（也接受
#     middle_fraction / middle_ratio / middle_percent）；> 1 视为百分数（70 → 70%）；
#   · axis（仅 inMiddle）= 可选用 "x" / "y" 强制只判该轴（缺省 / "auto" = obj_2 主轴）；
#   · 判定：obj_1 在该轴上的【完整区间】必须整个落在带内（不是只比中心）。
IN_MIDDLE_FRACTION = 0.5

# 是否打印运行日志（各定义跳过 Similarity Detection 等）。
#   False → 静默运行，不打印任何输出（默认）；True → 打印详细日志。
VERBOSE = False

# Fake arc filtering 的 Ellipse 兜底开关（多 rule 探测层）。
#   True  → rule 没声明 Ellipse 时用 Ellipse 概念本身兜底；
#   False → 只看 rule 声明（旧行为，A/B 用）。
ARC_PRIORITY_ELLIPSE_CONCEPT_ENABLED = True


# ================================================================
# ====  concept_matching.py：Similarity Function 超参数  =========
# ================================================================
# ================================================================
# ==========  Similarity Function 的超参数（要调就改这里）  ======
# ================================================================
# Visual / Rule 的混合系数 α（默认 0.8 = Visual 占 4/5、Rule 占 1/5）：
#   similarity = α·visual + (1 - α)·rule_similarity
# 想手动调整改这里；也可以按调用覆盖：matching_function(..., alpha=0.7)。
CM_ALPHA = 0.8
# Object Similarity（Super Gaussian）的尺度：σ = span / CM_SIGMA_PER_RANGE
# 默认 3.0（比原来的 4.0 更宽：σ = span/3，区间半宽 = 1.5σ），
# 让中心附近的高相似度区域更宽、靠近两端时下降更缓。
CM_SIGMA_PER_RANGE = 3.0
# Super Gaussian 的阶数 n（形状 exp(-(|d|/σ)^n)）：
#   n = 2 → 普通高斯（顶部较尖、尾部平滑）；
#   n = 3 → 略平顶 + 较缓肩部（默认：比 n=4 更“不急不缓”）；
#   n = 4 → 更明显的平顶 + 陡肩。
CM_SUPER_GAUSSIAN_ORDER = 3.0
# Object Similarity 的下限（区间端点 / 区间外）= 0.1：
#   端点不再归一到 0，而是 floor；配合上面的 σ/n 形成“宽一点、两端缓降”的曲线。
#   注意：未检出的 Object 仍记 0.0（缺证据），不受这个 floor 影响。
CM_MIN_SIMILARITY = 0.1
# 说明：本模块【不做阈值判定】—— Step 2 最终返回的就是概率（取 Top-K 最大值），
# 不做 "是否匹配" 的布尔结论；是否需要阈值由调用方自行决定。


# ================================================================
# ==============  classification.py：结果键名  ===================
# ================================================================
# ================================================================
# ==================  可手动修改的参数（放最上边）  ==============
# ================================================================
# 结果里“类别名”可能用到的键名（按优先顺序；第一个有值的就是类别名）。
CLASS_NAME_KEYS = ("class", "name", "json", "label")
# 结果里“概率”可能用到的键名（按优先顺序）：CM 的 matching_probability
# （= Multi Rule Probability = Image ↔ Digit 的匹配概率）。
PROBABILITY_KEYS = ("matching_probability",)


# ================================================================
# ==============  vic_main.py：VIC 主程序运行参数  ===============
# ================================================================
# 输入 JSON 列表（每个 JSON 独立跑一遍；相对路径按项目根解析）。
# 只测单个 JSON 时改成 list 里只留一个路径即可。
DEFAULT_INPUT_JSON = ["knowledge_base/complex_concepts_combined/digit_1_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_2_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_3_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_4_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_5_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_6_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_7_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_8_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_9_combined.json",
                      "knowledge_base/complex_concepts_combined/digit_0_combined.json"]

# DEFAULT_INPUT_JSON = ["knowledge_base/complex_concepts_standard/digit_1_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_2_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_3_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_4_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_5_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_6_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_7_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_8_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_9_standard.json",
#                       "knowledge_base/complex_concepts_standard/digit_0_standard.json"]

# 并行进程数（worker 数）：
#   · None   = 自动（可用 CPU 数，且不会超过任务数）；
#   · 正整数 = 固定使用该数量的进程（例如 N_WORKERS = 8）；
#   · 其它值（0 / 负数 / 非整数）= 直接报错。
# 优先级：VICConfig(n_workers=...) 显式传入的值 > 本参数 > 自动。
N_WORKERS = None

# basic_concepts.json 的相对路径（唯一读取点：vic_main.load_basic_props）。
BASIC_CONCEPTS_JSON = "knowledge_base/basic/basic_concepts.json"
# MNIST npz 的相对路径（相对路径按项目根解析）。
MNIST_NPZ = "large_files/mnist.npz"

# VICConfig 各字段的默认值（= 生产配置）：
VIC_DEFAULT_IDS = None              # None = 按 label/n_sample 抽样；int/list = 只跑指定 Image id
VIC_DEFAULT_LABEL = None            # None = 所有标签；0~9 = 只测该标签
VIC_DEFAULT_N_SAMPLE = -1           # -1 / None = 全部；>0 = 随机抽取该数量
VIC_DEFAULT_SEED = None             # 整数 = 可复现；None = 每次随机
VIC_DEFAULT_VERBOSE = False         # 是否打印每个 JSON / 每个样本的日志
VIC_PROGRESS_EVERY = 100            # 每 N 张 Images 打印一行进度；None/0 = 不打印
VIC_PARALLEL = True                 # 是否多进程并行（on_sample 回调时自动串行）
VIC_DEFAULT_N_WORKERS = None        # None = 用上面的 N_WORKERS / 自动
VIC_DEFAULT_CHUNK_SIZE = None       # None = 自动；>0 = 固定每个 worker 的批大小
RESULTS_JSON = "tmp/VIC_classification_results.json"   # 最终结果输出路径
