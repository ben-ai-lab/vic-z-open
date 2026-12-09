# multi_rule_detection.py
# 通用 Digit Recognition【识别库，不单独运行、无 __main__】。
#
# 【严格的数据流（不可打乱）】：
#   vic_main.py ──读取 JSON 文件──> Digit Recognition（本模块）──传入参数──> geometric_shape_detection 下的 Detection 程序
#   · JSON 文件的读取【只在 vic_main.py 里发生】；
#   · 本模块【不读取任何 JSON / 文件】——只接收上游（vic_main.py）已解析好的数据：
#       - digit_node : Digit JSON 的顶层 list（各候选定义），已解析；
#       - basic_props: basic_concepts.json 的 properties 字典，已解析（提供各 property 的 default）。
#   · 本模块把配置组装成参数后，再【传参】调用 line/ellipse/arc_detection（它们同样不读文件）。
#   识别哪个数字完全由传入的 digit_node 决定（digit_3 / digit_7 / digit_9 ...），本模块与具体数字无关。
# 统一由 image_recognition/vic_main.py（VIC 主程序）调用；调试 / 性能测试不另写流水线，
# 只在 tests/test_vic.py 里构造一份 VICConfig 传给 vic_main.main(config)。
#
# ========================================================================
# Digit Recognition 分两步走：
#   术语：
#     · Object（首字母大写）= 被检测的对象，此处即 Line（直线）。
#     · Property（首字母小写/其它）= 约束条件，分两类：
#         (1) position —— **检测区域限制**（Detection Region）：只决定"在图像哪个区域内找"，
#             是搜索范围，不是 Object 本身的性质。
#         (2) length / angle、以及 sub description 里的 top / horizontal / right_side /
#             long / vertical 等 —— **Object 的 Properties（限制条件）**：
#             描述 Object（Line）本身应具备的性质。只有满足这些 Properties 的 Line
#             （Object）才能够被检测出来。
#       —— Property 都不是 Object，是 Object Detection Function 时对 Line 的约束。
#   层级关系（重要，务必与以下语义一致，函数命名与之一一对应）：
#     函数命名：Object Detection Function / Single Rule Detection Function /
#               Similarity Detection Function / Multi Rule Detection Function。
#     · Multi Rule Detection Function（multi_rule_detection_function）：
#         处理 digit 下的子项（digit[0], digit[1], ...）。子项之间是【逻辑或(OR)】：
#         每一个子项【都要处理】（不短路）；逐个交给 Single Rule Detection Function；
#         【只做 OR 收集】——比较各定义返回的 Probability，取最大者返回。
#         本层【不直接调用 Similarity Detection Function】（那是 Single Rule Detection 的内部职责）。
#     · Single Rule Detection Function（single_rule_detection_function）：
#         处理【一个 digit 子项 = 一条 single rule】的 objects（JSON 中 objects 下的每个子项，实际含义即一个 Object）。
#         每个 object 对应【一个 Object 的名字】
#         （键名 = "Line" / "Ellipse" / "Arc"，值 = 该 Object 的 Properties）。
#         这些 object 之间是【逻辑与(AND)】：只要【任一】object 的 Object Detection
#         Function 没检测出 Object（Top-K 为空 / False），本 Single Rule Detection 整体失败，Probability=0.0。
#         全部成功并通过 Rejection Function 后 → rank-wise 组合出 K 个 Detected Object Set，并【内聚】
#         调用 Similarity Detection Function，取 K 个 Probability 的最大值作为本定义的唯一 Probability。
#     · Object Detection Function（detect_object_by_properties → object_detection）：
#         【本层只做"传参 + 收结果"，自己不做检测、不做判定】。对【单个 object】：
#         把该 Object 的【全部 Properties】原样传入 geometric_shape_detection/ 下的对应检测程序
#         （line_detection / ellipse_detection / arc_detection），
#         由检测程序【自己】把 Properties 当作【硬约束】逐候选判定：满足全部硬约束才保留，
#         任一不满足即丢弃；判定/约束执行都发生在检测程序内部，不在本层。
#         本层只【接收检测程序返回的结果】并向上抛给 Single Rule Detection Function。
#         返回值含 Candidate Pool（检测程序通过全部硬约束、按 coverage_ratio 降序的候选池，
#         不是最终 Top-K）。三个检测程序统一只按 coverage_ratio 排序，不再使用
#         visible_pixels / n_object_points；
#         Set-level（所有 object 合并 vs 原图前景）覆盖由 Single Rule Detection 内的
#         rerank_steps_by_set_coverage（候选重排）和 visual_similarity_measurement
#         （最终概率）负责。
#     · Rejection Function（rejection_function）：
#         位于 Object Detection Function 之后、Similarity Detection Function 之前（Single Rule Detection 内部）。
#         对 rank-wise 组合出的 K 个 Detected Object Set 【逐个在其内部】做否决判定（Set 之间独立）：
#           AND 否决：该 Set 内任一 object 在该 rank 无检出（无候选 / detected=False）→ 拒掉该 Set。
#         ★ 只做“有没有检出”这一件事。原来的 Visual Duplication（足迹重合）判定已【合并】到
#           Constraint Filtering 的 ⓪ Overlapped Objects Removal（同一口径只保留一处），
#           不在这里重复执行。
#         只有存活（accepted）的 Set 才进入 Constraint Filtering / Similarity Detection。
#     · Visual Similarity Measurement（visual_similarity_measurement）：
#         属于 Single Rule Detection Function 内部。输入【单个 Detected Object Set】，
#         先做 Set 归属判定 is_inlier_set（不是 Inlier → Probability=0.0，不算覆盖），
#         是 Inlier → 用该 Set 点集与【原始图像前景点】(pts_all) 比较，
#         算 Probability = 被对象点集覆盖的原图前景点比例（只做 Visual，不含任何加权项）。
#     · Constraint Filtering（constraint_filtering）：位于 Geometric Shape Detection 之后、
#         Visual Similarity Measurement 之前，做两件硬约束过滤（顺序：先重叠，后位置）：
#         ⓪ Overlapped Objects Removal：Set 内任意两个 object 的【检测对象足迹】，
#            任一方向包含率 = |A∩B| / |对方足迹|，取两者最大（= |A∩B| / min(|A|,|B|)）
#            >= SHAPE_OVERLAP_RATIO(θ=0.80) → 该 Set 被过滤
#            （没有配置 relations 也要判；全流程唯一一处重复判定）；
#         ① relations：该定义 relations 里的每条 predicate（inMiddle / inBetween / above /
#            onLeft）都必须满足，任一不满足 → 该 Detected Object Set 被过滤掉。
#            no_warping_rules() 是零参数标记，永远通过（只切换 CM 的相似度公式）。
#            几何谓词一律只度量【检测对象 object_points】：
#              · above / onLeft：比较【两个完整矩形】的边界，不再比较中心：
#                above 要求 y_lo(obj_1) - y_hi(obj_2) >= -ε；
#                onLeft 要求 x_lo(obj_2) - x_hi(obj_1) >= -ε；
#                ε 是允许的边界重叠量（默认 0.12，即 12% 归一化图像尺寸）；
#              · inMiddle：obj_1 的完整区间落入 obj_2 的居中带 —— 只判 obj_2 的【主轴】
#                （跨度更长的那条轴；两轴等长时两轴任一），默认居中带 [0.25, 0.75] ×
#                obj_2 在该轴的跨度（IN_MIDDLE_FRACTION = 0.5），不再额外放宽 ε；
#                JSON "middle" 可调带宽，"axis" 可强制单轴；
#              · inBetween：在 x / y 任一轴上，两个参照对象必须在该轴上分离（或相切），
#                obj_1 的完整区间落在两个参照对象的相对边界之间，两端各允许 ε 重叠；
#                没有“居中带”概念，也不使用 middle。
#     · Concept Matching（matching_function，见 concept_matching.py）：
#         位于 Multi Rule Detection 之后。CM 只有【一个】对外函数 matching_function：
#           入参 ① multi_rule       = JSON 里的一个 multi-rule（= 一个 Digit，多条并列 single rule）；
#           入参 ② rule_object_sets = 每条 single rule 各自探测出的 Detected Object Sets
#                                     （与 multi_rule 的 rule 同序、等长，绝不交叉借用）。
#         概率层级（由小到大，顺序不可颠倒）：
#           Set ↔ 产生它的 single rule        → P(Set)（匹配算法本身待补，当前占位）；
#           P(rule) = 该条 rule 的 P(Set) 取最大 → Single Rule Matching Probability；
#           matching_probability = 各条 P(rule) 取最大 → Multi Rule Probability。
#         因为 Multi Rule ↔ Digit 一一对应，这个最大值就是【Image ↔ Digit 的匹配概率】。
#     · 本模块的两个概率（属于两个程序，名字不同、不可混用）：
#         · visual_similarity_probability —— Digit Recognition 自己的概率
#           （= 选中定义的 Visual Similarity 覆盖率，各定义取最大）；
#         · matching_probability          —— CM 的匹配概率（Image ↔ Digit，分类用它）。
#     · Classification（classification_function，见 classification.py）：同一个 image 用不同
#         multi-rule（不同类别）各跑一遍后，把各 multi-rule 的 matching_probability 收在一起
#         取最大 → 分类结果。本模块不调用它，由 vic_main.py 在汇总各 JSON 时调用。

#     · Object Detection Function 与 Visual Similarity Measurement 都只作用在"定义的各 object"上，
#       与 digit 下的子项【没有直接关系】：digit 子项只负责 OR 的候选切换。
#   两步流程（对每个定义内部执行；都在 Single Rule Detection Function 内部完成）：
#   第一步 Object Detection Function + Rejection Function —— 作用在每个 object 上：
#     · 按 JSON 中 objects 的【原始顺序】逐个做 Object 检测，得【完全满足全部约束的候选池】；
#     · 全部 object 检测完成后先 rank-wise 组合 K 个 Detected Object Set，再进 Rejection Function 做【逐 Set】否决：
#       AND 否决（该 Set 内任一 object 在该 rank 未检出）；重复复现判定已合并到 Constraint Filtering 的 ⓪；
#     · object 之间是 AND：K 个 Set 全部被拒 → 该定义失败（Probability=0.0）。
#   第二步 Visual Similarity Measurement（CM 在下一层统一做）：
#     · 进入条件：Rejection 后仍有存活的 Detected Object Set；
#     · rank-wise 组合 K 个 Detected Object Set（在 Rejection 之前就无条件产出）：
#         Set#i = { 每个 object 的 Top-K[i] 候选 } 的 object_points【直接拼接】（i = 0..K-1，不去重）；
#     · 先做 Constraint Filtering（relations 硬约束过滤），再对存活的 Set（≤ K 个）各调
#       visual_similarity_measurement 得各自的 Probability（只做 Visual 覆盖，不含加权项），
#       取【最大】作为本 Single Rule 的 visual_similarity_probability；
#       —— 这一步【不调用 CM】。CM（Concept Matching）属于上一层：
#          它需要整个 multi-rule（全部并列 single rule）的探测结果才能算出
#          Image ↔ Digit 的匹配概率，因此在 Multi Rule Detection 层统一调用一次。
#     · 已去掉阈值判断：只返回 Probability（不再与 Theta 比较、不再输出 True/False）。
#   定义之间 OR（Multi Rule Detection Function）：
#     · 依次对每个定义跑完上述流程（不短路，全部尝试）；
#     · 每个定义只得到自己的 Detected Object Set（与它自己的 Single Rule 严格一一对应）；
#     · 再把【multi-rule + 全部定义的探测结果】一次性交给 matching_function：
#       第 i 条 rule 只与第 i 项 Set 配对（一对一），得到逐条 Single Rule 的匹配概率
#       + 最大值（= 本 Digit 的 matching_probability）；
#     · 返回【本程序概率最大】（Visual Similarity）的那个定义结果，同时带回上述 CM 结果
#       （classification 由 vic_main.py 用 matching_probability 做）。
# ========================================================================
#
# 第一步处理流程（各部分完全独立，各用各自的配置）：
#   1) 接收上游传入的 digit_node（已解析的定义列表，本模块不读文件），遍历其 objects
#      （objects 下的每个子项实际含义是一个 object：Line / Arc / Ellipse）
#   2) 用 line_detection.prepare_image 预处理图像（扶正 → 去 margin → 取前景点）
#   3) 把 "Line" 配置映射成 line detection 的约束，分两类：
#        · position -> 检测区域限制（Detection Region，非 Object 性质）：只在图像该区域内搜索
#                    （图形的区域，归一化坐标 [lo,hi]）
#        · length -> Object（Line）的 Property：直线在 position 范围内的最小/最大长度（比例区间 [min,max]）
#        · angle  -> Object（Line）的 Property：直线在 position 范围内的角度范围（度 [lo,hi]）
#   4) 在“检测区域(position)”内、按“Object Properties(长度 + 角度)”探测满足条件的 Line → 返回 Top-K
#
# 坐标系约定：
#   · JSON 使用“常识坐标系”：y 向上（1.0 = 上边缘），position 的 y 区间 [0.5,1.0] 表示上半区。
#   · line_detection 使用“图像坐标”：y 向下、原点左上。
#   因此 position 的 y 轴区间需要翻转（y_img = 1 - v）后再交给 line detection；
#   x 轴方向一致，不翻转。
import os
import re
import sys
import numpy as np

# 标准包内绝对导入：geometric_shape_detection 是一个 Python 包（含 __init__.py），
# 只要【仓库根目录】在 sys.path 上（即以仓库根为工作目录、或用 pip install -e . 安装、
# 或用 `python -m image_recognition.vic_main` 运行）即可正确解析。
# 但若【直接运行本文件】（python multi_rule_detection.py）或从其它目录 import，仓库根不在
# sys.path 上，会报 ModuleNotFoundError。下面这段“直接运行引导”把【仓库根目录】插入
# sys.path 头部，从而与本包其它模块的绝对导入保持一致（仅在缺失时插入，正常运行时等价 no-op）。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from geometric_shape_detection import line_detection as LD
from geometric_shape_detection import ellipse_detection as ED
from geometric_shape_detection import arc_detection as AD
from geometric_shape_detection import ellipse_common as EC
from image_recognition.concept_matching import matching_function

# ================================================================
# ==========  可调参数统一定义在 settings.py（此处仅引入）  ========
# ================================================================
# 多规则 / 单规则探测的全部可调参数集中在 image_recognition/settings.py
# 的 “multi_rule_detection.py” 段。这里 import 进本模块命名空间，保持
# 模块内旧引用与调用方（含运行时修改 DR.XXX 的脚本）完全兼容。
import image_recognition.recognition_settings as _settings

DIGIT_KEY = _settings.DIGIT_KEY
CANDIDATE_POOL = _settings.CANDIDATE_POOL
TOP_K = _settings.TOP_K
SIM_COVER_EPS = _settings.SIM_COVER_EPS
SHAPE_OVERLAP_EPS = _settings.SHAPE_OVERLAP_EPS
SHAPE_OVERLAP_RATIO = _settings.SHAPE_OVERLAP_RATIO
VISUAL_OVERLAP_EPS = _settings.VISUAL_OVERLAP_EPS
VISUAL_OVERLAP_RATIO = _settings.VISUAL_OVERLAP_RATIO
SHAPE_OVERLAP_MIN_UNIQUE = _settings.SHAPE_OVERLAP_MIN_UNIQUE
RELATIONS_EPS = _settings.RELATIONS_EPS
IN_MIDDLE_FRACTION = _settings.IN_MIDDLE_FRACTION
VERBOSE = _settings.VERBOSE

# object 的 "Line" 块里可用的键（本 JSON 版本）：
#   position -> 探测区域（图形区域，归一化坐标 [lo,hi]）
#               —— 与 basic_concepts.json 的 objects.Line = ["position","length","angle"] 对齐。
#   length   -> 直线在 position 范围内的最小/最大长度（比例区间 [min,max]）
#   angle    -> 直线在 position 范围内的角度范围（度 [lo,hi]）
_POSITION_KEY = "position"      # 探测区域键名（统一用 position）
_LENGTH_KEY = "length"
_ANGLE_KEY = "angle"
# 旧文件名兼容：历史上曾用 "region" 键表示探测区域，读取时回退支持（仅为兼容旧 JSON）。
_POSITION_KEY_LEGACY = "region"


def _get_position(block):
    """读取探测区域：优先 position 键，回退兼容旧 JSON 的 region 键。"""
    return block.get(_POSITION_KEY, block.get(_POSITION_KEY_LEGACY))


# ================================================================
# ==================  数据接收（不读文件）  ======================
# ================================================================
# 本模块不再提供 load_json() —— JSON 文件由 vic_main.py 读取，
# 以【已解析的数据】形式经 digit_node 参数传入本模块。参见文件头“严格的数据流”。
#
# digit_node 结构：Digit JSON 顶层 list（可能有多条定义，定义之间 OR）：
#   [ {"objects": [ {"name":..., "Line"/"Ellipse"/"Arc": {...}}, ... ]}, ... ]
# basic_props 结构：basic_concepts.json 的 "properties" 字典（各 property 含 default / overriding）。


# ================================================================
# ============ 把 object 的 "Line" 映射成 line detection 配置 ============
# ================================================================
def _as_range(v):
    """把 [lo, hi] 转为 (float, float)；非法返回 None。"""
    if isinstance(v, (list, tuple)) and len(v) == 2:
        try:
            return (float(v[0]), float(v[1]))
        except (TypeError, ValueError):
            return None
    return None


# ================================================================
# ==========  配置量纲校验（配置错 = bug → 抛异常；检测不到 = False）  ==========
# ================================================================
# 【严格约定，不可违反】：
#   · 带小数点的属性（比例）：position 的 x/y、length、radius —— 值域 [0, 1]。
#   · 角度属性分两类：
#       (1) 环形角度 —— angle（Line，值域 [0,180)）、opening_direction（Arc，值域 [0,360)）。
#           任意角度写法都合法（负角 / 超界按周期取模自动归一）；跨 0° 的区间用
#           lo > hi 表示，例如 horizontal=[135,45]、right_opening=[295,85]。
#       (2) 开口大小 —— ellipse_opening_size、arc_opening_size（值域 [0,360] 的线性区间）。
#           必须满足 0 <= lo <= hi <= 360，否则是配置 bug。
#   · 区分两类“越界”：
#       (1) 配置值越界（JSON 写错，如 length=[0.1, 5.0]）—— 这是【bug】，
#           在这里 raise ValueError 直接中断，绝不伪装成 detected=False。
#       (2) 探测结果越界（拟合出的对象超出范围，属正常“检测不到”）——
#           由各 Detection 程序判定 detected=False，不在此报错。
# 校验依据 = 属性名（不靠字面小数点判断），因为 angle 的 [0,180] 也不带小数点。
_RATIO_PROPS = ("position", "length", "radius")          # 比例属性，值域 [0, 1]
_ANGLE_PROPS = ("angle", "opening_direction",       # 环形角度，自动归一化
                "ellipse_opening_size", "arc_opening_size")


def _check_ratio_range(owner, prop, rng):
    """
    校验比例属性区间必须落在 [0, 1] 且 lo <= hi。
    owner: 出错来源标识（如 'digit_3_combined.json[Arc]'），用于报错定位。
    违规 → raise ValueError（配置是 bug）。返回原区间 (lo, hi)。
    """
    if rng is None:
        return None
    lo, hi = rng
    if not (0.0 <= lo <= hi <= 1.0):
        raise ValueError(
            f"配置越界（bug）：{owner} 的 {prop}={[lo, hi]} 不是合法的比例区间；"
            f"比例属性（position.x/y、length、radius）必须满足 0.0 <= lo <= hi <= 1.0。")
    return rng


def _normalize_circular_range(lo, hi, period):
    """
    环形角度区间归一化：
      · 端点自动落到 [0, period)；
      · 跨度 >= period（如 any=[0,180] / [0,360]）→ 返回整圈 (0, period)；
      · 跨 0° 的区间保留 lo > hi 的写法（如 [135,45] / [295,85]），
        下游按“从 lo 沿逆时针走到 hi”解释（模 period）。
    """
    lo, hi = float(lo), float(hi)
    raw_span = hi - lo
    if raw_span >= period - 1e-9 or raw_span <= -period + 1e-9:
        return (0.0, float(period))
    return (lo % period, hi % period)


def _check_angle_range(owner, prop, rng):
    """
    角度属性校验 + 归一化（返回值必须被调用方采用）：

      · angle（Line）              → 环形角度，值域 [0,180)：
          任意写法自动取模（-45 → 135、225 → 45）；跨度 >=180 视为 any=[0,180]。
      · opening_direction（Arc）→ 环形角度，值域 [0,360)：
          任意写法自动取模（-65 → 295）；跨度 >=360 视为 any=[0,360]。
          跨 0° 的区间用 lo > hi 表示，如 [295,85]（等价于 [-65,85]）。
      · ellipse_opening_size / arc_opening_size → 开口大小的线性区间：
          不是环形，必须满足 0 <= lo <= hi <= 360，越界 = 配置 bug（raise ValueError）。

    违规（不是 [lo, hi] 两个数 / 开口大小越界）→ raise ValueError；
    合法 → 返回归一化后的 (lo, hi)。
    """
    if rng is None:
        return None
    try:
        lo, hi = float(rng[0]), float(rng[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError(
            f"配置错误（bug）：{owner} 的 {prop}={rng!r} 不是合法的角度区间；"
            f"必须是 [lo, hi] 两个数。")
    if prop == "angle":
        return _normalize_circular_range(lo, hi, 180.0)
    if prop == "opening_direction":
        return _normalize_circular_range(lo, hi, 360.0)
    # 开口大小：线性区间（角度跨度，不是环形方向）
    if not (0.0 <= lo <= hi <= 360.0):
        raise ValueError(
            f"配置越界（bug）：{owner} 的 {prop}={[lo, hi]} 不是合法的开口大小区间；"
            f"开口大小必须满足 0.0 <= lo <= hi <= 360.0。")
    return (lo, hi)


# ================================================================
# ======  basic_concepts.json：properties 的 default 取值  ========
# ================================================================
# 与 Objects Detection 严格一致的【唯一权威来源】：当 digit JSON 的某个 property 块未显式
# 给出某个键时，回退到 basic_concepts.json 对应 property 的 "default"（在 overriding 之前）。
# 这样检测程序用到的默认值 100% 来自 JSON，不会在代码里另写一套数字（避免再次失配）。
#   · radius                : default                 -> [0.08, 0.5]
#   · ellipse_opening_size  : default                 -> [0, 8]
#   · arc_opening_size      : default                 -> [10, 100]
#   · opening_direction     : default.any             -> [0, 360]
#   · length                : default                 -> [0.1, 1.0]
#   · angle                 : default.any             -> [0, 180]
#   · filled                : default                 -> False（布尔，非区间）
# —— 注意：basic_concepts.json 由 vic_main.py 读取后作为 basic_props（properties 字典）传入，
#    本模块【不读文件】。若 basic_props 为 None（未传入），缺失键将保持 None，
#    最终由 Detection 程序的严格校验报错（绝不静默兜底）。


def _default_range(basic_props, prop_name, key=None):
    """
    从【上游传入的】basic_props（basic_concepts.json 的 properties 字典）中
    取某 property 的默认区间（float 元组）。本函数不读文件。
    prop_name: radius / ellipse_opening_size / arc_opening_size /
               opening_direction / length / angle
    key:       None（default 直接就是区间，如 length / radius /
               ellipse_opening_size / arc_opening_size），或 "any"
               （default 以命名键给出，如 angle / opening_direction）。
    找不到返回 None。
    """
    if not basic_props:
        return None
    node = basic_props.get(prop_name, {}).get("default")
    if node is None:
        return None
    if isinstance(node, dict):
        # 命名默认值（any / anywhere ...）；兼容旧版 default.typical 写法。
        return _as_range(node.get(key) if key is not None else node.get("typical"))
    # 新版 MD 的 default=[lo, hi] 直接写法。
    return _as_range(node)


def _default_override_range(basic_props, prop_name, key):
    """
    从 basic_props 中取某 property 的 overriding 区间（如 radius.overriding.big_radius）。
    本函数不读文件；找不到返回 None。
    """
    if not basic_props:
        return None
    node = basic_props.get(prop_name) or {}
    overriding = node.get("overriding") if isinstance(node, dict) else None
    if not isinstance(overriding, dict):
        return None
    return _as_range(overriding.get(key))


# radius 的判定口径可以在同一个 object 块里用 "radius_mode" 显式给出；
# 也可以直接把 "radius" 写成 overriding 名字（"small_radius" / "big_radius"），
# 或写成 {"big_radius": [lo,hi]} / {"mode": "big_radius", "range": [lo,hi]}。
_RADIUS_MODE_KEY = "radius_mode"


def _normalize_radius_mode(owner, mode):
    """把 radius_mode 归一成 small_radius / big_radius；未知写法 raise ValueError。"""
    try:
        return EC.normalize_radius_mode(mode)
    except ValueError as exc:
        raise ValueError(f"配置错误（bug）：{owner} 的 {exc}") from exc


def _parse_radius_spec(block, basic_props, owner):
    """
    解析 object 的 radius 配置，返回 (radius_range, radius_mode)。

    支持的形式（严格校验，未知结构直接报错）：
      1) "radius": [lo, hi]                      → 区间 + 默认 small_radius；
         可另给 "radius_mode": "big_radius"      → 区间 + 指定口径；
      2) "radius": "small_radius" / "big_radius" → 口径名，区间取
         basic_concepts.json 的 radius.overriding[口径名]；
      3) "radius": {"small_radius": [lo, hi]}    → 显式区间 + 口径；
         "radius": {"big_radius": [lo, hi]}      → 同上；
      4) "radius": {"mode": "big_radius", "range": [lo, hi]}（"value" 亦可）；
         {"mode": "big_radius"} 省略区间时取 overriding 的 big_radius。

    语义：
      · small_radius：Ellipse/Arc 的拟合椭圆【两个轴都】在区间内；
      · big_radius  ：拟合椭圆【至少一个轴】在区间内。
    """
    raw = block.get("radius")
    mode_hint = block.get(_RADIUS_MODE_KEY)

    if raw is None:
        mode = _normalize_radius_mode(owner, mode_hint)
        radius_range = None
        if mode_hint is not None:
            radius_range = _default_override_range(basic_props, "radius", mode)
        if radius_range is None:
            radius_range = _default_range(basic_props, "radius")
        _check_ratio_range(owner, "radius", radius_range)
        return radius_range, mode

    if isinstance(raw, str):
        mode = _normalize_radius_mode(owner, raw)
        radius_range = _default_override_range(basic_props, "radius", mode)
        if radius_range is None:
            raise ValueError(
                f"配置错误（bug）：{owner} 的 radius={raw!r} 引用了 "
                f"basic_concepts.json 的 radius.overriding.{mode}，但该覆盖区间不存在。")
        _check_ratio_range(owner, "radius", radius_range)
        return radius_range, mode

    if isinstance(raw, dict):
        # 形式 3：{"small_radius": [...]} / {"big_radius": [...]}
        named = []
        for key, value in raw.items():
            if key in ("range", "value", "mode"):
                continue
            try:
                named_mode = EC.normalize_radius_mode(key)
            except ValueError:
                raise ValueError(
                    f"配置错误（bug）：{owner} 的 radius 字典包含未知键 {key!r}；"
                    f"只允许 {EC.RADIUS_MODE_SMALL!r} / {EC.RADIUS_MODE_BIG!r}，"
                    f"或 {{'mode':..., 'range':[lo,hi]}}。")
            named.append((named_mode, value))
        if len(named) > 1:
            raise ValueError(
                f"配置错误（bug）：{owner} 的 radius 同时给出了多个口径 "
                f"{[m for m, _ in named]}；只能二选一。")
        if named:
            if "range" in raw or "value" in raw or "mode" in raw:
                raise ValueError(
                    f"配置错误（bug）：{owner} 的 radius 不能同时使用口径键与 "
                    f"range/value/mode。")
            mode, value = named[0]
        else:
            mode = _normalize_radius_mode(owner, raw.get("mode", mode_hint))
            value = raw.get("range", raw.get("value"))
            if value is None:
                value = _default_override_range(basic_props, "radius", mode)
            if value is None:
                raise ValueError(
                    f"配置错误（bug）：{owner} 的 radius 字典缺少区间 "
                    f"（range / value）且 overriding.{mode} 不存在。")
        radius_range = _as_range(value)
        if radius_range is None:
            raise ValueError(
                f"配置错误（bug）：{owner} 的 radius={raw!r} 中的区间不是 [lo, hi]。")
        _check_ratio_range(owner, "radius", radius_range)
        return radius_range, mode

    radius_range = _as_range(raw)
    if radius_range is None:
        raise ValueError(
            f"配置错误（bug）：{owner} 的 radius={raw!r} 既不是 [lo, hi]，也不是 "
            f"radius_mode 名称 / 配置字典。")
    mode = _normalize_radius_mode(owner, mode_hint)
    _check_ratio_range(owner, "radius", radius_range)
    return radius_range, mode


def _default_position(basic_props):
    """
    取 basic_concepts.json 中 position 的默认值（position.default.anywhere = {x:[0,1], y:[0,1]}）。
    返回原始的 position dict（如 {"x":[0,1],"y":[0,1]}）或 None；本函数不读文件。
    注意：position 的 default 是【整个 dict】（键为 anywhere），不是区间，故与 _default_range 分开。
    """
    if not basic_props:
        return None
    node = basic_props.get("position", {}).get("default", {})
    anywhere = node.get("anywhere")
    return anywhere if isinstance(anywhere, dict) else None


def _default_bool(basic_props, prop_name):
    """
    从【上游传入的】basic_props 中取某个布尔 property 的默认值（如 filled.default）。
    本函数不读文件。默认值是布尔（True/False）而非区间，故与 _default_range 分开。
    basic_props 为 None 或该 property 无 default 时返回 None
    （保持与区间默认值一致的语义：缺参数不静默兜底，由检测程序严格校验）。
    """
    if not basic_props:
        return None
    node = basic_props.get(prop_name, {})
    if "default" not in node:
        return None
    val = node.get("default")
    return bool(val)


def parse_line_config(line_block, basic_props=None, owner="Line"):
    """
    解析 object 的 "Line" 配置，映射成 line_detection.detect_lines_topk 需要的 spec。
    basic_props: 上游传入的 basic_concepts.json properties 字典（缺失键据此补 default）。
    owner: 报错定位标识（如 'digit_3_combined.json[s0 Line]'），仅用于越界异常信息。
    入参 line_block 形如：
      { "position": { "y": [0.5, 1.0] }, "length": [0.1, 1.0], "angle": [135, 45] }
      （旧版 JSON 用 "region" 键代替 "position"，此处回退兼容）
    返回 dict（与 line_detection 的 spec 结构一致）：
      {
        "position": {"x":(lo,hi), "y":(lo,hi)} 或 None,
                    # 【检测区域限制】Position（已转换到图像坐标：y 轴做了 1-v 翻转，
                    #  x 轴不翻转）。x、y 两轴各自独立，可只含其中一轴（另一轴=全范围）。
        "angle_ranges": [(lo, hi), ...],    # 【Object 的 Property】角度约束（已归一化到 [0,180)）
        "length_range": (lo, hi) 或 None,   # 【Object 的 Property】长度约束（min, max）
        "raw": {原始 Line 块}
      }
    映射规则：
      · position（检测区域限制，非 Object 性质）：
                {"y": [lo,hi]}（y 轴）→ 图像坐标翻转 y_img = 1 - v；
                {"x": [lo,hi]}（x 轴）→ 保持不变；
                x、y 两轴各自独立约束（两轴都给 → 交集矩形；只给一个 → 另一轴全范围）。
      · length（Object Property）：直接作为长度比例区间 [min, max]。
      · angle （Object Property）：归一化到 [0,180)（负角/超界自动取模；跨 0° 的区间
                用 lo > hi 表示，如 horizontal=[135,45]）。
    """
    position = None
    # --- 区域约束（position）---
    # x、y 两轴【各自独立】约束（与 Ellipse/Arc 的 position dict 语义对齐）：
    #   · 只给某一轴 → 另一轴 = 全范围 [0,1]（该轴不设条件）；
    #   · 两轴都给   → 两轴取交集（矩形区域）。
    # dict 形态 {"x":[lo,hi], "y":[lo,hi]}（均为图像坐标像素比例）：y 已做 1-v 翻转，x 不翻转。
    pos_cfg = _get_position(line_block)
    if pos_cfg is None:
        # 未给出 position → 回退到 basic_concepts.json 的 position.default.anywhere（全图）。
        pos_cfg = _default_position(basic_props)
    if isinstance(pos_cfg, dict):
        pos_dict = {}
        if "x" in pos_cfg:
            rng = _as_range(pos_cfg["x"])
            if rng is not None:
                _check_ratio_range(owner, "position.x", rng)
                pos_dict["x"] = rng                      # x 轴方向一致，不翻转
        if "y" in pos_cfg:
            rng = _as_range(pos_cfg["y"])
            if rng is not None:
                # 比例校验（常识坐标，翻转前判定 0~1）；越界 = 配置 bug
                _check_ratio_range(owner, "position.y", rng)
                lo, hi = rng
                # 常识坐标系(y向上) → 图像坐标(y向下)：翻转
                pos_dict["y"] = (1.0 - hi, 1.0 - lo)
        if pos_dict:
            position = pos_dict

    # --- 角度约束 ---
    # 显式给出 angle 就用它；否则回退到 basic_props 的 angle.default.any。
    # 角度是环形的：_check_angle_range 自动归一化到 [0,180)（跨 0° 用 lo > hi）。
    angle_ranges = []
    rng = _as_range(line_block.get(_ANGLE_KEY))
    if rng is None:
        rng = _default_range(basic_props, "angle", "any")
    if rng is not None:
        angle_ranges.append(_check_angle_range(owner, "angle", rng))

    # --- 长度约束（min, max）---
    # 显式给出 length 就用它；否则回退到 basic_props 的 length.default
    length_range = _as_range(line_block.get(_LENGTH_KEY))
    if length_range is None:
        length_range = _default_range(basic_props, "length")
    _check_ratio_range(owner, "length", length_range)

    return {
        "position": position,
        "angle_ranges": angle_ranges,
        "length_range": length_range,
        "raw": line_block,
    }


# ================================================================
# ====== 把 object 的 "Ellipse" / "Arc" 映射成各自检测程序的参数 ======
# ================================================================
def parse_ellipse_config(ellipse_block, basic_props=None, owner="Ellipse"):
    """
    解析 object 的 "Ellipse" 配置，映射成 ellipse_detection.detect_ellipses_topk 的参数。
    owner: 报错定位标识，仅用于越界异常信息。
    入参形如：
      { "position": {"y":[0.5,1.0]}, "radius":[0.1,0.5],
        "ellipse_opening_size":[0,5], "filled": false }
      radius 也可写成 "small_radius" / "big_radius" 或
      {"big_radius":[lo,hi]} / {"mode":"big_radius","range":[lo,hi]}。
    映射规则（椭圆/弧检测程序的 position 直接用 JSON 原样的 dict，无需转 tuple）：
      · position              -> position（检测区域限制，常识坐标 y 向上，检测程序内部再翻转）
      · radius                -> radius_range + radius_mode（半轴比例区间 + 判定口径）
      · ellipse_opening_size  -> ellipse_opening_size_range（缺口角大小区间，度）
      · filled                -> filled（是否实心椭圆；filled 只属于 Ellipse）
                                 显式给出则沿用显式值；未给出则回退到
                                 basic_concepts.json 的 filled.default（= False），保证硬约束始终有值。
    返回 dict：{"position","radius_range","radius_mode",
               "ellipse_opening_size_range","filled","raw"}
    """
    pos_cfg = _get_position(ellipse_block)
    if pos_cfg is None:
        # 未给出 position → 回退到 basic_concepts.json 的 position.default.anywhere（全图）。
        pos_cfg = _default_position(basic_props)
    if isinstance(pos_cfg, dict):
        if "y" in pos_cfg:
            _check_ratio_range(owner, "position.y", _as_range(pos_cfg["y"]))
        if "x" in pos_cfg:
            _check_ratio_range(owner, "position.x", _as_range(pos_cfg["x"]))
    radius_range, radius_mode = _parse_radius_spec(ellipse_block, basic_props, owner)
    ellipse_opening_size_range = _as_range(ellipse_block.get("ellipse_opening_size"))
    if ellipse_opening_size_range is None:
        ellipse_opening_size_range = _default_range(basic_props, "ellipse_opening_size")
    ellipse_opening_size_range = _check_angle_range(
        owner, "ellipse_opening_size", ellipse_opening_size_range)
    # filled：属于 Ellipse 的硬约束，必须有值 —— 显式给出用显式值，否则回退 default（False）。
    # （filled 是布尔而非区间，故不走 _as_range / _default_range，单独处理。）
    filled = ellipse_block.get("filled")
    if filled is None:
        filled = _default_bool(basic_props, "filled")
    return {
        "position": pos_cfg if isinstance(pos_cfg, dict) else None,
        "radius_range": radius_range,
        "radius_mode": radius_mode,
        "ellipse_opening_size_range": ellipse_opening_size_range,
        "filled": filled,
        "raw": ellipse_block,
    }


# Arc 的开口大小键名（严格）：与 MD / basic_concepts.json 一致，固定为 "arc_opening_size"。
# 旧键名 "opening_size" 已废弃，不再读取（严格应用新键名）。
ARC_OPENING_SIZE_KEY = "arc_opening_size"
# Arc 的开口方向【区间】键名（严格）：BCD 已把 Opening direction range
# 改回原名 Opening direction，JSON 统一使用 "opening_direction"。
#   · 规则侧：一个允许的【角度区间】；
#   · 图像侧：候选弧只有一个开口中心角（数学角 y 向上，[0,360)），
#     该单值落入区间即通过，否则拒绝。
ARC_OPENING_DIRECTION_KEY = "opening_direction"
# 旧键名只用于给出明确的弃用错误，绝不静默回退到 any（否则方向硬约束会悄悄消失）。
ARC_LEGACY_OPENING_DIRECTION_RANGE_KEY = "opening_direction_range"


def parse_arc_config(arc_block, basic_props=None, owner="Arc"):
    """
    解析 object 的 "Arc" 配置，映射成 arc_detection.detect_arcs_topk 的参数。
    owner: 报错定位标识，仅用于越界异常信息。
    入参形如：
      { "position": {"y": [0.0,0.5]}, "radius":[0.1,0.5],
        "arc_opening_size":[20,120], "opening_direction":[295,85] }
      radius 也可写成 "small_radius" / "big_radius" 或
      {"big_radius":[lo,hi]} / {"mode":"big_radius","range":[lo,hi]}。
    映射规则：
      · position                -> position（检测区域限制）
      · radius                  -> radius_range + radius_mode
                                   （用来探测 Arc 的 Ellipse 的半轴比例区间 + 判定口径）
      · arc_opening_size        -> opening_size_range（缺口角大小区间，度；线性 [0,360]）
      · opening_direction -> opening_direction（规则允许的开口中心方向区间，
                                   度；归一化到 [0,360)，跨 0° 用 lo > hi，如 [295,85]）
    返回 dict：{"position","radius_range","radius_mode","opening_size_range",
               "opening_direction","raw"}
    —— 注意：Arc 没有 filled（filled 只属于 Ellipse）。
    —— 开口大小键名严格为 "arc_opening_size"；旧键 "opening_size" 已废弃，不再读取。
    —— 开口方向区间键名严格为 "opening_direction"；BCE 曾改名为
       "opening_direction_range"，BCD 现已改回原名；旧键出现时直接报错，避免静默
       回退成 any 而丢掉硬约束。
    """
    if (ARC_LEGACY_OPENING_DIRECTION_RANGE_KEY in arc_block
            and ARC_OPENING_DIRECTION_KEY not in arc_block):
        raise ValueError(
            f"配置错误（bug）：{owner} 使用了已废弃的 Arc 键名 "
            f"\"{ARC_LEGACY_OPENING_DIRECTION_RANGE_KEY}\"；BCD 已将其改回原名 "
            f"\"{ARC_OPENING_DIRECTION_KEY}\"，请更新 JSON。")
    pos_cfg = _get_position(arc_block)
    if pos_cfg is None:
        # 未给出 position → 回退到 basic_concepts.json 的 position.default.anywhere（全图）。
        pos_cfg = _default_position(basic_props)
    if isinstance(pos_cfg, dict):
        if "y" in pos_cfg:
            _check_ratio_range(owner, "position.y", _as_range(pos_cfg["y"]))
        if "x" in pos_cfg:
            _check_ratio_range(owner, "position.x", _as_range(pos_cfg["x"]))
    radius_range, radius_mode = _parse_radius_spec(arc_block, basic_props, owner)
    opening_size_range = _as_range(arc_block.get(ARC_OPENING_SIZE_KEY))
    if opening_size_range is None:
        opening_size_range = _default_range(basic_props, "arc_opening_size")
    opening_size_range = _check_angle_range(owner, "arc_opening_size", opening_size_range)
    opening_direction = _as_range(
        arc_block.get(ARC_OPENING_DIRECTION_KEY))
    if opening_direction is None:
        opening_direction = _default_range(
            basic_props, ARC_OPENING_DIRECTION_KEY, "any")
    opening_direction = _check_angle_range(
        owner, ARC_OPENING_DIRECTION_KEY, opening_direction)
    return {
        "position": pos_cfg if isinstance(pos_cfg, dict) else None,
        "radius_range": radius_range,
        "radius_mode": radius_mode,
        "opening_size_range": opening_size_range,
        "opening_direction": opening_direction,
        "raw": arc_block,
    }


# ================================================================
# ==================  顶层 Top-K 是否命中  ================================
# ================================================================
# 说明：三个检测程序（Line / Ellipse / Arc）现在【只返回完全满足全部约束的候选】，
# 因此 Top-K 要么为空（无任何候选满足约束 → 检测失败），要么其中每条都满足约束。
# 于是“该 object 是否检测到”等价于：Top-K 是否非空。


def vote_topk_detected(topk):
    """
    判定 Top-K 是否命中（该 object 是否检测到满足全部约束的对象）：
      · 三个检测程序只返回【完全满足全部约束】的候选，所以 Top-K 非空即“检测到”；
      · Top-K 为空 → 没有任何候选满足约束 → 检测失败（False）。
    返回 dict：{"n_true","n_false","n_total","need","vote_detected"}
      —— n_true = 满足约束的候选数（即 len(topk)），n_false 恒为 0。
    """
    topk = topk or []
    n_true = sum(1 for c in topk if c.get("detected"))
    n_false = len(topk) - n_true
    n_total = len(topk)
    # 新语义：Top-K 只含满足约束的候选 → 非空即命中。
    vote_detected = n_true >= 1
    return {
        "n_true": n_true,
        "n_false": n_false,
        "n_total": n_total,
        "need": 1,
        "vote_detected": vote_detected,
    }


# ================================================================
# ==================  核心：处理单个 object  ================
# ================================================================
def _detect_line_object(prep, line_block, basic_props=None, owner="Line"):
    """Line：用 line_detection 在 position + length/angle 约束下检测，返回 Candidate Pool。"""
    spec = parse_line_config(line_block, basic_props, owner=owner)
    # 硬约束完整性守卫：确认 position/length/angle 全部有生效值（默认或覆盖）。
    _assert_all_properties_enforced("Line", spec, owner)
    result = LD.detect_lines_topk(
        prep["pts_all"], prep["crop_h"], prep["crop_w"],
        position=spec["position"],
        length_range=spec["length_range"],
        angle_ranges=spec["angle_ranges"],
        top_k=CANDIDATE_POOL)
    # 新语义：detect_lines_topk 返回 dict（含 "candidates"/"topk" + 各约束拒绝计数）。
    # 这里取出检测程序返回的候选池，命名为 candidate_pool（语义：候选池，非最终 Top-K，
    # 最终 Top-K 截断由上层 detect_object_by_properties 完成）；同时保留诊断信息。
    candidate_pool = result.get("candidates", []) if isinstance(result, dict) else list(result)
    return {
        "object_type": "Line",
        "position": spec["position"],
        "angle_ranges": spec["angle_ranges"],
        "length_range": spec["length_range"],
        "candidate_pool": candidate_pool,
        "detection": result if isinstance(result, dict) else None,  # 诊断明细
    }


def _detect_ellipse_object(prep, ellipse_block, basic_props=None, owner="Ellipse"):
    """Ellipse：用 ellipse_detection 在 position + radius/ellipse_opening_size/filled 约束下检测，返回 Candidate Pool。"""
    spec = parse_ellipse_config(ellipse_block, basic_props, owner=owner)
    # 硬约束完整性守卫：确认 position/radius/ellipse_opening_size/filled 全部有生效值。
    _assert_all_properties_enforced("Ellipse", spec, owner)
    result = ED.detect_ellipses_topk(
        prep["pts_all"], prep["crop_h"], prep["crop_w"],
        position=spec["position"],
        radius_range=spec["radius_range"],
        radius_mode=spec["radius_mode"],
        ellipse_opening_size_range=spec["ellipse_opening_size_range"],
        filled=spec["filled"],
        top_k=CANDIDATE_POOL,
        # ★ 实心/空心判定必须用【原图像素】，不能用拟合椭圆参数代替。
        img_crop=prep["img_crop"])
    candidate_pool = result.get("candidates", []) if isinstance(result, dict) else list(result)
    return {
        "object_type": "Ellipse",
        "position": spec["position"],
        "radius_range": spec["radius_range"],
        "radius_mode": spec["radius_mode"],
        "ellipse_opening_size_range": spec["ellipse_opening_size_range"],
        "filled": spec["filled"],
        "candidate_pool": candidate_pool,
        "detection": result if isinstance(result, dict) else None,  # 诊断明细
    }


def _detect_arc_object(prep, arc_block, basic_props=None, owner="Arc",
                       ellipse_specs=None):
    """
    Arc：用 arc_detection 在 position + radius/opening_size/opening_direction 约束下检测，
    返回 Candidate Pool。

    ellipse_specs：Fake arc filtering 用的 Ellipse 配置
      （parse_arc_priority_ellipse_specs 的产物：rule 声明了 Ellipse → 只用 rule 声明；
       一个都没声明 → 用 Ellipse 概念本身兜底）。
      · 非空 → 交给 arc_detection 的 fake_arc_filtering（Arc Detection 专属）：
        全部 Arc 候选探测完之后，探测"满足 JSON 定义的椭圆"，某条 Arc 的检测对象足迹
        有 >= 90% 落在某个合格椭圆足迹内 → 剔除该 Arc；
      · None / [] → 没有可用的椭圆定义 → arc_detection 不做该过滤。
    """
    spec = parse_arc_config(arc_block, basic_props, owner=owner)
    # 硬约束完整性守卫：确认 position/radius/arc_opening_size/opening_direction 全部有生效值。
    _assert_all_properties_enforced("Arc", spec, owner)
    result = AD.detect_arcs_topk(
        prep["pts_all"], prep["crop_h"], prep["crop_w"],
        position=spec["position"],
        radius_range=spec["radius_range"],
        radius_mode=spec["radius_mode"],
        opening_size_range=spec["opening_size_range"],
        opening_direction=spec["opening_direction"],
        top_k=CANDIDATE_POOL,
        # ★ Fake arc filtering 需要原图像素：判定一个椭圆是否满足 JSON 定义时，
        #   filled 必须在原图上量（与 ellipse_detection 同一约定）。
        img_crop=prep["img_crop"],
        ellipse_specs=ellipse_specs)
    candidate_pool = result.get("candidates", []) if isinstance(result, dict) else list(result)
    return {
        "object_type": "Arc",
        "position": spec["position"],
        "radius_range": spec["radius_range"],
        "radius_mode": spec["radius_mode"],
        "opening_size_range": spec["opening_size_range"],
        "opening_direction": spec["opening_direction"],
        "ellipse_specs": ellipse_specs,     # 诊断：参与 Fake arc filtering 的声明
        "candidate_pool": candidate_pool,
        "detection": result if isinstance(result, dict) else None,  # 诊断明细
    }


# 支持的 Object 名字（键名），与 basic_concepts.json 的 objects 键一一对应。
KNOWN_OBJECTS = ("Line", "Ellipse", "Arc")


def split_object_block(obj):
    """
    从一个 object 字典里解析出【Object 名字】和它的【Properties】。
    obj（即 JSON 中 objects 下的一个子项）形如：
      {"object description": "...", "Line"|"Ellipse"|"Arc": {<该 Object 的 Properties>}}
    —— 键名（"Line"/"Ellipse"/"Arc"）就是 Object 名字，其值就是该 Object 的 Properties。
    返回 (object_name, properties_dict)：
      · 命中某个已知 Object → (名字, 其属性块)；
      · 都未命中 → (None, {})。
    这是「把子项拆成 (Object 名字, Properties)」的唯一入口，供 single_rule_detection_function / Object Detection Function 使用。
    """
    for obj_name in KNOWN_OBJECTS:
        if obj_name in obj:
            block = obj.get(obj_name) or {}
            return obj_name, block
    return None, {}


def parse_rule_ellipse_specs(rule, basic_props=None, owner="Ellipse"):
    """
    【本 rule 自己声明的全部 Ellipse 配置】—— 供 Arc 的 fake_arc_filtering 使用。

    语义（严格）：只看【这一条 rule】的 objects 里有没有声明 Ellipse。
      · 有 → 每个 Ellipse 声明都解析成 parse_ellipse_config 的配置（position / radius_range /
        ellipse_opening_size_range / filled），交给 arc_detection 用它探测"满足 JSON 定义的
        椭圆"，再算"这条 Arc 的检测对象足迹有多大比例落在该椭圆足迹内" → >= 90% 的剔除；
      · 没有 → 返回 []（本定义自己没有额外的 Ellipse 声明）。

    ★ 生产路径不要直接用它当过滤依据：Arc 检测真正下发的配置是
      parse_arc_priority_ellipse_specs（rule 有声明就用本函数的产物；
      一个都没声明才用 Ellipse 概念本身兜底）。
      本函数保留为"只看 rule 声明"的那一部分，供诊断 / A/B 使用。

    参数：
      rule        : 一条 single rule（JSON 的 multi-rule[i]，含 objects / relations）
      basic_props : basic_concepts.json 的 properties（缺失键据此补 default）
      owner       : 报错定位标识（仅用于配置越界异常信息）
    返回 [spec, ...]（与 objects 里 Ellipse 的先后顺序一致）。
    """
    specs = []
    for obj in (rule or {}).get("objects", []) or []:
        object_name, block = split_object_block(obj)
        if object_name != "Ellipse":
            continue
        desc = obj.get("object description") or obj.get("name") or "Ellipse"
        specs.append(parse_ellipse_config(block, basic_props,
                                         owner=f"{owner}[{desc}]"))
    return specs


# Fake arc filtering 的 Ellipse 兜底开关（统一定义在 settings.py）：
#   True  → rule 没声明 Ellipse 时用 Ellipse 概念本身兜底；
#   False → 只看 rule 声明（旧行为，A/B 用）。
ARC_PRIORITY_ELLIPSE_CONCEPT_ENABLED = _settings.ARC_PRIORITY_ELLIPSE_CONCEPT_ENABLED

# ★ 概念兜底严格使用 basic_concepts.json 的 default，不挂任何"接口缺口容差 / 忽略 filled"
#   之类的特殊键：
#     position = anywhere / radius = (0.08, 0.5) /
#     ellipse_opening_size = (0, 8) / filled = False。
#   18.9 曾把概念兜底的 opening 上界放宽到 20° 并忽略 filled，用来强杀 Digit 6 下圈的
#   假 Arc；但那会让 10°~20° 的真开环 Arc 也被判成 Ellipse，导致 Digit 3 的两个
#   left_opening Arc 整条定义失效（no-set 14.6% → 43.8%）。按用户口径，Ellipse 必须
#   满足 JSON 的 Properties（默认开口 ≤ 8°、filled=False），不能为了杀假 Arc 而改写
#   "什么算 Ellipse"；因此这里不提供任何容差放宽。



def parse_arc_priority_ellipse_specs(rule, basic_props=None):
    """
    【Fake arc filtering 用的 Ellipse 配置】（"有分寸的兜底"）：

      · rule 自己声明了 Ellipse（>=1 个）→ **只**返回 rule 声明（parse_rule_ellipse_specs），
        不叠加概念椭圆 —— rule 已经指明"哪个圈算 Ellipse"，再叠加全图/大半径的概念椭圆
        会把它没打算算成 Ellipse 的闭合环也算进去，误杀真正的弧
        （实测 digit_8 真样本会整条定义失效，见上方注释）；
      · rule 一个 Ellipse 都没声明 → 返回【Ellipse 概念本身】：
        用空 Properties 块调 parse_ellipse_config({}, basic_props)，position / radius /
        ellipse_opening_size / filled 全取 basic_concepts.json 的 default
        （anywhere / (0.08,0.5) / (0,8) / False）—— 这是 Ellipse 这个概念的硬约束，
        与 Arc 规则怎么写无关；它修的就是"rule 只写了 Arc，于是拿 Arc 的窄区间去找椭圆
        永远找不到 → 椭圆同时也是弧时漏杀"（known_issues.md 18.6）。
        ★ 不额外挂任何容差键：概念 Ellipse 的开口必须 ≤ 8°、filled 必须满足 default False。
          否则 10°~20° 的真开环 Arc 会被误判成 Ellipse（Digit 3 回归的根因）。
      · ARC_PRIORITY_ELLIPSE_CONCEPT_ENABLED=False → 不看概念，只返回 rule 声明
        （= 18.3 的旧行为，A/B 用）。

    参数：
      rule        : 一条 single rule（JSON 的 multi-rule[i]）
      basic_props : basic_concepts.json 的 properties（Ellipse 概念的硬约束来源）
    返回 [spec, ...]；basic_props 缺失时概念那一条的 radius/opening 为 None，
    会被 arc_detection._usable_ellipse_specs 记为 incomplete-spec 跳过（严格，不静默兜底）。
    """
    rule_specs = parse_rule_ellipse_specs(rule, basic_props)
    if rule_specs:
        return rule_specs
    if ARC_PRIORITY_ELLIPSE_CONCEPT_ENABLED:
        spec = parse_ellipse_config({}, basic_props, owner="Ellipse[concept]")
        return [spec]
    return []


# 每个 Object 的【全部硬约束 Properties】——与 basic_concepts.json 的 objects 一一对应。
# 这些属性必须【全部】被强制执行：要么来自 digit JSON 的显式覆盖值，要么来自
# basic_concepts.json 的 default。任何一项在解析后仍为 None，都说明“硬约束缺失”，
# 必须在传参前报错（bug），绝不允许漏传后由检测程序当作“无约束”静默放宽。
OBJECT_PROPERTIES = {
    "Line":    ("position", "length", "angle"),
    "Ellipse": ("position", "radius", "ellipse_opening_size", "filled"),
    "Arc":     ("position", "radius", "arc_opening_size", "opening_direction"),
}


def _spec_prop(spec, obj_name, prop):
    """
    从 parse_*_config 返回的 spec 中取出某个 property 的【生效值】（已含 default 回退）。
    键名映射：spec 里的键与 property 名不完全同名，这里做一对一映射。
    返回该 property 的生效值；spec 中不存在该键时返回 None。
    """
    mapping = {
        ("Line", "position"): "position",
        ("Line", "length"): "length_range",
        ("Line", "angle"): "angle_ranges",
        ("Ellipse", "position"): "position",
        ("Ellipse", "radius"): "radius_range",
        ("Ellipse", "ellipse_opening_size"): "ellipse_opening_size_range",
        ("Ellipse", "filled"): "filled",
        ("Arc", "position"): "position",
        ("Arc", "radius"): "radius_range",
        ("Arc", "arc_opening_size"): "opening_size_range",
        ("Arc", "opening_direction"): "opening_direction",
    }
    key = mapping.get((obj_name, prop))
    return None if key is None else spec.get(key)


def _assert_all_properties_enforced(obj_name, spec, owner):
    """
    【硬约束完整性校验（bug 守卫）】：
    确认 obj_name 的【全部】Properties（OBJECT_PROPERTIES[obj_name]）在解析后都已有生效值
    （来自 digit JSON 的覆盖值或 basic_concepts.json 的 default）。
      · 全部有值 → 正常返回（这些值都会被原样传入检测程序作为硬约束强制执行）；
      · 任一项为 None → 说明 basic_props 缺失（未传入 / JSON 缺 default）或映射遗漏，
        这是【配置/代码 bug】，直接 raise ValueError，绝不静默放宽为“无约束”。
    注意：空区间列表 [] 视为“有效值 = 无角度约束”也算有值，但下面额外把“应为区间却为空”
    的情况拦下（Line 的 angle 必须至少有一个区间）。
    """
    missing = []
    for prop in OBJECT_PROPERTIES.get(obj_name, ()):  # 只校验该 Object 拥有的属性
        val = _spec_prop(spec, obj_name, prop)
        if val is None:
            missing.append(prop)
        elif prop == "angle" and isinstance(val, (list, tuple)) and len(val) == 0:
            # Line 的 angle 是“区间并集”，至少需要一个区间（默认 any 已回退，此处为空=bug）
            missing.append(prop)
    if missing:
        raise ValueError(
            f"硬约束缺失（bug）：{owner} [{obj_name}] 的 Property {missing} 解析后仍为空。"
            f"每个 Property 都必须有值——要么 digit JSON 显式给出，要么由 basic_concepts.json "
            f"的对应 default 回退。请确认 basic_props 已正确传入且包含这些 property 的 default。")


def object_detection(prep, object_name, properties, basic_props=None, owner=None,
                     ellipse_specs=None):
    """
    【Object Detection Function 核心函数 —— 职责边界：只"传参 + 收结果"】：
    根据传入的 Object 名字 + 其 Properties，把 Properties【原样传入】geometric_shape_detection/
    下对应的检测程序，由检测程序完成真正的检测与约束判定，本函数只接收其返回结果。

    ★ 要点（务必与实现一致）：
      · 本函数【不做检测、不做判定、不做 Top-K 截断、不算 vote/best】；
      · 它把 Properties 里的【全部约束】都作为【硬约束】原样交给检测程序；
      · 硬约束的【判定由检测程序内部完成】（满足全部硬约束才保留候选，任一不满足即丢弃）；
      · 本函数仅【分派 + 传参 + 接收返回结果】，把结果向上返回给 Single Rule Detection Function。
    它【不读文件】、【不关心 object 结构】，只接收上游已解析好的 (object_name, properties)：
      · object_name : "Line" / "Ellipse" / "Arc"（Object 的名字）
      · properties  : 该 Object 的属性块（Properties，全部作为 hard constraints 传入检测程序）
      · basic_props : basic_concepts.json 的 properties（缺失键据此补 default）
    分派（只是把 Properties 传给检测程序，判定在检测程序内部完成）：
      · "Line"    → line_detection.detect_lines_topk   （position/length/angle）
      · "Ellipse" → ellipse_detection.detect_ellipses_topk（position/radius/ellipse_opening_size/filled）
      · "Arc"     → arc_detection.detect_arcs_topk      （position/radius/arc_opening_size/opening_direction）
      —— 上述每个检测程序内部都用这些 Properties 作为【硬约束】逐候选判定：
        满足全部硬约束才保留，任一不满足即丢弃（判定发生在检测程序里，不在此函数里）。
    参数：
      prep        : prepare_image 的返回结果（含 pts_all / crop_h / crop_w）
      object_name : Object 名字（"Line"/"Ellipse"/"Arc"）
      properties  : 该 Object 的 Properties 字典
      basic_props : 上游传入的 basic_concepts.json properties（缺失键据此补 default）
      owner       : 报错定位标识（仅用于配置越界异常信息），缺省用 object_name
      ellipse_specs : Fake arc filtering 用的 Ellipse 配置
                      （parse_arc_priority_ellipse_specs 的产物：rule 声明了 Ellipse → 只用
                      rule 声明；一个都没声明 → 用 Ellipse 概念本身兜底），只对 "Arc" 有意义：
                      非空 → 交给 arc_detection 的 fake_arc_filtering
                      （Arc 的 90% 落在合格椭圆足迹内 → 剔除该 Arc）；None / [] → 不做该过滤。
                      其余 Object 忽略此参数。
    返回 dict（三类型统一，即【检测程序返回的结果】，本函数原样向上抛）：
      {"object_type","position",<各类型配置>,"candidate_pool":[检测程序返回的满足全部硬约束的候选池，按各 Object 口径排序],
       "detection": {检测程序原始返回（含诊断明细 / 各约束拒绝计数）}}
      —— candidate_pool 里的候选是否满足硬约束，完全由检测程序决定；本函数不判定。
      —— 仅返回候选池与配置，不做 Top-K 截断 / vote / best（这些属于上层判定）。
      —— 若 object_name 不可识别（无检测程序可调）→ object_type=None 且 candidate_pool=[]（视为检测不到）。
    """
    _own = owner or object_name or "Object"
    if object_name == "Line":
        return _detect_line_object(prep, properties, basic_props, owner=f"{_own}.Line")
    if object_name == "Ellipse":
        return _detect_ellipse_object(prep, properties, basic_props, owner=f"{_own}.Ellipse")
    if object_name == "Arc":
        return _detect_arc_object(prep, properties, basic_props, owner=f"{_own}.Arc",
                                  ellipse_specs=ellipse_specs)
    # 没有可识别的 Object：视为检测不到
    return {"object_type": None, "candidate_pool": [], "detection": None}


def detect_object_by_properties(prep, obj, basic_props=None, ellipse_specs=None):
    """
    对单个 object 做 Object 检测（把子项拆成 (Object 名字, Properties) 后交给 object_detection）：
      · 从 object 里解析出 Object 名字与 Properties（split_object_block）；
      · 调 object_detection(prep, name, properties) —— 它只负责把 Properties 作硬约束
        传给检测程序并接收结果（判定在检测程序内部完成）；
      · 本函数在拿到检测程序返回的【满足全部硬约束的候选池（candidate_pool）】后，再在【上层】做：
          截断前 TOP_K 条（成为最终 Top-K）、vote 命中判定、best 选取；
      · 最终对象 = Top-K[0]（检测程序按 coverage_ratio 排出的第一名；
        Set-level 重排由上层 rerank_steps_by_set_coverage 负责）；
        Top-K 为空 → 检测失败（False）。
    三种 Object 的检测程序都返回统一的核心字段：每条候选含 detected=True / object_points /
    n_object_points（Object 口径的判定度量域；排序只看 coverage_ratio），
    另附 inliers / n_inlier 仅作诊断。
    因此后续 Similarity Detection 无需区分 Object 类型。
    参数：
      prep: prepare_image 的返回结果（含 pts_all / crop_h / crop_w）
      obj: JSON 里的一个 object 字典（objects 下的一个子项）
      basic_props: 上游传入的 basic_concepts.json properties（缺失键据此补 default）
      ellipse_specs: Fake arc filtering 用的 Ellipse 配置
                     （parse_arc_priority_ellipse_specs 的产物），仅供 Arc 使用
                     （fake_arc_filtering：Arc 的 90% 落在合格椭圆足迹内
                     → 剔除该 Arc）；None / [] → 不过滤。
    返回 dict：
      {"name","object_type",<各类型配置>,"candidate_pool":[...all],"topk":[...前TOP_K],
       "vote":{...},"detected": bool,"best": 第 1 名候选或 None}
      —— candidate_pool = 检测程序返回的完整候选池（已按各 Object 口径排序）；
      —— topk           = candidate_pool 截断到 TOP_K 的最终 Top-K；
      —— detected       = Top-K 非空（存在满足全部约束的候选）。
    """
    name = obj.get("name", obj.get("object description", ""))
    # 报错定位标识：若上游传入 owner_prefix（如 JSON 文件名），则拼上 object 名
    _own = f"object '{name}'" if name else "object"

    # 1) 把子项拆成 (Object 名字, Properties)
    object_name, properties = split_object_block(obj)

    # 2) 交给独立的 Object Detection Function 函数（按名字 + Properties 分派检测程序）
    info = object_detection(prep, object_name, properties, basic_props, owner=_own,
                            ellipse_specs=ellipse_specs)

    if info.get("object_type") is None:
        # 没有可识别的 Object：视为检测不到
        return {"name": name, "object_type": None,
                "candidate_pool": [], "topk": [],
                "vote": vote_topk_detected([]), "detected": False, "best": None}

    # 候选池（candidate_pool）已由各检测程序按自己的 Object 口径排序，
    # 且只含完全满足全部约束的候选；这里只取前 TOP_K 条作为最终 Top-K。
    # 保留完整候选池在 candidate_pool 字段。
    candidate_pool = info.get("candidate_pool", [])
    topk = candidate_pool[:TOP_K]
    vote = vote_topk_detected(topk)          # Top-K 是否命中（非空即命中）
    detected = vote["vote_detected"]         # 该 object 最终结果
    # 最终返回结果：[0] 即该 Object 口径下的第一名候选（满足全部约束）。
    best = topk[0] if topk else None

    result = {"name": name, "candidate_pool": candidate_pool, "topk": topk,
              "vote": vote, "detected": detected, "best": best}
    result.update(info)                       # 合并 object_type 与各类型配置字段
    return result


# ================================================================
# ==========  Rejection Function（Object Detection 之后、Similarity 之前）  ==========
# ================================================================
# 职责：对 rank-wise 组合出的 K 个 Detected Object Set 【逐个在其内部】做否决判定（Set 之间相互独立）。
# 某个 Set 命中任一条件即被拒；K 个 Set 全被拒时该定义整体失败（Probability=0.0），
# 存活的 Set（accepted=True）才进入 Constraint Filtering / Similarity Detection。
#   AND 否决：该 Set 内任一 object 在该 rank 无检出（无候选 / detected=False / object_points 为空）→ 拒该 Set；
#   ★ 原 (2) Visual Duplication Rejection 已删除（2026-11-27）：它与 Constraint Filtering 的
#     Overlapped Objects Removal 调用同一个函数、同一组参数，而 Rejection 先跑，后者恒为空。
#     现在重复复现只在 constraint_filtering 的 ⓪ 执行（见 overlapped_detected_object_filtering
#     / _shape_overlap_pairs），判据 = 任一方向包含率 >= SHAPE_OVERLAP_RATIO(θ=0.80)。
# ★ 与 Arc Detection 的 fake_arc_filtering 是两件不同的事（后者是 Arc 对 Ellipse 的单向包含率，
#   结论 = 删掉这条 Arc），不要混用。
# ★ 度量域必须是 object_points（检测对象在图上采样到的点）；
#   RANSAC inlier 只是拟合证据（稀疏、端点短一截），不能拿来判重叠。
# ★ 下面的 _pairwise_overlap 是【旧的点覆盖率口径】（50%），已不参与任何流水线判定，
#   仅保留给 tmp/ 下的诊断脚本做对照，不要在新代码里使用。
def _pairwise_overlap(points_a, points_b, eps=VISUAL_OVERLAP_EPS):
    """
    计算两个【对象采样点集】的“视觉重叠比例”：取较小点集，统计其中“在 eps 半径内存在对方点”的比例。
    返回 (overlap_ratio, smaller_size)。任一点集为空 → 0.0。
    """
    a = np.asarray(points_a, dtype=float).reshape(-1, 2)
    b = np.asarray(points_b, dtype=float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0
    # 让 a 是较小的那个点集，减少距离矩阵规模
    if len(a) > len(b):
        a, b = b, a
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    min_d = np.sqrt(d2.min(axis=1))          # 较小点集每个点到另一集合的最近距离
    covered = int((min_d <= eps).sum())
    return float(covered) / float(len(a)), int(len(a))


def _as_points(pts):
    """
    【安全转点集】把任意输入转成 (N,2) float 数组：None / 空 / 形状非法 → (0,2)。
    （object_points 缺失是合法状态：调用方用 None 表示“该 object 没有对象采样点”，
      不能在这里抛异常，否则会把“无点”误判成配置 bug。）
    """
    if pts is None:
        return np.zeros((0, 2), dtype=float)
    a = np.asarray(pts, dtype=float)
    if a.size == 0:
        return np.zeros((0, 2), dtype=float)
    if a.ndim == 2 and a.shape[1] == 2:
        return a
    if a.size % 2 == 0:
        return a.reshape(-1, 2)
    return np.zeros((0, 2), dtype=float)


def _disc_footprint(points, grid_lo, grid_shape, eps=SHAPE_OVERLAP_EPS):
    """
    【Detected Object Footprint】把一个对象的 object_points 变成“它在图上占住的区域”：
    对每个采样点以 eps 为半径铺一个圆盘（离散掩码），在给定的公共栅格上累积。

    为什么是足迹而不是点：object_points 是 720 个等参数采样点，本身密度随椭圆曲率变化
    （曲率大的地方点更密），直接比点会被采样密度误导；先膨胀成等厚度区域后，
    “两个形状占了同一块笔画多少面积”才是稳定的度量。

    参数：
      points     : 对象采样点 (N,2)，图像像素坐标
      grid_lo    : 公共栅格的左上角 (x0, y0)（像素，闭区间起点）
      grid_shape : 公共栅格形状 (H, W)
      eps        : 膨胀半径（像素）
    返回 bool 掩码 (H, W)。
    """
    m = np.zeros(grid_shape, dtype=bool)
    p = _as_points(points)
    if len(p) == 0:
        return m
    # 采样点通常只落在几十~上百个不同像素上 → 先去重再膨胀，避免重复写掩码。
    u = np.unique(np.floor(p), axis=0)
    xs = np.clip((u[:, 0] - grid_lo[0]).astype(np.int64), 0, grid_shape[1] - 1)
    ys = np.clip((u[:, 1] - grid_lo[1]).astype(np.int64), 0, grid_shape[0] - 1)
    r = int(np.ceil(eps))
    off = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
           if dx * dx + dy * dy <= eps * eps + 1e-9]
    h, w = grid_shape
    for dx, dy in off:
        m[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = True
    return m


def overlapped_detected_object_filtering(points_a, points_b, eps=SHAPE_OVERLAP_EPS,
                                         min_unique=SHAPE_OVERLAP_MIN_UNIQUE):
    """
    【Overlapped Detected Object Filtering】判据函数：两个 object 的【检测对象足迹】是否重叠。

    —— 这是全流程唯一的"视觉重复 / 重复复现"口径（Rejection 不再重复执行）：
       作用域 = 【同一个 Set 内】的两个已检出 object；结论 = 这个 Set 作废。
       真正执行否决的是 _shape_overlap_pairs（配对命中）与 constraint_filtering
       （⓪ Overlapped Objects Removal）；本函数只给出包含率与证据，不做否决动作。

        contain(A→B) = |footprint(A) ∩ footprint(B)| / |footprint(B)|
        contain(B→A) = |footprint(A) ∩ footprint(B)| / |footprint(A)|
        ratio        = max(contain(A→B), contain(B→A))
                     = |A∩B| / min(|A|, |B|)

    —— 用户口径（2026-11-27）：任意一个 shape 对另一个 shape 的包含程度超过【对方】的 80%
       即判 Duplicate。取两方向最大值正好等价于"较小足迹被另一侧包住 ≥ 80%"，
       且与两侧尺寸差无关（大对象只包住小对象一半时，两个方向都不会到 0.80）。

    ★ 与 Arc Detection 的 fake_arc_filtering 是两件完全不同的事
      （后者在 geometric_shape_detection/arc_detection.py：判据 = "Arc 的 90% 落在某个
      满足 JSON 定义的 Ellipse 足迹内"、结论 = 删掉这条 Arc、单向包含率）。
      两者不共用函数、不共用常量、也不共用口径，不要互相替代。

    退化保护：任一侧唯一像素数 < min_unique（不是一个“形状”）→ 不判定，ratio=0，
    info["degenerate"]=True。真正的退化检出由 AND / no-position 等上游约束处理。

    返回 (ratio, info_dict)：info 含 area_a / area_b / inter / eps / unique_a / unique_b /
    degenerate / contain_a_over_b / contain_b_over_a / containment_max。
    任一点集为空 → (0.0, info)。
    """
    a = _as_points(points_a)
    b = _as_points(points_b)
    info = {"area_a": 0, "area_b": 0, "inter": 0, "eps": float(eps),
            "unique_a": 0, "unique_b": 0, "degenerate": False,
            "contain_a_over_b": 0.0, "contain_b_over_a": 0.0, "containment_max": 0.0}
    if len(a) == 0 or len(b) == 0:
        return 0.0, info
    ua = len(np.unique(np.floor(a), axis=0))
    ub = len(np.unique(np.floor(b), axis=0))
    info.update({"unique_a": int(ua), "unique_b": int(ub)})
    if ua < min_unique or ub < min_unique:
        info["degenerate"] = True
        return 0.0, info
    # 公共栅格：只覆盖两个点集的联合包围盒（外扩 eps），不依赖整幅图像的尺寸。
    lo = np.floor(np.minimum(a.min(axis=0), b.min(axis=0)) - eps - 1.0)
    hi = np.ceil(np.maximum(a.max(axis=0), b.max(axis=0)) + eps + 1.0)
    shape = (max(int(hi[1] - lo[1]) + 1, 1), max(int(hi[0] - lo[0]) + 1, 1))
    ma = _disc_footprint(a, lo, shape, eps)
    mb = _disc_footprint(b, lo, shape, eps)
    area_a, area_b = int(ma.sum()), int(mb.sum())
    info.update({"area_a": area_a, "area_b": area_b,
                 "smaller_side": "a" if area_a <= area_b else "b"})
    if area_a <= 0 or area_b <= 0:
        return 0.0, info
    inter = int(np.logical_and(ma, mb).sum())
    # 两个方向的包含率：分母分别是【对方】的足迹面积。
    contain_a_over_b = float(inter) / float(area_b)
    contain_b_over_a = float(inter) / float(area_a)
    containment_max = max(contain_a_over_b, contain_b_over_a)
    info.update({"inter": inter,
                 "contain_a_over_b": contain_a_over_b,
                 "contain_b_over_a": contain_b_over_a,
                 "containment_max": containment_max})
    return containment_max, info


def _shape_overlap_pairs(per_sub, eps=SHAPE_OVERLAP_EPS,
                         ratio=SHAPE_OVERLAP_RATIO):
    """
    【Constraint Filtering 的 Overlapped Objects Removal 判定】—— 全流程唯一一处重复判定。
    在同一个 Set 的 object 之间两两比较【检测对象足迹包含率】，返回命中阈值（>= ratio）的配对。

    判据：contain(A→B) = |A∩B| / |B|、contain(B→A) = |A∩B| / |A|，
         命中条件 = max(两个方向) >= ratio（等价于 |A∩B| / min(|A|,|B|) >= ratio）。
    参数：
      per_sub : Set 的 per_sub 列表（每项含 order / name / object_points）
      eps     : 足迹膨胀半径（像素）
      ratio   : 任一方向包含率阈值（θ=0.80）
    返回 (pairs, worst)：
      pairs = [{"i","j","name_i","name_j","ratio","inter","area_i","area_j",
                "contain_i_over_j","contain_j_over_i"} ...]（命中项）
      worst = 该 Set 内最大的包含率（含未命中的配对；无可比较配对 → 0.0）
    """
    items = [p for p in (per_sub or []) if isinstance(p, dict)]
    pairs, worst = [], 0.0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            pts_i = items[i].get("object_points")
            pts_j = items[j].get("object_points")
            r, info = overlapped_detected_object_filtering(pts_i, pts_j, eps=eps)
            worst = max(worst, r)
            if r >= ratio:
                pairs.append({"i": i, "j": j,
                              "name_i": items[i].get("name"),
                              "name_j": items[j].get("name"),
                              "ratio": float(r),
                              "inter": info["inter"],
                              "area_i": info["area_a"],
                              "area_j": info["area_b"],
                              "contain_i_over_j": info["contain_a_over_b"],
                              "contain_j_over_i": info["contain_b_over_a"]})
    return pairs, float(worst)


def _fake_lines_check(per_sub, prep, enabled=None, **metric_kw):
    """
    【Constraint Filtering 的 Fake Lines 判定】—— Set 级。

    把该 Set 里的【Line object】交给 line_detection.fake_line_filtering：
      三条 Line 两两相交、交点落在线段端点上、把一块离三条线都 >= 2ε 的空白围在中间，
      且【内部是平滑曲线（没有锐角）】（顶点外侧鼓出圆弧，更像 arc / ellipse，而不是三条直线）
      → 这三条线其实是同一个闭合环（椭圆）的三条弦 → 三条线全部剔除（该 Set 作废）。
    为什么放在 Set 级：闭合三角形需要三个 Line object 同时在场；单个 Object 的 Top-K 里
    只有"同一个对象的候选"，谈不上闭合。判定本身（含全部阈值与实测标定）在
    geometric_shape_detection/line_detection.py，本函数只做"从 per_sub 取 Line 几何"这一层适配。

    参数：
      per_sub : Set 的 per_sub（每项含 order / name / object_name / endpoints / object_points）
      prep    : prepare_image 的返回（取 pts_all 判"内部必须是空白"；缺失 → 只做几何判定）
      enabled : None → 取 LD.FAKE_LINE_FILTERING_ENABLED；False → 直接放行（A/B 用）
      **metric_kw : 透传给 fake_line_filtering 的阈值覆盖（单测用）
    返回 line_detection.fake_line_filtering 的 info（applied=True 即命中），
    另附 "n_line_objects"（参与判定的 Line object 个数）。
    """
    items = [p for p in (per_sub or []) if isinstance(p, dict)]
    lines = [{"endpoints": p.get("endpoints"),
              "name": p.get("name"),
              "order": p.get("order")}
             for p in items
             if str(p.get("object_name") or "").strip().lower() == "line"
             and p.get("endpoints") is not None]
    _, info = LD.fake_line_filtering(lines, pts_all=(prep or {}).get("pts_all"),
                                     enabled=enabled, **metric_kw)
    info["n_line_objects"] = len(lines)
    return info


def _reject_one_set(det_object_set):
    """
    【单 Set 内部的 Rejection 判定】—— 只在这一个 Set 内部的 Object 之间判定，
    与其它 Set 完全无关（Set 之间相互独立）。

    判定（任一条件命中即该 Set 被拒）：
      · AND 否决：Set 内任一 object 在该 rank 无检出
        （per_sub[k].detected=False / object_points 为空）
        → 拒该 Set，reason="object-not-detected:<name,...>"（空 Set → "empty-set"）。
    ★ 只判“有没有检出”。原来的 Visual Duplication（检测对象足迹包含率）已合并到
      constraint_filtering 的 ⓪ Overlapped Objects Removal（全流程唯一一处），
      这里不再重复执行。overlap_pairs 字段保留为空列表，以兼容旧诊断脚本。
    全部通过 → 该 Set 存活（reason="ok"）。

    参数：
      det_object_set : successfully_detected_object 产出的单个 Set
                       （含 rank / points / per_sub[ {order,name,n_inlier,object_points} ]）
    返回 dict：
      {"accepted": bool, "reason": str,
       "rank": int,
       "overlap_pairs": [],          # 已合并到 Constraint Filtering，恒为空
       "per_object": [{"order","name","n_object_points"} ...]}
    """
    per_sub = det_object_set.get("per_sub", []) or []
    per_object = [{"order": p.get("order", i),
                   "name": p.get("name", ""),
                   "n_object_points": int(p.get("n_object_points", 0))}
                  for i, p in enumerate(per_sub)]

    # AND 否决：该 Set 内任一 object 在该 rank 无检出即拒该 Set。
    #    “有没有检出”看的是【对象采样点 object_points 是否非空】（= 这个对象在原图上是否
    #    真实可见），不是 RANSAC inlier 是否非空（inlier 只是拟合证据）。
    failed = [p.get("name", "") for p in per_sub
              if (not p.get("detected"))
              or len(np.asarray(p.get("object_points", [])).reshape(-1, 2)) == 0]
    if not per_sub or failed:
        reason = "empty-set" if not per_sub else ("object-not-detected:" + ",".join(failed))
        return {"accepted": False, "reason": reason,
                "rank": det_object_set.get("rank", -1),
                "overlap_pairs": [], "per_object": per_object}

    return {"accepted": True, "reason": "ok",
            "rank": det_object_set.get("rank", -1),
            "overlap_pairs": [], "per_object": per_object}


def rejection_function(det_object_sets):
    """
    Rejection Function：对【rank-wise 组合出的 K 个 Detected Object Set】逐个在其【内部】
    对 Object 做否决判定。Set 与 Set 之间相互独立，互不影响。

    判定：
      · AND 否决：该 Set 内任一 object 在该 rank 无检出（object_points 为空）→ 拒掉该 Set。
    ★ 只判“有没有检出”。检测对象足迹包含率（Visual Duplication）已合并到
      constraint_filtering 的 ⓪ Overlapped Objects Removal（全流程唯一一处），
      本函数不再重复执行，也不会再产生 "visual-duplication:*" 的 reason。
    存活下来的 Set 进入 accepted_sets，被拒的 Set（含原因）进入 rejected_sets。

    参数：
      det_object_sets : successfully_detected_object 产出的 Set 列表（每个含 rank/points/per_sub）
    返回 dict：
      {"accepted_sets": [存活的 Detected Object Set ...],   # 原样（成功的 Set dict）便于下游 Similarity
       "rejected_sets": [{"set": 原 Set,
                          "reason": str,
                          "overlap_pairs": [],          # 已合并，恒为空
                          "per_object": [...]} ...],
       "n_total": int, "n_accepted": int, "n_rejected": int}
      —— 每个 Set 的判定明细（reason/per_object）放在 rejected_sets 中；
         accepted 的 Set 即原 Set dict，下游直接用。
    """
    det_object_sets = det_object_sets or []
    accepted_sets = []
    rejected_sets = []
    for s in det_object_sets:
        verdict = _reject_one_set(s)
        if verdict["accepted"]:
            accepted_sets.append(s)
        else:
            rejected_sets.append({"set": s,
                                  "reason": verdict["reason"],
                                  "overlap_pairs": verdict["overlap_pairs"],
                                  "per_object": verdict["per_object"]})
    return {"accepted_sets": accepted_sets,
            "rejected_sets": rejected_sets,
            "n_total": len(det_object_sets),
            "n_accepted": len(accepted_sets),
            "n_rejected": len(rejected_sets)}


def rerank_steps_by_set_coverage(prep, steps, top_k=None, eps=SIM_COVER_EPS):
    """
    按【Set-level Coverage Ratio】重排每个 Object 的 Top-K 候选。

    定义（与 visual_similarity_measurement 同口径）：
        score(candidate_i)
          = |covered(prep["pts_all"], other_objects_best ∪ candidate_i)|
            / |prep["pts_all"]|
      其中 other_objects_best = 本 Set 其余 Object 当前最佳候选的 object_points 并集。
    也就是说，排序依据是“把这一候选和其余对象合在一起后，覆盖原图前景的比例”，
    不是单个 Object 自身的 coverage_ratio。

    只使用 coverage；不使用 visible_pixels / n_object_points。
    candidate_pool 的原始顺序不变，只更新 topk / best / vote / detected。
    """
    steps = steps or []
    if not steps or prep is None:
        return steps
    image_pts = np.asarray(prep.get("pts_all", []), dtype=float).reshape(-1, 2)
    total = int(len(image_pts))
    if total <= 0:
        return steps
    if top_k is None:
        top_k = TOP_K
    top_k = int(top_k)
    if top_k <= 0:
        return steps

    # 每个 Object 的每个候选 -> 其 object_points 覆盖的原图前景 mask。
    masks = []
    for st in steps:
        pool = st.get("candidate_pool") or []
        masks.append([
            _covered_mask(image_pts, c.get("object_points"), eps=eps)
            for c in pool
        ])

    # 其余 Object 的“当前最佳候选”并集，作为每个候选的上下文。
    best_masks = []
    for i, st in enumerate(steps):
        pool = st.get("candidate_pool") or []
        best = st.get("best")
        idx = 0 if best is None else next(
            (j for j, c in enumerate(pool) if c is best), 0)
        best_masks.append(masks[i][idx] if pool else np.zeros(total, dtype=bool))

    for i, st in enumerate(steps):
        pool = st.get("candidate_pool") or []
        if not pool:
            continue
        base = np.zeros(total, dtype=bool)
        for j in range(len(steps)):
            if j != i:
                base |= best_masks[j]
        # 只按“并集覆盖原图前景点数”降序；相同覆盖时保持候选原始顺序。
        order = sorted(range(len(pool)),
                       key=lambda r: -int((base | masks[i][r]).sum()))
        top = [pool[r] for r in order[:top_k]]
        st["topk"] = top
        st["best"] = top[0] if top else None
        st["vote"] = vote_topk_detected(top)
        st["detected"] = st["vote"]["vote_detected"]
        st["set_coverage_order"] = order
    return steps


def single_rule_detection_function(img, digit_node, basic_props=None, def_index=0,
                                   eps=SIM_COVER_EPS):
    """
    Single Rule Detection Function：处理【一个 digit 子项（第 def_index 个定义）】下的全部 objects
    （JSON 中 objects 下的每个子项），并【内聚】完成 Similarity Detection，返回该定义的唯一 Probability。
    处理方式（职责分离，务必与代码一致）：
      · 逐个读取 objects 下的每一个子项（= 一个 Object）；
      · 对每个 object：拆出 (Object 名字, Properties)，传给独立的 Object Detection Function
        （detect_object_by_properties → object_detection），由它调对应检测程序，得到候选池；
        ★ 下发给 Arc 的 Ellipse 配置（parse_arc_priority_ellipse_specs：rule 自己有 Ellipse
          声明就只用声明，一个都没有才用 Ellipse 概念本身兜底）会随每个 object 一起传下去：
          Arc 检测在【自己全部候选探测完之后】用它做 Fake arc filtering
          （fake_arc_filtering：Arc 的检测对象足迹有 >= 90% 落在某个合格椭圆的足迹内
          → 剔除该 Arc，避免同一块闭合笔画被 Ellipse / Arc 各数一次）。
      · 全部 object 检测完成后，先按 Set-level Coverage Ratio（其余 Object 当前最佳候选 ∪
        本候选，覆盖原图前景的比例）重排每个 Object 的 Top-K（rerank_steps_by_set_coverage）；
      · 再 rank-wise 组合出 K 个 Detected Object Set
        （successfully_detected_object）：Set#i = { 各 object 的 Top-K[i] } —— 无条件产出 K 个，
        某个 object 在该 rank 无候选时，它在那个 Set 里记 detected=False（后面由 AND 否决剔除）；
      · 再进 Rejection Function（rejection_function）做【逐 Set】否决（Set 之间相互独立）：
          - AND 否决：该 Set 内任一 object 在该 rank 没检出 → 拒掉该 Set；
          - ★ Visual Duplication（足迹包含率 >= 85%）已合并到 Constraint Filtering 的
            ⓪ Overlapped Objects Removal，不在这里重复执行；
          - K 个 Set 全部被拒 → 该定义失败，【Probability = 0.0】；
      · 先做 Constraint Filtering（重复复现 + relations，见 constraint_filtering）过滤 Set：
            ⓪ 重复复现：Set 内任意两个 object 的检测对象足迹，任一方向包含率 >= 85% → 过滤；
           该定义 relations 里每条 predicate（inMiddle / inBetween / above / onLeft）都是硬约束，
           全部满足的 Set 才保留；no_warping_rules() 是零参数标记，永远通过；
           被过滤掉的 Set 不再参与 Similarity；
      · 再内聚调用 Visual Similarity Measurement（visual_similarity_measurement）：
          对过滤后的 Set 各算一个 visual_similarity，取【最大的那个】作为本 Single Rule Detection 的
          唯一 visual_similarity_probability（= Digit Recognition 自己的概率）。
      · 本层【不做 Concept Matching】：CM 需要整个 multi-rule（全部并列 single rule）
          的探测结果才能得到 Image ↔ Digit 的匹配概率，由 multi_rule_detection_function 在下一层
          统一调用 matching_function（入参 = multi-rule + 各条 rule 的 Set）。
          本层只负责把“本条 rule 的 Set 列表 + 各 Set 的 Visual 概率”原样交出去。
    参数：
      digit_node : Digit JSON 顶层 list（已由 vic_main.py 读取并解析，不读文件）
      basic_props: basic_concepts.json 的 properties（已由 vic_main.py 读取并解析）
      eps        : 覆盖判定半径（像素）
    返回 dict：
      {
        "prep": 预处理结果,
        "def_index": def_index,
        "steps": [每个 object 的结果（含 vote / detected / candidate_pool / topk）...],
        "single_rule": 本条 Single Rule 的定义（= first_def；供 Multi Rule Matching 一对一配对）,
        "visual_probabilities": [与 detected_object_sets 同序的 Visual Similarity 概率],
        "object_detected": bool,         # 所有 object 的 detected 取 AND（Rejection 前）
        "rejection": rejection_function 的返回（accepted / reason / overlap_pairs ...）,
        "constraint_filtering": Constraint Filtering 的汇总
                                （relations / eps / n_total / n_passed / n_rejected / checks）,
        "detected": bool,                # 整体结果 = object_detected AND rejection.accepted
                                             #            AND Constraint Filtering 仍有存活 Set
        "detected_object_sets": Constraint Filtering 后存活的 Set 列表（≤ K 个；失败时为空），
                                # 完整 K 个 Set 及各自否决原因见 "rejection"；
        "similarity": 选中的那个 Set 的 similarity 明细（含 probability / 该 Set 的 object / attribution）,
        "visual_similarity_probability": float,
                                        # ★ Digit Recognition 自己的概率 = Visual Similarity
                                        #   的覆盖率概率（K 个 Set 里最大；失败时为 0.0）
                                        #   —— 与 CM 的 matching_probability 是两回事，切勿混用；
      }
    说明：失败（预处理失败 / 某 Object 未检出 / 视觉重叠）时 probability=0.0，detected_object_sets=[]。
    """
    first_def = digit_node[def_index] if (digit_node and 0 <= def_index < len(digit_node)) else {}
    objects = first_def.get("objects", [])
    steps = []
    prep = LD.prepare_image(img)
    if prep is None:
        # 预处理失败：没有 Set 可匹配 → 本 Single Rule 的 Visual 概率 = 0.0（CM 由上层统一做）。
        return {"prep": None, "def_index": def_index, "steps": steps,
                "single_rule": first_def, "visual_probabilities": [],
                "object_detected": False, "rejection": None,
                "constraint_filtering": None,
                "detected": False, "detected_object_sets": [],
                "similarity": None, "visual_similarity_probability": 0.0}
    # 遍历 objects 下的每一个子项（每个子项对应一个 Object），逐个做 Object 检测。
    # ★ Fake arc filtering：先取出要下发的 Ellipse 配置，随每个 object 一起传下去。
    #   = rule 自己声明了 Ellipse 就用声明；一个都没声明才用 Ellipse 概念本身兜底
    #     （parse_arc_priority_ellipse_specs）—— 兜底是为了让"椭圆 ↔ 弧重复计数"在只写 Arc
    #     的 rule 上也能被拦下；但 rule 既然写了 Ellipse，就只认它的声明（概念椭圆 position
    #     全图 / radius 到 0.5，越权会误杀规则本意的弧，见 known_issues.md 18.6）。
    #   Arc 检测在全部候选探测完之后用它探测"满足 JSON 定义的椭圆"，并把
    #   "检测对象足迹有 >= AD.ARC_ELLIPSE_CONTAINMENT_RATIO（90%）落在该椭圆足迹内"的 Arc 剔除。
    ellipse_specs = parse_arc_priority_ellipse_specs(first_def, basic_props)
    for idx, obj in enumerate(objects):
        object_name, properties = split_object_block(obj)
        st = detect_object_by_properties(prep, obj, basic_props,
                                         ellipse_specs=ellipse_specs)
        st["order"] = idx
        st["object_name"] = object_name
        st["properties"] = properties
        steps.append(st)
    # 第一步收尾——所有 object 的 detected 取 AND（作为 rejection 前的基础命中标记，便于可视化）。
    # 先按 Set-level Coverage Ratio 重排各 Object 的 Top-K：
    #   score = 覆盖(其余 Object 当前最佳候选 ∪ 本候选) / 原图总前景点。
    rerank_steps_by_set_coverage(prep, steps, top_k=TOP_K)
    object_detected = bool(steps) and all(s["detected"] for s in steps)
    # ① 先 rank-wise 组合出 K 个 Detected Object Set（Set#i = 各 object 的 Top-K[i]）。
    det_object_sets = successfully_detected_object(steps, top_k=TOP_K)
    # ② Rejection Function —— 对每个 Set 在其【内部】对 Object 做否决判定（Set 之间独立）。
    rejection = rejection_function(det_object_sets)
    alive_sets = rejection["accepted_sets"]
    if not alive_sets:
        # 没有任何 Set 存活 → 本定义无可用 Set（CM 由上层统一做，这里 Visual 概率保持 0.0）。
        return {"prep": prep, "def_index": def_index, "steps": steps,
                "single_rule": first_def, "visual_probabilities": [],
                "object_detected": object_detected, "rejection": rejection,
                "constraint_filtering": None,
                "detected": False, "detected_object_sets": [],
                "similarity": None, "visual_similarity_probability": 0.0}
    # ③ Constraint Filtering（relations + 形状重复抑制 + Fake Lines）—— 位于
    #    Geometric Shape Detection 之后、Visual Similarity Measurement 之前。
    #    对存活的 K 个 Detected Object Set 逐个做：⓪ 检测对象足迹重复抑制 →
    #    ① 三条 Line 围出的闭合三角形（= 一个椭圆）剔除 → ② 该定义 relations 里的
    #    每条 predicate（硬约束，全部满足的 Set 才保留）。
    steps_by_order = {st.get("order", i): st for i, st in enumerate(steps)}
    relations = first_def.get("relations", []) or []
    cf_checks = [constraint_filtering(prep, s, steps_by_order=steps_by_order,
                                      relations=relations)
                 for s in alive_sets]
    filtered_sets = [c["object_set"] for c in cf_checks if c["passed"]]
    n_rej_shape = sum(1 for c in cf_checks
                      if str(c.get("reason", "")).startswith("overlapped-objects:"))
    n_rej_fake_lines = sum(1 for c in cf_checks
                           if str(c.get("reason", "")).startswith("fake-lines:"))
    shape_worsts = [float((c.get("shape_overlap") or {}).get("worst", 0.0))
                    for c in cf_checks]
    constraint = {
        "relations": relations,
        "eps": RELATIONS_EPS,
        "in_middle_fraction": IN_MIDDLE_FRACTION,
        "shape_overlap_eps": SHAPE_OVERLAP_EPS,
        "shape_overlap_ratio": SHAPE_OVERLAP_RATIO,
        # ① Fake Lines（三条 Line 围出的闭合三角形 = 一个椭圆）：开关与命中计数
        "fake_line_filtering": bool(LD.FAKE_LINE_FILTERING_ENABLED),
        "n_rejected_by_fake_lines": n_rej_fake_lines,
        "n_total": len(alive_sets),
        "n_rejected_by_shape": n_rej_shape,
        "shape_overlap_worst_max": max(shape_worsts) if shape_worsts else 0.0,
        "n_passed": len(filtered_sets),
        "n_rejected": len(alive_sets) - len(filtered_sets),
        "checks": cf_checks,
    }
    if not filtered_sets:
        return {"prep": prep, "def_index": def_index, "steps": steps,
                "single_rule": first_def, "visual_probabilities": [],
                "object_detected": object_detected, "rejection": rejection,
                "constraint_filtering": constraint,
                "detected": False, "detected_object_sets": [],
                "similarity": None, "visual_similarity_probability": 0.0}
    # ④ Visual Similarity Measurement：对过滤后的 Set 各算一个 visual_similarity
    #    （= 覆盖前景点 / 总前景点），取最大的作为本定义的相似度结果。
    #    ★ 这是 Digit Recognition 自己的概率（visual_similarity_probability），不是 CM 的匹配概率。
    sims = [visual_similarity_measurement(prep, s, eps=eps)
            for s in filtered_sets]
    best_sim = max(sims, key=lambda m: m["probability"]) if sims else None
    visual_probability = best_sim["probability"] if best_sim else 0.0

    return {"prep": prep, "def_index": def_index, "steps": steps,
            "single_rule": first_def, "visual_probabilities": list(sims),
            "object_detected": object_detected, "rejection": rejection,
            "constraint_filtering": constraint,
            "detected": True, "detected_object_sets": filtered_sets,
            "similarity": best_sim, "visual_similarity_probability": visual_probability}


# ================================================================
# ========  第二步：Similarity Detection（对象点集 vs 原图前景点）  ========
# ================================================================
# 【第二步的工作顺序（务必与代码一致）】
#   进入 Similarity Detection 时，手里拿到的是第一步产出的 Detected Object Set
#   （= 某定义里每个 object 各取一个 Top-K 候选后，把这些候选的 object_points【直接拼接】得到的点集；
#      该 Set 已通过 AND 否决 + Constraint Filtering 的 ⓪ 重复复现判定，并已通过 relations 过滤）。
#   ★ 这里的点集口径统一是 object_points（检测对象的采样点），不是 RANSAC inlier：
#     相似度 = “对象在图上覆盖了多少真实前景点”，被度量的必须是【对象】本身。
#   在真正算相似度【之前】，必须先做 Set 归属判定，且顺序不能颠倒：
#     ⓪ Set 归属判定（is_inlier_set）：这个 Set 是 Inlier，还是其它东西？
#        —— 只有 is_inlier_set(...) 为 True（Set 是 Inlier）才有资格进入相似度度量；
#           否则直接判定为 not inlier（Probability=0.0），不计算覆盖。
#        —— 这与第一步 object 的 AND + Rejection 是【互补的两层】：
#           第一步「Single Rule Detection 的 AND + Rejection」只看每个 Object「检测到没有 / 是否重叠」；
#           第二步的 Set 归属判定把整组 Object 当作一个 Set，再确认它「配不配叫 Inlier」
#           （每个 Object 都成功、且各自都有对象采样点、合并后非空）。
#     ① 点集【直接拼接】（np.vstack，不去重）→ 该 Set 的点集，再算覆盖。


# ================================================================
# ==========  Set 归属判定：Detected Object Set 是否为 Inlier  ==========
# ================================================================
def is_inlier_set(successfully_detected):
    """判定【Detected Object Set】是 Inlier 还是其它东西（Similarity Detection 的准入判定）。
    必须在算相似度【之前】调用：只有判定为 Inlier，Set 才有资格进入 similarity 度量。
    判定规则（全部满足才是 Inlier）：
      ① per_sub 非空                       —— 该定义确实定义了 Object；
      ② 成功的 Object 数 == 全部 Object 数 —— 即没有一个 object 失败；
      ③ 成功 Object 的点集【逐个】非空     —— 每个成功对象的 object_points 不能是空集；
      ④ 合并后的 points 至少 1 个点。
    返回 dict：{"is_inlier", "reason", "n_success", "n_total", "n_points"}
    """
    per_sub = successfully_detected.get("per_sub", []) or []
    points = successfully_detected.get("points")
    n_total = len(per_sub)
    n_success = int(successfully_detected.get("n_success", 0))
    n_points = int(len(points)) if points is not None else 0

    if n_total == 0:
        reason, ok = "empty-definition", False
    elif n_success != n_total:
        reason, ok = "some-object-failed", False
    else:
        empty_objs = [p.get("name", "") for p in per_sub
                      if p.get("detected") and p.get("n_object_points", 0) <= 0]
        if empty_objs:
            reason, ok = "empty-object-points:" + ",".join(empty_objs), False
        elif n_points == 0:
            reason, ok = "no-points", False
        else:
            reason, ok = "ok", True

    return {"is_inlier": bool(ok), "reason": reason,
            "n_success": n_success, "n_total": n_total, "n_points": n_points}


def successfully_detected_object(steps, top_k=None):
    """
    从第一步 Object Detection Function 的结果中，按【排名（rank）对齐】提取“成功检测出来的对象点集”
    —— 这一步产出的就是若干 【Detected Object Set】。
    注意：本函数只负责【拼出 Set】，不判断 Set 是否为 Inlier；Inlier 归属判定见 is_inlier_set。

    ★ 作用域约束（必须遵守）：
      steps 必须来自【同一个 Image、同一条 Single Rule（同一个 digit definition）】的
      single_rule_detection_function 调用结果 —— 即 steps 是该 definition 的 objects
      逐个检测后的列表。Set#i = { 该 rule 的每个 Object 的第 i 名候选 }；
      绝不能把不同 Single Rule / 不同 Image 的 Object 混进同一个 steps。

    ★ rank-wise 组合（K 全局统一：各 object 的 topk 至多 K 个，少于 K 时该 rank 上该 object 缺候选）：
      · 第 i 个 Detected Object Set = { 每个 object 的 Top-K[i] 候选 } 的对象采样点并集；
      · i 从 0 开始：Set#0 用各 object 的第 1 名，Set#1 用第 2 名 …… 直到 Set#(K-1)；
      · 每个 Set 内，各 object 的 object_points【直接拼接】（np.vstack，不去重）。
      ★ 为什么是 object_points 而不是 RANSAC inlier：这一层拼出来的点集往下要用于
        Set 归属判定 / 相似度覆盖 / 可视化，全部是【Object 级】度量，口径必须统一为
        “检测对象在图上采样到的点”；inlier 只是拟合证据（稀疏、受内点阈值影响）。
    调用时机：single_rule_detection_function 在 Object Detection 之后、【Rejection 之前】无条件调用本函数产出
    K 个 Set；因此这里不做“是否成功”的判定 —— 某 object 在该 rank 无候选时，它在那个 Set 里
    记 detected=False，由随后的 rejection_function（AND 否决）剔除。
    K 的取值：
      · 优先用传入的 top_k（= 全局 K）；
      · 为 None 时（健壮性兜底）取“所有 object 的 topk 长度最小值”。

    参数：
      steps  : detect_object_by_properties 的结果列表（每个含 topk / detected / order / name）
      top_k  : 全局 K。None 时取“所有 object 的 topk 长度最小值”。
    返回 list（长度 = K），每个元素是一个 Detected Object Set：
      {
        "rank": int,                                    # 该 Set 的排名（0-based）
        "points": np.ndarray (N,2),                     # 各 object 第 rank 名候选的 object_points 直接拼接（不去重）
        "per_sub": [{"order","name","n_inlier","n_object_points","detected"} ...],  # 本 Set 里每个 object 的贡献
        "n_success": int,                               # 本 Set 中贡献了非空 object_points 的 object 数
        "n_total": int,                                 # 参与本 Set 的 object 数量
      }
    """
    steps = steps or []
    if not steps:
        return []
    if top_k is None:
        lengths = [len(s.get("topk") or []) for s in steps]
        top_k = min(lengths) if lengths else 0
    top_k = int(top_k)
    if top_k <= 0:
        return []

    sets = []
    for rank in range(top_k):
        per_sub = []
        point_sets = []
        for st in steps:
            order = st.get("order", -1)
            name = st.get("name", "")
            topk = st.get("topk") or []
            cand = topk[rank] if rank < len(topk) else None
            # object 类型与该 rank 候选的开口方向（Arc 才有；供 Similarity 第一步用）。
            obj_type = st.get("object_name", st.get("object_type"))
            if cand is None or cand.get("object_points") is None:
                # 健壮性：该 rank 该 object 无贡献（候选缺失 / 检测器没给对象采样点）
                # → detected=False，object_points 为空集。
                per_sub.append({"order": order, "name": name,
                                "object_name": obj_type,
                                "n_inlier": 0, "detected": False,
                                "object_points": np.zeros((0, 2), dtype=float),
                                "n_object_points": 0,
                                "inliers": np.zeros((0, 2), dtype=float),   # 仅诊断
                                "opening_direction_deg": None,
                                # 轮廓信息（None）：供可视化画该 rank 候选的对象本体。
                                "endpoints": None, "ellipse_params": None})
                continue
            obj_pts = np.asarray(cand["object_points"], dtype=float).reshape(-1, 2)
            inls = np.asarray(cand.get("inliers", np.zeros((0, 2))),
                              dtype=float).reshape(-1, 2)
            point_sets.append(obj_pts)
            per_sub.append({"order": order, "name": name,
                            "object_name": obj_type,
                            "n_inlier": int(cand.get("n_inlier", len(inls))),
                            # ★ Object 级判定的唯一度量域（位置 / 重叠 / 相似度）：
                            #   对象采样点；为空 = 该对象在这张图上不可见 → 视为未检出。
                            "object_points": obj_pts,
                            "n_object_points": int(len(obj_pts)),
                            "detected": bool(len(obj_pts) > 0),
                            # 仅诊断/可视化：RANSAC 拟合证据，禁止用于任何判定。
                            "inliers": inls,
                            # Arc 候选的开口中心方向（数学角 y 向上，度）；非 Arc 候选无此键 → None。
                            "opening_direction_deg": cand.get("opening_direction_deg"),
                            # 轮廓信息：Line 有 endpoints；Ellipse/Arc 有 ellipse_params。
                            # 仅用于可视化（画该 rank 候选的对象本体），不参与概率计算。
                            "endpoints": cand.get("endpoints"),
                            "ellipse_params": cand.get("ellipse_params")})
        if point_sets:
            # 合并：把各 object 在第 rank 名候选的 object_points 直接拼接（不做去重）。
            points = np.vstack(point_sets)
        else:
            points = np.zeros((0, 2), dtype=float)
        n_success = sum(1 for p in per_sub if p["detected"])
        sets.append({"rank": rank, "points": points, "per_sub": per_sub,
                     "n_success": n_success, "n_total": len(per_sub)})
    return sets


def visual_similarity_measurement(prep, det_object_set, eps=SIM_COVER_EPS):
    """
    【Visual Similarity Measurement —— 属于 Single Rule Detection Function 内部】
    输入【一个】Detected Object Set，只计算【视觉相似度】：
        visual_similarity = 被对象点集覆盖的原图前景点 / 总前景点  （∈[0,1]）
    步骤（顺序不可颠倒）：
      ⓪ Set 归属判定 is_inlier_set：不是 Inlier → visual_similarity=0.0（不计算覆盖）；
      ① 是 Inlier → 用该 Set 点集与【原始图像前景点】(prep["pts_all"]) 比较，
         Visual = 被对象点集覆盖的原图前景点比例。
    ★ 覆盖率口径（与 SIM_COVER_EPS=0 配套）：object_points 已经是"距拟合几何 <= ε(1.5px) 的
      真实前景像素"，所以"被覆盖"= 该前景点【本身就在】某个对象的 ε 带足迹里
      （eps 只由 object_points 的构造提供，不再二次膨胀，否则 ε 被计两次、松拟合也能拿 1.0）。
    —— 本函数【只做 Visual Similarity】，不再包含任何 Arc Opening Direction / 加权项；
       probability 直接等于 visual_similarity。
    参数：
      prep           : prepare_image 的返回（含 pts_all）
      det_object_set : successfully_detected_object() 产出的【单个】Set（dict）
      eps            : 覆盖判定半径（像素）
    返回 dict（含中间量，便于可视化）：
      {"object": det_object_set,
       "attribution": is_inlier_set 的返回（is_inlier / reason / 计数）,
       "visual_similarity": float,               # Visual 分量（∈[0,1]）
       "probability": float,                     # = visual_similarity（not inlier → 0）
       "eps": float, "covered": int, "total": int}
    """
    attribution = is_inlier_set(det_object_set)
    image_pts = prep["pts_all"] if prep else np.zeros((0, 2), dtype=float)
    total_pts = int(len(image_pts))
    if not attribution["is_inlier"]:
        visual = 0.0
        covered = 0
    elif total_pts > 0:
        covered_mask = _covered_mask(image_pts, det_object_set["points"], eps=eps)
        covered = int(covered_mask.sum())
        visual = float(covered) / float(total_pts)
    else:
        covered = 0
        visual = 0.0

    return {
        "object": det_object_set,
        "attribution": attribution,
        "visual_similarity": visual,
        "probability": float(visual),
        "eps": eps,
        "covered": covered,
        "total": total_pts,
    }


def _pixel_keys(pts):
    """像素点集 → 整数坐标 key 集合（用于 eps=0 的“同一个像素”精确判定）。"""
    arr = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(arr) == 0:
        return set()
    return set(map(tuple, np.rint(arr).astype(np.int64).tolist()))


def _covered_mask(image_pts, object_pts, eps=SIM_COVER_EPS):
    """
    返回 image_pts 中每个点是否被对象点集“覆盖”的布尔数组（= 被并集覆盖，去重）。
    覆盖 = 该原图前景点在 eps 像素半径内，存在至少一个对象点。
    ★ eps 默认 0（SIM_COVER_EPS）：object_points 本身就是同一个 pts_all 的子集
      （"距拟合几何 <= 1.5px 的前景像素"），所以 eps=0 的含义就是"该前景点属于对象足迹"；
      换成 >0 会把对象自身的 ε 再膨胀一次，让松拟合的覆盖率虚高（见 SIM_COVER_EPS 注释）。
    ★ eps=0 走整数坐标哈希（O(N+M)）：判据正是用户定义的口径
      “Detected Object Set 里所有 Object 的像素点的并集 ÷ 原图像的前景像素点”，
      不再建 N×M 距离矩阵（老实现每个候选都建一次，是 rerank 的热点）。
    """
    image_pts = np.asarray(image_pts, dtype=float).reshape(-1, 2)
    object_pts = np.asarray(object_pts, dtype=float).reshape(-1, 2)
    if len(image_pts) == 0:
        return np.zeros(0, dtype=bool)
    if len(object_pts) == 0:
        return np.zeros(len(image_pts), dtype=bool)
    if eps <= 0.0:
        keys = _pixel_keys(object_pts)
        img_keys = np.rint(image_pts).astype(np.int64).tolist()
        return np.fromiter((tuple(p) in keys for p in img_keys),
                           dtype=bool, count=len(img_keys))
    # eps>0（仅兼容旧口径）：分块算最近距离，避免 N×M 全矩阵
    out = np.zeros(len(image_pts), dtype=bool)
    step = max(1, int(2000000 // max(1, len(object_pts))))
    for s in range(0, len(image_pts), step):
        chunk = image_pts[s:s + step]
        d2 = ((chunk[:, None, :] - object_pts[None, :, :]) ** 2).sum(-1)
        out[s:s + step] = np.sqrt(d2.min(axis=1)) <= eps
    return out



def similarity_metrics(prep, steps=None, eps=SIM_COVER_EPS, object_set=None,
                       det_object_sets=None):
    """
    【兼容/可视化包装】：Visual Similarity Measurement 的度量明细。
      本函数保留旧签名，便于可视化与外部调用：
        · det_object_sets : K 个 Detected Object Set（visual_similarity_measurement 逐个算，取 max）
                            —— 优先使用它。
        · object_set      : 单个 Set；用它只算一个 Probability。
        · steps           : 旧用法，从 steps 现算 rank-wise Set（top_k 默认取最短长度）。
    返回 dict（与 visual_similarity_measurement 一致的单 Set 结构 + 最大值），并额外附带
      "all": [K 个 Set 各自的 similarity 明细]（便于调试）。
    """
    if det_object_sets is None:
        if object_set is not None:
            det_object_sets = [object_set]
        else:
            det_object_sets = successfully_detected_object(steps or [])
    if not det_object_sets:
        # 没有 Set：返回一个 probability=0 的空结果
        m = visual_similarity_measurement(prep, {"points": np.zeros((0, 2)),
                                                 "per_sub": [], "n_success": 0,
                                                 "n_total": 0}, eps=eps)
        m["all"] = []
        return m
    per_set = [visual_similarity_measurement(prep, s, eps=eps)
               for s in det_object_sets]
    best = max(per_set, key=lambda m: m["probability"])
    best = dict(best)
    best["all"] = per_set
    return best


# ================================================================
# ======  Constraint Filtering 前置：relations 几何 / 谓词  ======
# ================================================================
# 本段只提供“度量与判定”的原子能力（位置几何量 / 对象引用解析 / 几何谓词 + 标记谓词 / 注册表），
# 真正的过滤流程在下面的 constraint_filtering 里（每个 Detected Object Set 逐条硬约束判定）。
# ------------------------------------------------------------------
# relations —— 基础几何量（把 object 的 object_points 点集换算成“位置”）
# ------------------------------------------------------------------
# 坐标系约定（与 position 配置一致）：
#   · JSON / 相对位置谓词使用【常识坐标系】：x 向右、y 向上（1.0 = 上边缘）；
#   · 点集（object_points）是【图像坐标】：x 向右、y 向下（0 = 上边缘）。
#   因此这里把点集按 crop 尺寸归一化，并把 y 翻转成常识坐标（y_cart = 1 - y_img / crop_h），
#   之后所有谓词都只在归一化常识坐标 [0,1] 上比较，与图像分辨率无关。
def _object_position(object_points, crop_h, crop_w):
    """
    把一个 object 在该 rank 的【对象采样点 object_points】换算成【归一化常识坐标】下的位置几何量。
    取点集的包围盒（bbox）作为该 object 的“开始位置 / 结束位置 / 位置”：
      · x_lo / x_hi : 归一化 x 范围（左 / 右）；span_x = x_hi - x_lo
      · y_lo / y_hi : 归一化常识坐标 y 范围（下 / 上）；span_y = y_hi - y_lo
      · cx / cy     : 包围盒中心（= 谓词里比较的“位置”）
    ★ 位置是【对象】的属性：必须用检测对象的 object_points（拟合几何 ±ε 带内的真实前景像素）
      度量；RANSAC inlier 只是拟合证据（稀疏、端点短一截），会系统性低估对象的跨度 → 禁止使用。
    参数：
      object_points : (N,2) 图像坐标点集（像素）—— 对象采样点
      crop_h / crop_w : 预处理后的裁剪图尺寸（像素），用于归一化
    返回 dict；点集为空或尺寸非法 → None（表示该 object 没有可度量的位置）。
    """
    try:
        crop_h = float(crop_h)
        crop_w = float(crop_w)
    except (TypeError, ValueError):
        return None
    if crop_h <= 0.0 or crop_w <= 0.0:
        return None
    pts = np.asarray(object_points if object_points is not None else [],
                     dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return None
    x = pts[:, 0] / crop_w
    y = 1.0 - pts[:, 1] / crop_h          # 图像坐标 y 向下 → 常识坐标 y 向上
    x_lo, x_hi = float(x.min()), float(x.max())
    y_lo, y_hi = float(y.min()), float(y.max())
    return {
        "n_points": int(len(pts)),
        "x_lo": x_lo, "x_hi": x_hi, "span_x": x_hi - x_lo,
        "y_lo": y_lo, "y_hi": y_hi, "span_y": y_hi - y_lo,
        "cx": (x_lo + x_hi) / 2.0, "cy": (y_lo + y_hi) / 2.0,
    }


def _center_on(g, axis):
    """object 在某个轴上的“位置”（包围盒中心坐标）。"""
    return g["cx"] if axis == "x" else g["cy"]


def _extent_on(g, axis):
    """object 在某个轴上的 [lo, hi] 范围。"""
    return (g["x_lo"], g["x_hi"]) if axis == "x" else (g["y_lo"], g["y_hi"])


def _main_axis_of(g):
    """
    obj 的【主轴】= 包围盒跨度更长的那条轴（"x" / "y"）。

    · 用于 inMiddle 的缺省比较轴（定义原文：the axis is obj_2's main axis by default,
      the longer of x / y）；
    · 两轴跨度完全相同（正方形，含两个点退化成的 0 跨度）→ 无法分主次，返回 None，
      由调用方按“两轴任一”处理。
    """
    span_x, span_y = g["span_x"], g["span_y"]
    if abs(span_x - span_y) <= 1e-12:
        return None
    return "x" if span_x > span_y else "y"


def _normalize_middle_axis(raw, default=None):
    """
    把 inMiddle 的比较轴统一成 "x" / "y" / default（auto）。

    允许值（大小写不敏感）：
      · "x" / "horizontal" / "h" → "x"
      · "y" / "vertical" / "v"   → "y"
      · "auto" / "main" / "main-axis" / "main_axis" / "obj_2-main" → default
    非法值 → ValueError（配置 bug，绝不静默退回主轴）。
    """
    if raw is None:
        return default
    axis = str(raw).strip().lower()
    if axis in ("auto", "main", "main-axis", "main_axis", "obj_2-main"):
        return default
    aliases = {"x": "x", "horizontal": "x", "h": "x",
               "y": "y", "vertical": "y", "v": "y"}
    if axis not in aliases:
        raise ValueError(
            f"relations 参数 axis 必须是 'x' / 'y'（或 horizontal / vertical / auto）: {raw!r}")
    return aliases[axis]


# ------------------------------------------------------------------
# relations —— 对象引用解析（JSON 里的 "Line_2" / "Arc" → steps 的 order）
# ------------------------------------------------------------------
# relations 里用 obj_1 / obj_2 / obj_3 引用 object，引用写法按以下优先级解析：
#   ① 完整 object 描述（"object description"，如 "vertical_mid horizontal Line_2"）精确匹配；
#   ② 描述中的词元（如 "Line_2"、"Arc"）匹配；
#   ③ “类型 + 序号”（如 "Line_2" → 第 2 个 Line 对象）；
#   ④ 该类型在定义中【唯一】时允许直接用类型名（"Arc"）引用。
# 解析失败属于【配置 bug】（引用了不存在的 object），由调用方 raise ValueError，绝不静默放行。
_OBJECT_REF_TOKEN_RE = re.compile(r"^([A-Za-z]+)_(\d+)$")


def _step_description(step):
    """object 的完整描述（detect_object_by_properties 把 JSON 的 object description 存进 name）。"""
    return str((step or {}).get("name") or (step or {}).get("object description") or "")


def _step_object_type(step):
    """object 的类型（"Line" / "Ellipse" / "Arc"）。"""
    step = step or {}
    return str(step.get("object_name") or step.get("object_type") or "")


def _resolve_object_order(steps_by_order, ref):
    """
    把 relations 里的对象引用（obj_1/obj_2/obj_3）解析成该 object 的 order。
    参数：
      steps_by_order : {order: step} 映射（step 含 name / object_name；也可直接传 per_sub 条目）
      ref            : 引用字符串，如 "Line_2" / "Arc" / 完整描述
    返回 order（int）；无法唯一解析 → None。
    """
    if not steps_by_order or ref is None:
        return None
    ref_s = str(ref).strip()
    if not ref_s:
        return None
    ref_l = ref_s.lower()
    steps = sorted(((int(o), st) for o, st in steps_by_order.items()), key=lambda t: t[0])

    # ① 完整描述精确匹配（忽略大小写）
    for order, st in steps:
        if _step_description(st).lower() == ref_l:
            return order
    # ② 描述里的词元匹配（"vertical_mid horizontal Line_2" → "Line_2"）
    for order, st in steps:
        if ref_l in [t.lower() for t in _step_description(st).split()]:
            return order
    # ③ 类型 + 序号（"Line_2" → 按定义顺序的第 2 个 Line）
    m = _OBJECT_REF_TOKEN_RE.match(ref_s)
    if m:
        typ, idx = m.group(1).lower(), int(m.group(2))
        same = [o for o, st in steps if _step_object_type(st).lower() == typ]
        if 1 <= idx <= len(same):
            return same[idx - 1]
    # ④ 该类型唯一时才允许直接用类型名
    same = [o for o, st in steps if _step_object_type(st).lower() == ref_l]
    if len(same) == 1:
        return same[0]
    return None


# ------------------------------------------------------------------
# relations —— 几何谓词（硬约束：不满足即过滤掉该 Set）+ no_warping_rules 标记
# ------------------------------------------------------------------
# 每个谓词签名为 fn(args[, eps][, middle][, axis]) -> (passed, detail)：
#   args   : 按 JSON 中 obj_1 / obj_2 / obj_3 顺序排好的位置几何量（_object_position 的返回）
#   eps    : above / onLeft / inBetween 的边界重叠容差（默认 RELATIONS_EPS = 0.12，
#            可由 relation 条目的 "eps" 覆盖）；inMiddle 没有 eps
#   middle : inMiddle 的居中带宽度比例（默认 0.5 = [0.25, 0.75]）
#   axis   : inMiddle 的强制比较轴（缺省 obj_2 主轴）
#   detail : 便于调试的中间量（比较轴 / 被比较的位置值 / 允许区间）
def _pred_in_middle(args, middle=IN_MIDDLE_FRACTION, axis=None):
    """
    inMiddle(obj_1, obj_2)：obj_1 的完整区间必须【落入】obj_2 的居中带。

    与 inBetween(obj_1, obj_2, obj_3) 的主要区别是【参数个数 / 比较对象】：
      · inMiddle 只把 obj_1 与 obj_2 这一个参照对象的坐标比较；
      · inBetween 把 obj_1 同时与 obj_2、obj_3 两个参照对象的坐标比较。

    几何判定（度量域 = 检测对象 object_points 的归一化包围盒）：
      · 比较轴：★ 缺省只判 obj_2 的【主轴】（包围盒跨度更长的那条轴，x / y；
        obj_2 两轴跨度完全相等时无法分主次 → 两轴任一满足即通过）；
        JSON relation 的 "axis" 可强制指定 x / y（"auto" = 回到主轴缺省）。
      · 在选定的比较轴（缺省 = obj_2 主轴）上判“区间包含”：
        obj_1 的完整区间落在 obj_2 的居中带内；
      · middle：obj_2 的包围矩形收窄到其居中带
            [lo + (0.5-middle/2)·span, lo + (0.5+middle/2)·span]
        （默认 0.5 → [0.25, 0.75] × span，即定义原文的默认中间带；
        0.7 = 中间 70%；1.0 = 整块 span）；
      · ★ 不额外放宽 ε：居中带边界就是判定边界；
      · 判定用【完整区间】而不是中心：中心在带内但两端伸出带外的 Set 必须被拒。
    """
    g1, g2 = args
    forced = _normalize_middle_axis(axis, None)
    if forced is not None:
        axes, axis_source = [forced], "json"
    else:
        main = _main_axis_of(g2)
        if main is None:
            axes, axis_source = ["x", "y"], "obj_2-main-tie"
        else:
            axes, axis_source = [main], "obj_2-main"
    checks = []
    for ax in axes:
        lo, hi = _extent_on(g2, ax)
        span = hi - lo
        if span <= 0.0:
            checks.append({"axis": ax, "axis_source": axis_source, "span": span,
                           "passed": False,
                           "reason": f"obj_2-has-no-extent-on-{ax}"})
            continue
        obj_lo, obj_hi = _extent_on(g1, ax)
        half = middle / 2.0
        band_lo = lo + (0.5 - half) * span
        band_hi = lo + (0.5 + half) * span
        ok = bool(band_lo <= obj_lo and obj_hi <= band_hi)
        checks.append({"axis": ax, "axis_source": axis_source,
                       "obj_1_interval": [obj_lo, obj_hi],
                       "center_obj_1": _center_on(g1, ax),
                       "band": [band_lo, band_hi],
                       "extent_obj_2": [lo, hi], "span": span,
                       "middle": middle, "passed": ok})
        if ok:
            return True, {"checks": checks, "axis": ax,
                          "axis_source": axis_source, "middle": middle}
    return False, {"checks": checks, "axis": None,
                   "axis_source": axis_source, "middle": middle,
                   "reason": "no-axis-satisfied"}


def _pred_in_between(args, eps=RELATIONS_EPS):
    """
    inBetween(obj_1, obj_2, obj_3)：obj_1 必须位于 obj_2 与 obj_3 之间。

    与 inMiddle(obj_1, obj_2) 的主要区别是【参数个数 / 比较对象】：
      · inMiddle 只把 obj_1 与 obj_2 一个参照对象的坐标比较；
      · inBetween 把 obj_1 同时与 obj_2、obj_3 两个参照对象的坐标比较
        （obj_1 落在 obj_2 / obj_3 之间）。

    几何判定（度量域 = 检测对象 object_points 的归一化包围盒）：
      · 逐轴判：★ x 轴或 y 轴，任一轴满足即通过（定义原文：“沿 x 或 y 哪条轴满足都算”）；
      · 该轴上两个参照对象必须分离（或相切）：hi(obj_2) <= lo(obj_3)，或
        hi(obj_3) <= lo(obj_2)；参照对象在该轴重叠 → 该轴没有“之间”可言，跳过；
      · 设该轴左侧参照对象的右边界为 left_edge、右侧参照对象的左边界为 right_edge；
        obj_1 的完整区间必须落在两者之间，两端各允许 ε 重叠：
            lo(obj_1) >= left_edge - ε
            hi(obj_1) <= right_edge + ε
      · ★ 没有“居中带”概念，也不使用 middle；
      · 两轴都不能满足 → 不通过（detail.axis=None）。
    """
    g1, g2, g3 = args
    checks = []
    for ax in ("x", "y"):
        lo2, hi2 = _extent_on(g2, ax)
        lo3, hi3 = _extent_on(g3, ax)
        if hi2 <= lo3:
            left_edge, right_edge = hi2, lo3
            orientation = "obj_2-left_obj_3-right"
        elif hi3 <= lo2:
            left_edge, right_edge = hi3, lo2
            orientation = "obj_3-left_obj_2-right"
        else:
            checks.append({"axis": ax,
                           "obj_2_interval": [lo2, hi2], "obj_3_interval": [lo3, hi3],
                           "passed": False,
                           "reason": f"obj_2-obj_3-overlap-on-{ax}"})
            continue
        # 两个参照对象在该轴上退化成同一点（或相切于零跨度）→ 没有“之间”的区间。
        if right_edge <= left_edge:
            checks.append({"axis": ax,
                           "obj_2_interval": [lo2, hi2], "obj_3_interval": [lo3, hi3],
                           "left_edge": left_edge, "right_edge": right_edge,
                           "passed": False,
                           "reason": f"obj_2-obj_3-no-span-between-on-{ax}"})
            continue
        lo1, hi1 = _extent_on(g1, ax)
        left_gap = lo1 - left_edge
        right_gap = right_edge - hi1
        ok = bool(left_gap >= -eps and right_gap >= -eps)
        checks.append({"axis": ax,
                       "obj_1_interval": [lo1, hi1],
                       "obj_2_interval": [lo2, hi2], "obj_3_interval": [lo3, hi3],
                       "orientation": orientation,
                       "left_edge": left_edge, "right_edge": right_edge,
                       "left_gap": left_gap, "right_gap": right_gap,
                       "eps": eps, "passed": ok})
        if ok:
            return True, {"checks": checks, "axis": ax, "eps": eps}
    return False, {"checks": checks, "axis": None, "eps": eps,
                   "reason": "no-axis-satisfied"}


def _pred_above(args, eps):
    """
    above(obj_1, obj_2)：obj_1 必须在 obj_2 的【上方】。

    坐标系：平面直角坐标系，原点在图像左下角，x 向右、y 向上。
    判定（只比较 y 轴，不看 x；度量域 = 检测对象 object_points 的归一化包围盒）：
      · 比较两个【完整矩形】的 y 边界：obj_1 的最低点不低于 obj_2 的最高点，
        允许最多 ε 的重叠（Cartesian 坐标 y 向上）：
              gap = y_lo(obj_1) - y_hi(obj_2)，判定 gap >= -ε；
      · 不再比较中心，也不再使用“参照中心”作为边界；ε 默认 0.12（12% 图像高度）。
    """
    g1, g2 = args
    lo1, hi1 = _extent_on(g1, "y")
    lo2, hi2 = _extent_on(g2, "y")
    gap = lo1 - hi2
    passed = bool(gap >= -eps)
    gap_center = g1["cy"] - g2["cy"]          # 仅保留为诊断信息，不参与判定
    return passed, {"gap": gap, "gap_extent": gap,
                    "gap_center": gap_center, "tolerance": eps,
                    "obj_1_interval": [lo1, hi1],
                    "obj_2_interval": [lo2, hi2],
                    "obj_1_low": lo1, "obj_2_high": hi2,
                    "cy_obj_1": g1["cy"], "cy_obj_2": g2["cy"]}


def _pred_no_warping_rules(args=None, eps=None):
    """
    no_warping_rules()：零参数 relation，不是几何硬约束。★ 已弃用（2026-12-05）。

    该标记已从 Basic Concept Definitions 与 knowledge_base/ 下全部 JSON 中移除，
    这里保留它只为让旧 JSON 仍能通过 Constraint Filtering（永远通过）。

    历史语义（仅旧 JSON 生效）：作为 CM 的【相似度切换标记】——该 single rule 一旦含此
    relation，Rule Similarity 恒等于 1.0，Total 仍用原公式 α·Visual + (1-α)·Rule
    （α 仍生效）。新 KB 用「没有可连续计算的项 → Rule Similarity 默认 1.0」替代，
    见 concept_matching._rule_similarity。
    """
    return True, {"marker": "no_warping_rules",
                  "semantics": "rule-similarity=1.0",
                  "deprecated": True}


def _pred_on_left(args, eps):
    """
    onLeft(obj_1, obj_2)：obj_1 必须在 obj_2 的【左边】。

    坐标系：平面直角坐标系，原点在图像左下角，x 向右、y 向上。
    判定（只比较 x 轴，不看 y；度量域 = 检测对象 object_points 的归一化包围盒）：
      · 比较两个【完整矩形】的 x 边界：obj_1 的最右点不越过 obj_2 的最左点，
        允许最多 ε 的重叠：
              gap = x_lo(obj_2) - x_hi(obj_1)，判定 gap >= -ε；
      · 不再比较中心，也不再使用“参照中心”作为边界；ε 默认 0.12（12% 图像宽度）。
    """
    g1, g2 = args
    lo1, hi1 = _extent_on(g1, "x")
    lo2, hi2 = _extent_on(g2, "x")
    gap = lo2 - hi1
    passed = bool(gap >= -eps)
    gap_center = g2["cx"] - g1["cx"]          # 仅保留为诊断信息，不参与判定
    return passed, {"gap": gap, "gap_extent": gap,
                    "gap_center": gap_center, "tolerance": eps,
                    "obj_1_interval": [lo1, hi1],
                    "obj_2_interval": [lo2, hi2],
                    "obj_1_high": hi1, "obj_2_low": lo2,
                    "cx_obj_1": g1["cx"], "cx_obj_2": g2["cx"]}


# 谓词注册表：键为小写谓词名（允许的别名一并列出），值为 (实现函数, 参数个数)。
# 与 basic_concepts.json 的 "relations" 定义严格对应：
#   inMiddle(obj_1, obj_2) / inBetween(obj_1, obj_2, obj_3) / above(obj_1, obj_2) /
#   onLeft(obj_1, obj_2) / no_warping_rules()
_RELATIONS_PREDICATES = {
    "inmiddle": (_pred_in_middle, 2), "in_middle": (_pred_in_middle, 2),
    "inbetween": (_pred_in_between, 3), "in_between": (_pred_in_between, 3),
    "above": (_pred_above, 2),
    "onleft": (_pred_on_left, 2), "on_left": (_pred_on_left, 2),
    # 零参数标记：永远通过；只把该 rule 的 Rule Similarity 固定为 1.0。
    "no_warping_rules": (_pred_no_warping_rules, 0),
    "nowarpingrules": (_pred_no_warping_rules, 0),
}
# inMiddle 的“居中带宽度（middle）/ 强制轴（axis）/ 容差（eps）”
# 由 JSON relations 决定；缺省 = obj_2 主轴（两轴跨度相等时退回任一轴）、
# 居中带 [0.25, 0.75]（middle = 0.5），且不再有 eps。
# above / onLeft / inBetween 的默认 eps 均为 0.12，可由 relation 的 "eps" 覆盖。
_IN_MIDDLE_PREDICATE_KEYS = ("inmiddle", "in_middle")
_IN_BETWEEN_PREDICATE_KEYS = ("inbetween", "in_between")
# 居中带宽度（仅 inMiddle）在 JSON relation 条目里可用的键名（按优先级）。
_MIDDLE_KEYS = ("middle", "middle_fraction", "middle_ratio", "middle_percent")
# inMiddle 强制单轴在 JSON relation 条目里可用的键名（按优先级）。
_MIDDLE_AXIS_KEYS = ("axis", "middle_axis")
# 谓词参数在 relations 条目里的键名（按顺序）
_RELATIONS_ARG_KEYS = ("obj_1", "obj_2", "obj_3")


# ================================================================
# ==========  Constraint Filtering（relations）  ==========
# ================================================================
def _describe_objects(steps_by_order):
    """列出定义中全部 object 的描述（仅用于配置错误信息）。"""
    steps = sorted(((int(o), st) for o, st in (steps_by_order or {}).items()),
                   key=lambda t: t[0])
    return [(_step_description(st) or _step_object_type(st)) for _, st in steps]


def _format_relations_failure(check):
    """把一条失败的谓词检查格式化成 reason 片段，如 inMiddle(Line_2,Line_3):not-satisfied。"""
    refs = ",".join(str(v) for v in check.get("refs", []) if v is not None)
    fail = check.get("fail") or "not-satisfied"
    return f"{check.get('predicate', '?')}({refs}):{fail}"


def _relation_number(item, key, default):
    """读取 relation 条目的数值参数（缺省用 default）；非法 → ValueError。"""
    value = item.get(key)
    if value is None:
        value = default
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"relations 参数 {key} 必须是数值: {item.get(key)!r}")
    if value < 0.0:
        raise ValueError(f"relations 参数 {key} 不能为负: {value}")
    return value


def _relation_middle_fraction(item, default=IN_MIDDLE_FRACTION):
    """读取 inMiddle 的居中带宽度比例：0~1 为宽度占参照跨度的比例
    （0.5 = [0.25, 0.75]，0.7 = 中间 70%，1.0 = 整块跨度），>1 视为百分数（70 → 70%）。"""
    raw = None
    for key in _MIDDLE_KEYS:
        if item.get(key) is not None:
            raw = item.get(key)
            break
    if raw is None:
        raw = default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"relations 参数 middle 必须是数值: {raw!r}")
    if value > 1.0:
        value /= 100.0
    if not (0.0 < value <= 1.0):
        raise ValueError(
            f"relations 参数 middle 必须在 (0,1] 比例或 (0,100] 百分数内: {raw!r}")
    return value


def _relation_axis(item, default=None):
    """
    读取 inMiddle 的强制比较轴：JSON relation 的 "axis"（也接受 "middle_axis"）。
    缺省（未指定 / "auto"）返回 default = None，表示使用 obj_2 的主轴
    （两轴跨度相等时两轴任一满足即通过）。

    允许值见 _normalize_middle_axis；缺省返回 default；非法值 → ValueError。
    """
    raw = None
    for key in _MIDDLE_AXIS_KEYS:
        if item.get(key) is not None:
            raw = item.get(key)
            break
    return _normalize_middle_axis(raw, default=default)


def constraint_filtering(prep, det_object_set, steps_by_order=None,
                         relations=None, eps=RELATIONS_EPS,
                         in_middle_fraction=IN_MIDDLE_FRACTION,
                         shape_overlap_eps=SHAPE_OVERLAP_EPS,
                         shape_overlap_ratio=SHAPE_OVERLAP_RATIO,
                         fake_line_enabled=None):
    """
    【Constraint Filtering —— 检测对象重复复现抑制 + Fake Lines + relations 过滤】

    位于 Geometric Shape Detection 之后、Visual Similarity Measurement 之前。
    作用对象：单个 Detected Object Set（各 object 在该 rank 的 object_points 点集 + per_sub 属性）。
    目的：过滤掉 (a) 重复复现了同一块笔画的 Set、(b) 三条 Line 其实围出同一个椭圆的 Set、
          (c) 对象相对位置不合理的 Set。

    ★ 判定顺序（先重复复现 / 几何自洽，后相对位置）：
      ⓪ Overlapped Objects Removal（全流程唯一一处）：Set 内任意两个 object 的
         【检测对象足迹】包含率
             contain(A→B) = |A∩B| / |B|，contain(B→A) = |A∩B| / |A|
             ratio = max(两个方向) = |A∩B| / min(|A|,|B|)
         （eps = SHAPE_OVERLAP_EPS）>= SHAPE_OVERLAP_RATIO（θ=0.80）即判
         “同一块笔画被两个 object 各自复现了一次”→ 抑制该 Set，reason="overlapped-objects:..."。
         这一步【与 relations 无关】：即使该定义没有配置 relations，也要做（重复复现本身非法）。
         ★ 2026-11-27 起 Rejection Function 不再做同一判定（原本两处调用同一函数、同一阈值，
           而 Rejection 先跑 → 这里那一遍恒为空，属纯重复计算）。
      ① Fake Lines（三条 Line 围出的闭合三角形 = 一个椭圆）：
         Set 里【三条 Line】两两相交、交点落在三条线段端点上（闭合）、且把一块离三条线都
         >= 2ε 的空白围在中间 → 这三条线不是三条直线，而是同一个闭合环（椭圆）的三条弦
         （0/6/8/9 被拆成三条线的典型误检）→ 三条线全部剔除，reason="fake-lines:..."。
         判据与实测标定全部在 geometric_shape_detection/line_detection.py 的
         fake_line_filtering / closed_triangle_metrics 里（纯几何，不读 JSON）。
         ★ 只有 Line object 参与；Set 里 Line 不足三条（或候选没给 endpoints）→ 不判定。
      ② relations：每条 predicate 都是【硬约束】，必须【全部满足】；
         任一 predicate 不满足 → passed=False，该 Set 被过滤掉（不进入 Similarity）。
      ★ 度量域统一为【检测对象】：_object_position 只用 per_sub 的 object_points
        （Detected Object 的采样点），RANSAC inlier 一律不参与任何判定。

    relations 支持的谓词（与 basic_concepts.json 的 relations 定义一一对应）：
      · inMiddle(obj_1, obj_2)         —— obj_1 的完整区间落入 obj_2 的居中带：
                                            只判 obj_2 的【主轴】（x / y 里跨度更长的
                                            那条；两轴等长时两轴任一），默认居中带
                                            [0.25, 0.75] × obj_2 在该轴的跨度
                                            （middle=0.5），不额外放宽 ε；"axis" 可强制
                                            只判某一轴。
      · inBetween(obj_1, obj_2, obj_3) —— obj_1 在 obj_2 与 obj_3 之间：
                                            在 x 轴或 y 轴上（★ 任一轴满足即通过），
                                            该轴上两个参照对象必须分离（或相切），
                                            obj_1 在该轴上的【完整区间】落在两者相对的
                                            边界之间，两端各允许 ε 重叠；没有居中带，
                                            也不使用 "middle"。
                                            与 inMiddle 的主要区别是参数个数 / 比较对象：
                                            inMiddle 只与 obj_2 比较，inBetween 与 obj_2、obj_3 比较。
      · above(obj_1, obj_2)            —— obj_1 在 obj_2 上方：只比较 y 轴的两个完整矩形：
                                            y_lo(obj_1) - y_hi(obj_2) >= -ε
                                            （obj_1 的最低点不低于 obj_2 的最高点，
                                             允许 ε 重叠；平面直角坐标系，原点在左下角，y 向上）。
      · onLeft(obj_1, obj_2)           —— obj_1 在 obj_2 左边：只比较 x 轴的两个完整矩形：
                                            x_lo(obj_2) - x_hi(obj_1) >= -ε
                                            （obj_1 的最右点不越过 obj_2 的最左点，
                                             允许 ε 重叠）。
      · no_warping_rules()              —— ★ 已弃用（2026-12-05，KB 已无 rule 使用）：零参数标记，
                                            不是几何约束 → 永远通过；仅旧 JSON 让它把该 rule 的
                                            Rule Similarity 恒等于 1.0（Total 仍按 α 加权）。
    容错：above / onLeft / inBetween 可用 "eps" 覆盖容差（默认 RELATIONS_EPS = 0.12）；
          inMiddle 可用 "middle" 描述居中带宽度占参照跨度的比例（0~1，> 1 视为百分数，
          如 70 = 中间 70%；默认 0.5 = [0.25, 0.75]），不再使用 eps；
          inMiddle 还可用 "axis"（x / y / horizontal / vertical / auto）强制只判某一轴，
          缺省 = obj_2 主轴（两轴跨度相等时两轴任一）。各谓词的具体含义见对应谓词函数
          （_pred_in_middle / _pred_in_between / _pred_above / _pred_on_left /
          _pred_no_warping_rules）。

    参数：
      prep           : prepare_image 的返回（含 crop_h / crop_w，用于把点集归一化到 [0,1]）
      det_object_set : 单个 Detected Object Set（含 rank / points / per_sub）
      steps_by_order : {order: step} 映射（step 含 name / object_name，用于解析对象引用）；
                       缺省时退回用 Set 自己的 per_sub 解析
      relations      : 该定义的 relations 列表（JSON 的 "relations" 已解析，形如
                       [{"predicate": "inMiddle", "obj_1": "Line_2", "obj_2": "Line_3",
                         "middle": 0.7, "eps": 0.12, "axis": "y"}]）
      eps            : 除 inMiddle 外其他谓词的默认容错系数 ε
      in_middle_fraction : inMiddle 的默认居中带宽度比例（可被 relation 的 "middle" 覆盖；
                       0.5 = [0.25, 0.75] 居中带，0.7 = 居中 70%，1.0 = 整块跨度）
                       （比较轴由 relation 的 "axis" 指定；缺省 obj_2 主轴）
      shape_overlap_eps   : 足迹膨胀半径（像素），缺省 SHAPE_OVERLAP_EPS
      shape_overlap_ratio : 任一方向包含率阈值（θ=0.80），缺省 SHAPE_OVERLAP_RATIO
      fake_line_enabled   : ① Fake Lines 的开关；None → 取 line_detection.FAKE_LINE_FILTERING_ENABLED
    返回 dict：
      {"passed": bool, "reason": str, "rank": int,
       "checks": [{"predicate","refs","orders","passed","detail"} ...],  # 每条谓词的判定明细
       "shape_overlap": {"eps","ratio","worst","pairs"},  # ⓪ 明细（worst=Set 内最大包含率）
       "fake_lines": {见 line_detection.fake_line_filtering 的 info},  # ① 明细
       "object_set": 原 Set}
      reason：全部通过 → "ok"；未配置 relations → "no-relations"；
              形状重复 → "overlapped-objects:<name_i>&<name_j>=<ratio>;..."；
              Fake Lines → "fake-lines:closed-triangle:<label_a>&<label_b>&<label_c>;..."；
              位置失败 → "relations:<predicate>(<obj>):<原因>;..."。
    异常：relations 中出现未定义的 predicate、引用了定义中不存在的 object、
          或 middle / eps / axis 参数非法 → raise ValueError（属于配置 bug，绝不静默放行）。
    """
    det_object_set = det_object_set if isinstance(det_object_set, dict) else {}
    relations = relations or []
    per_sub = det_object_set.get("per_sub", []) or []
    rank = det_object_set.get("rank", -1)

    # ① Fake Lines 的明细先算出来（纯几何、代价可忽略），但【拒绝的优先顺序】仍是
    #    ⓪ 重复复现 → ① 闭合三角形（先重复复现，reason 才有确定含义）。
    fake_lines = _fake_lines_check(per_sub, prep, enabled=fake_line_enabled)

    # ==========================================================
    # ⓪ Overlapped Objects Removal（先于 relations；无 relations 也要判）
    # ==========================================================
    shape_pairs, shape_worst = _shape_overlap_pairs(
        per_sub, eps=shape_overlap_eps, ratio=shape_overlap_ratio)
    shape_info = {"eps": float(shape_overlap_eps),
                  "ratio": float(shape_overlap_ratio),
                  "worst": float(shape_worst),
                  "pairs": shape_pairs}
    if shape_pairs:
        return {"passed": False,
                "reason": "overlapped-objects:" + ";".join(
                    f"{p['name_i']}&{p['name_j']}={p['ratio']:.2f}"
                    for p in shape_pairs),
                "rank": rank, "checks": [], "shape_overlap": shape_info,
                "fake_lines": fake_lines, "object_set": det_object_set}

    # ==========================================================
    # ① Fake Lines（三条 Line 围出的闭合三角形 = 一个椭圆；无 relations 也要判）
    # ==========================================================
    if fake_lines.get("applied"):
        return {"passed": False,
                "reason": "fake-lines:closed-triangle:" + ";".join(
                    "&".join(r.get("labels") or [])
                    for r in (fake_lines.get("rejected") or [])),
                "rank": rank, "checks": [], "shape_overlap": shape_info,
                "fake_lines": fake_lines, "object_set": det_object_set}

    # relations 为空 → 该定义没有任何相对位置约束 → 一律通过。
    if not relations:
        return {"passed": True, "reason": "no-relations", "rank": rank,
                "checks": [], "shape_overlap": shape_info,
                "fake_lines": fake_lines, "object_set": det_object_set}

    # 未传 steps_by_order 时退回用 Set 自己的 per_sub（含同样的 name / object_name）。
    if steps_by_order is None:
        steps_by_order = {p.get("order", i): p for i, p in enumerate(per_sub)}

    # 没有图像尺度就无法把点集归一化 → 无法度量位置，不能静默放行。
    try:
        crop_h = float((prep or {}).get("crop_h", 0.0))
        crop_w = float((prep or {}).get("crop_w", 0.0))
    except (TypeError, ValueError):
        crop_h = crop_w = 0.0
    if crop_h <= 0.0 or crop_w <= 0.0:
        return {"passed": False, "reason": "no-image-scale", "rank": rank,
                "checks": [], "shape_overlap": shape_info,
                "fake_lines": fake_lines, "object_set": det_object_set}

    # 每个 object 在该 rank 的位置几何量（order → 几何量；该 object 无 object_points → None）
    # ★ 位置是对象属性 → 只用【对象采样点 object_points】；RANSAC inlier 不参与。
    geoms = {p.get("order", i): _object_position(p.get("object_points"), crop_h, crop_w)
             for i, p in enumerate(per_sub)}

    checks = []
    for item in relations:
        if not isinstance(item, dict):
            raise ValueError(f"relations 条目非法（应为 dict）: {item!r}")
        pred_name = str(item.get("predicate", "")).strip()
        entry = _RELATIONS_PREDICATES.get(pred_name.lower())
        if entry is None:
            raise ValueError(
                f"未定义的 relations predicate: {pred_name!r}；"
                f"可用: {sorted(set(_RELATIONS_PREDICATES))}"
                f"（见 basic_concepts.json 的 relations）")
        fn, arity = entry
        arg_keys = _RELATIONS_ARG_KEYS[:arity]
        refs = [item.get(k) for k in arg_keys]
        orders = [_resolve_object_order(steps_by_order, r) for r in refs]
        check = {"predicate": pred_name, "refs": refs, "orders": orders}

        # 引用解析失败 = 配置 bug（引用了定义中不存在的 object）→ 直接报错。
        bad_refs = [str(r) for r, o in zip(refs, orders) if r is None or o is None]
        if bad_refs:
            raise ValueError(
                f"relations 谓词 {pred_name} 引用了定义中不存在的 object: {bad_refs}；"
                f"定义中的 object: {_describe_objects(steps_by_order)}")

        args = [geoms.get(o) for o in orders]
        # 该 rank 下某 object 没有 object_points（没有可度量的位置）→ 位置关系无法满足 → 不通过。
        no_pos = [str(r) for r, g in zip(refs, args) if g is None]
        if no_pos:
            check.update({"passed": False,
                          "fail": "object-has-no-position:" + ",".join(no_pos)})
            checks.append(check)
            continue

        # above / onLeft / inBetween 可用 "eps" 覆盖容差；inMiddle 没有 eps，
        # 可用 "middle" 覆盖居中带宽度、用 "axis" 强制只判某一轴。
        pred_key = pred_name.lower()
        is_middle = pred_key in _IN_MIDDLE_PREDICATE_KEYS
        is_between = pred_key in _IN_BETWEEN_PREDICATE_KEYS
        if is_middle:
            middle = _relation_middle_fraction(item, default=in_middle_fraction)
            axis = _relation_axis(item, default=None)
            ok, detail = fn(args, middle=middle, axis=axis)
            check.update({"passed": bool(ok), "detail": detail,
                          "middle": middle, "axis": detail.get("axis")})
        elif is_between:
            pred_eps = _relation_number(item, "eps", eps)
            ok, detail = fn(args, pred_eps)
            check.update({"passed": bool(ok), "detail": detail,
                          "eps": pred_eps, "axis": detail.get("axis")})
        else:
            pred_eps = _relation_number(item, "eps", eps)
            ok, detail = fn(args, pred_eps)
            check.update({"passed": bool(ok), "detail": detail, "eps": pred_eps})
        if not ok:
            check["fail"] = "not-satisfied"
        checks.append(check)

    failed = [c for c in checks if not c["passed"]]
    if failed:
        return {"passed": False,
                "reason": "relations:" +
                          ";".join(_format_relations_failure(c) for c in failed),
                "rank": rank, "checks": checks, "shape_overlap": shape_info,
                "fake_lines": fake_lines, "object_set": det_object_set}
    return {"passed": True, "reason": "ok", "rank": rank,
            "checks": checks, "shape_overlap": shape_info,
            "fake_lines": fake_lines, "object_set": det_object_set}


def multi_rule_detection_function(img, digit_node, basic_props=None,
                                  eps=SIM_COVER_EPS):
    """
    Multi Rule Detection Function：
    处理 Digit JSON 顶层 list（各候选定义，定义之间 OR）。

    ★ 两步职责（与数据流一一对应）：
      ① OR 收集 —— 把每个定义（= 一条 Single Rule）交给 Single Rule Detection Function：
         由它内聚完成 Object Detection + Similarity Detection，产出【该定义自己的
         Detected Object Set】以及【本程序自己的概率】（visual_similarity_probability）；
      ② Concept Matching —— 整个 multi-rule 只调用一次 matching_function：
         matching_function(digit_node, rule_results)，由它逐条【一对一】地与产生这些 Set 的
         那条 Single Rule 做 Matching（第 i 条 rule 只配第 i 条 rule 的 Set，绝不交叉），
         得到逐条 rule 的 P(rule) 与其最大值 matching_probability。
      本函数【不直接调用 Similarity Detection Function】，也不自己做 Matching 计算。

      参数（均已由 vic_main.py 从 JSON 文件读取并解析，本模块不读文件）：
        digit_node : Digit JSON 顶层 list（各候选定义）
        basic_props: basic_concepts.json 的 "properties" 字典（提供各 property 的 default）
        eps        : 覆盖判定半径（像素）

    层级语义：
      · digit 下的子项之间是 OR（候选定义切换），逐个交给 single_rule_detection_function；
      · 每个定义内部的 objects 之间是 AND，由 single_rule_detection_function 内部判定（失败 → probability=0.0）；
      · 本层（Digit Recognition）按【本程序自己的概率 visual_similarity_probability】取最大的定义
        作为选中结果（决定返回的 prep / steps / similarity / def_index）；
      · 【CM（Concept Matching）在末尾统一做一次】：把本 multi-rule + 各条 rule
        的探测结果交给 matching_function，得到逐条 Single Rule 的匹配概率与最大值
        matching_probability（= 该 Image 与这个 Digit 的匹配概率，classification 用这个）。

    ★ 两个程序、两个概率（名字不同，不要混用）：
      · visual_similarity_probability = Digit Recognition 自己的概率（Visual Similarity
                                        Measurement 的覆盖率概率，取各定义最大值）；
      · matching_probability          = CM 的匹配概率（各条 Single Rule 匹配概率的最大值
                                        = Multi Rule Probability = Image ↔ Digit）；
                                        二者定义、公式、用途都不同。

    返回 dict：
      {
        "prep": 预处理结果（用选中定义的那个）,
        "steps": 该定义的各 object 结果,
        "object_detected": 该定义整体结果（object AND + Rejection）,
        "detection": 该定义的 single_rule_detection_function 完整返回,
        "rejection": 该定义的 Rejection Function 返回（accepted / reason / overlap_pairs）,
        "similarity": 该定义选中 Set 的 similarity 明细（Visual Similarity 概率）,
        "visual_similarity_probability": ★ Digit Recognition 的概率
                               = 选中定义的 Visual Similarity 概率（float；失败时为 0.0）,
        "concept_matching": ★ CM（matching_function）的完整结果
                               （multi-rule 视角：single_rules 逐条 rule 的匹配结果
                                + rule_matching_probabilities + matching_probability
                                + best_rule_index）,
        "matching_probability": ★ CM 的匹配概率 = Image ↔ Digit 的 Matching Probability
                               （= concept_matching.matching_probability；
                                分类用这个）,
        "def_index": 选中定义的下标（visual_similarity_probability 最大的定义）,
        "per_definition": [每个已尝试定义的简要结果（含该定义探测出的
                           Detected Object Sets / visual_similarity_probability（本程序）/
                           matching_probability（CM）+ 各类摘要）...],
      }
    """
    n_defs = len(digit_node) if digit_node else 0
    empty_metrics = {"object": {"points": np.zeros((0, 2)), "per_sub": [],
                                "n_success": 0, "n_total": 0},
                     "attribution": {"is_inlier": False, "reason": "object-not-detected",
                                     "n_success": 0, "n_total": 0, "n_points": 0},
                     "probability": 0.0, "eps": eps,
                     "covered": 0, "total": 0}
    if n_defs == 0:
        return {"prep": None, "steps": [], "object_detected": False,
                "detection": None, "similarity": empty_metrics,
                "visual_similarity_probability": 0.0,
                "concept_matching": None,
                "matching_probability": 0.0,
                "def_index": -1, "per_definition": []}

    # ---------- ① OR 收集：逐条 Single Rule 探测（不短路，全部尝试） ----------
    #   rule_results[i] = 第 i 条 Single Rule 的探测结果（自带 single_rule / detected_object_sets）。
    rule_results = []
    for def_index in range(n_defs):
        det = single_rule_detection_function(img, digit_node=digit_node,
                                             basic_props=basic_props, def_index=def_index,
                                             eps=eps)
        det["def_index"] = def_index
        rule_results.append(det)

    # ---------- ② Concept Matching：整个 multi-rule 只调用一次 ----------
    #   matching_function(multi_rule, rule_object_sets)：
    #     ① 每个 Set ↔ 产生它的那条 single rule → P(Set)；
    #     ② P(rule) = 该条 rule 的 P(Set) 取最大（Single Rule Matching Probability）；
    #     ③ matching_probability = 各条 P(rule) 取最大（Multi Rule Probability）。
    #   ★ 第 i 条 rule 只与第 i 项 Set 配对（按 rule_results 的序号一对一，绝不交叉）。
    matching = matching_function(digit_node, rule_results)
    rule_matches = matching.get("single_rules") or []

    per_definition = []          # 记录每个已尝试定义的简要结果
    best = None                  # 本程序（Digit Recognition）概率最大的定义结果
    for def_index, det in enumerate(rule_results):
        prep = det.get("prep")
        steps = det.get("steps", [])
        object_detected = bool(det.get("detected", False))
        det_prob = float(det.get("visual_similarity_probability", 0.0))   # ★ 本程序的概率
        cm = (rule_matches[def_index]
               if def_index < len(rule_matches) else {}) or {}
        match_prob = float(cm.get("matching_probability", 0.0))          # ★ CM（本条 rule）
        sim = det.get("similarity")
        rejection = det.get("rejection")

        result = {"prep": prep, "steps": steps,
                  "object_detected": object_detected,
                  "rejection": rejection,
                  "constraint_filtering": det.get("constraint_filtering"),
                  "detection": det,
                  "similarity": sim if sim is not None else dict(empty_metrics),
                  "visual_similarity_probability": det_prob,
                  "def_index": def_index,
                  "per_definition": per_definition}
        # 本定义的 Rejection 摘要：rejection 返回含 accepted_sets / rejected_sets。
        rej_summary = None
        if rejection:
            rej_summary = {
                "n_total": rejection.get("n_total", 0),
                "n_accepted": rejection.get("n_accepted", 0),
                "n_rejected": rejection.get("n_rejected", 0),
                "reasons": [r.get("reason") for r in rejection.get("rejected_sets", [])],
            }
        # 本定义的 Constraint Filtering 摘要（形状重合抑制 + relations 过滤结果）
        cf = det.get("constraint_filtering") or {}
        cf_summary = None
        if cf:
            cf_summary = {
                "n_total": cf.get("n_total", 0),
                "n_rejected_by_shape": cf.get("n_rejected_by_shape", 0),
                "shape_overlap_worst_max": cf.get("shape_overlap_worst_max", 0.0),
                "shape_overlap_eps": cf.get("shape_overlap_eps"),
                "shape_overlap_ratio": cf.get("shape_overlap_ratio"),
                "fake_line_filtering": cf.get("fake_line_filtering"),
                "n_rejected_by_fake_lines": cf.get("n_rejected_by_fake_lines", 0),
                "n_passed": cf.get("n_passed", 0),
                "n_rejected": cf.get("n_rejected", 0),
                "reasons": [c.get("reason") for c in cf.get("checks", [])
                            if not c.get("passed")],
            }
        # 本定义的 Single Rule Matching 摘要（配对情况 + P(rule)）
        #   ★ 来自 matching_function 的 single_rules[def_index]（与它自己那条 single rule 配对）。
        single_rule_summary = None
        if cm:
            single_rule_summary = {
                "single_rule": cm.get("single_rule", ""),
                "n_sets": cm.get("n_sets", 0),
                "n_declared": cm.get("n_declared", 0),
                "n_bound": cm.get("n_bound", 0),
                "complete_ranks": cm.get("complete_ranks", []),
                "paired": bool(cm.get("paired", False)),
                "matching_probability": match_prob,
                "best_rank": cm.get("best_rank"),
            }

        per_definition.append({"def_index": def_index,
                               "object_detected": object_detected,
                               # ★ 该定义探测出的 Detected Object Sets（原样来自
                               #   single_rule_detection_function；可视化等下游直接用它，
                               #   不要从 CM 的配对结构里重新拼 Set）。
                               "detected_object_sets": list(
                                   det.get("detected_object_sets") or []),
                               "rejection": rej_summary,
                               "constraint_filtering": cf_summary,
                               "single_rule_matching": single_rule_summary,
                               "visual_similarity_probability": det_prob,
                               "matching_probability": match_prob})
        if VERBOSE:
            print(f"    def{def_index}: object_detected={object_detected} "
                  f"visual_similarity_probability={det_prob:.4f} "
                  f"(CM matching_probability={match_prob:.4f})")

        # 定义之间 OR：按【本程序的 visual_similarity_probability】取最大的定义
        # （不短路，全部尝试）。CM 不按定义再取一次，而是整个 multi-rule 取最大
        # （见下面 best["matching_probability"]），两者可能不是同一条 rule。
        if best is None or (result["visual_similarity_probability"] >
                            best["visual_similarity_probability"]):
            best = result

    best["per_definition"] = per_definition
    # ★ CM 的完整结果（multi-rule 视角）随结果一起带回，供 vic_main.py 交给
    #   classification_function 做分类；matching_probability 就是 Image ↔ Digit 的匹配概率。
    best["concept_matching"] = matching
    best["matching_probability"] = float(matching.get("matching_probability", 0.0) or 0.0)
    return best
