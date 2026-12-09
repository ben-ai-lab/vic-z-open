# arc_detection.py
# RANSAC 【Arc 弧】检测【纯函数库】—— 本模块绝不读取任何 JSON / 文件。
# 调用方（如 Digit 3 / Digit 9 Recognition）从 JSON 解析好配置后，把下列【逻辑参数】作为函数入参传入：
#   position / radius / arc_opening_size / opening_direction
# 全部可调检测参数（RANSAC 迭代/阈值、Top-K、内点下限、二值化阈值、Fake Arc Filtering
# 的 ARC_ELLIPSE_CONTAINMENT_* 等）统一集中在 geometric_shape_detection/settings.py；
# 本模块 import 回旧名字使用。Radius（椭圆尺寸）只有 radius_range 一个来源。
#
# 说明：本文件只负责 Arc（带开口方向 的弧）检测，配置项与 basic_concepts.json 中
#   Arc 对象的属性一致：position, radius, arc_opening_size, opening_direction。
#   —— 注意：filled 只是 Ellipse 的属性，Arc 没有 filled。
#   Ellipse（闭合环）检测请使用 ellipse_detection.py。
#   公共函数（预处理 / 椭圆拟合 / RANSAC / 区域掩码 / 开口检测 / 可视化）见 ellipse_common.py。
#
# ================================================================
# 【Opening Direction 严格约定】（硬性约束，不可放宽）
# ================================================================
#   Opening Direction 是【探测 Arc 时】使用的硬性开口方向约束，语义定义如下：
#   · Arc 一旦被拟合出来，就有一个【开口（缺口）方向】：即缺口中心点相对椭圆中心
#     所指的方向（极角，数学角 y 向上，单位度，范围 [0, 360)）。
#     实现见 _opening_center_angle(gap_point, cx, cy)：用缺口中心点算极角，
#     越界角度按 360° 取模自动归一。
#     —— 注意：图像侧的观测值是【一个单值角度】（开口中心角），不是区间。
#   · 规则侧（JSON 的 opening_direction）给出一个【允许的角度区间】。
#     严格限制：探测到的 Arc 的【开口中心方向】必须落在该区间之内，否则该候选判定为
#     detected=False（reason="opening direction out"）。实现见 _opening_direction_within(...)。
#   · 区间判定为环形区间（跨 0°/360° 也正确）：区间端点均落在 [0, 360)；
#     跨 0° 的区间用 lo > hi 表示，例如 right_opening=[295°, 85°] 表示
#     295°→360°→0°→85°（等价于旧写法 [-65°, 85°]）。
#     判定时以区间中心为基准，按 360° 取最近等价角比较，|Δ| <= 半宽 即命中。
#   · 这是硬性判定（与 radius / arc_opening_size / position 同级）：不满足则整条候选不通过，
#     不会因内点数高而被“放过”。
#   · 若 JSON 未指定 opening_direction，则默认 any=[0°,360°]，等价于不限制方向。
#   · 角度约定：内部一律用数学角（y 向上）判定；仅在与 position 几何约束对接时转成
#     图像角（y 向下，取负）。
# ================================================================
#
# ================================================================
# 【单开口（Single Opening）严格约定 —— Candidate Arc Detection 阶段】
# ================================================================
#   · Arc 只能有【一个】开口，不能有多个开口。
#   · 实现：EC.compute_gap 除返回最大空档(=开口 opening_deg)外，还返回【第二大空档】
#     second_gap_deg。若 second_gap_deg 超过 max(MULTI_OPENING_MIN_DEG,
#     MULTI_OPENING_MAX_OF_OPENING × opening_deg)，说明弧上有第二个明显断开 →
#     判定为“多开口”，该候选被拒绝（计入 n_rejected_by_multi_opening）。
#   · 位置：这是【候选生成阶段】的形状约束（与单值弧同级），在 generate_arc_candidates 内、
#     进入 ShapeConstraintFilteringFunction 之前判定；判定顺序为
#     单开口 → 单值弧（"第二开口"最具体，先判；本约束在 compute_gap 之后），
#     两个形状约束的拒绝计数各自独立统计，互不混淆。
# ================================================================
#
# ================================================================
# 【单值弧（Single-Valued Arc）严格约定 —— Candidate Arc Detection 阶段】
# ================================================================
#   · 严格规范：Arc 必须是【某一条椭圆】上的一段（Ellipse 的一个子集）。
#   · 逆向弯曲（S 形，两段反向圆弧拼接）映射回拟合椭圆后会“折返”（走到极值再返回），
#     其对象点集在原图弧上被切成 >=2 个分离块 —— 说明这些点【不可能】落在同一个椭圆上。
#   · 判定：EC.arc_single_valued(object_points, cx,cy,a,b,theta, arc=arc)。
#     口径 = Detected Object：度量域是 object_points = 落在拟合椭圆 ±ε 带内的
#     【真实前景像素】（ε = EC.REPROJECT_EPS_PX 与 Line/Ellipse 共用，见 EC.ellipse_object_arc），
#     不是 RANSAC inlier（inlier 只是拟合证据）；把点映射回椭圆、取椭圆上真实点的
#     【几何极角】（不是参数角）；空档先在【弧长】上量（EC.path_gap_structure，半像素足迹），
#     去掉最大空档（=开口）后，实弧段几何极角上的“块间间隙”若超过 SINGLE_VALUED_MAX_GAP_DEG，
#     判为折返/S形 → 拒绝。
#   · 位置：这是【候选生成阶段】的几何约束（Candidate Arc Detection 的一部分），
#     在 RANSAC 出候选后、进入 ShapeConstraintFilteringFunction 之前判定；
#     被拒候选计入 n_rejected_by_single_valued，与用户 JSON 的硬约束（radius/opening_*/
#     position）分开统计。ShapeConstraintFilteringFunction 只保留 4 条 Properties 判定。
# ================================================================
#
# ================================================================
# 【原「非近直线（Not Straight）」形状约束 —— 已删除（2026-11-27）】
# ================================================================
#   · 历史：曾在候选生成阶段用 EC.arc_not_straight（aspect=b/a >= 0.30 且
#     object_points 弯曲度 RMS/跨度 >= 0.13，两条同时过低即拒）剔除
#     “直笔画被拟合成极扁椭圆（rim-grazing）”的候选，计数 n_rejected_by_not_straight。
#   · 删除理由（用户口径，2026-11-27）：该约束与 Arc 的 opening_size 硬约束【重复】。
#     一条直笔画被压成椭圆后，其 ε 带沿圆周几乎连续（开口 ≈ 0°），必然被 Arc 的
#     opening_size 下限（如 digit_2 的 Arc 为 10°）拒绝；而“开口足够大”的候选
#     本来就不可能是一条直线装成的弧。故本约束不再参与任何判定，
#     n_rejected_by_not_straight 计数一并移除。
#   · EC.arc_not_straight 仍作为【几何工具】保留（标定脚本 / 对照分析可用）；
#     Ellipse 侧照旧使用 EC.ellipse_not_straight（阈值更宽，见 ellipse_common.py）。
# ================================================================
#
# ================================================================
# 【Fake arc filtering】—— Arc Detection 专属的过滤函数（别处不能复用）
# ================================================================
# 名字：fake_arc_filtering（Fake arc filtering）。
#   ★ 本函数【只属于 Arc Detection】：它回答的是"这条 Arc 已经被一个 Detected Ellipse
#     吃掉了，所以这条 Arc 不该再计数"。它【不是】上游 multi_rule_detection 的
#     overlapped_detected_object_filtering（那是 Set 内两个已检出 object 之间的视觉重复
#     否决，作用域是 Set、结论是"整个 Set 作废"）。两者判据、阈值、粒度、落点都不同，
#     不共用函数、不共用常量、也不共用"尺子"。
# 位置（严格）：阶段一 Detection + 阶段二 Filtering 全部跑完、Top-K 截断之前，
#   在 detect_arcs_topk 末尾对【所有已通过 4 条 Properties 的 Arc 候选】统一做一次过滤。
#
# ================================================================
# 【Detected Ellipse / Detected Arc 都由 Arc Detection 自己派生】（2026-11 用户口径）
# ================================================================
#   二者是【同一个 RANSAC 拟合】派生出的两个判定，构造方式完全相同：
#     · 拟合证据 = RANSAC 内点 inliers（只作"这条拟合有墨迹支撑"的证据，不参与任何属性度量）；
#     · 度量域   = 【inliers + ε 合并 outliers】= EC.ellipse_object_arc(pts_roi, cx,cy,a,b,theta)：
#                  取"到拟合椭圆轮廓的几何距离 <= REPROJECT_EPS_PX(1.5px)"的前景像素
#                  = object_points（ε 带外的点就是 outlier，被这一步合并/剔除）。
#   差别只在【判定它叫什么】：
#     · Detected Arc     = 该拟合 + 规则 Constraints（radius / arc_opening_size /
#                          opening_direction / position + 3 条 Arc 形状约束：
#                          单开口 / 单值弧 / 非近直线）；
#     · Detected Ellipse = 该拟合 + Basic Concept 里 Ellipse 的 Default 条件
#                          （radius / ellipse_opening_size / filled / position）
#                          + 2 条 Ellipse 形状约束（非近直线 / 无明显突出）。
#                          ★ 一律使用 basic_concepts.json 的 default 值，不做任何
#                            "接口缺口容差 / 忽略 filled" 之类的特殊放宽：
#                            ellipse_opening_size = [0°, 8°]（开口角必须 ≤ 8°）、
#                            filled = False（空心）。这是 Ellipse 这个概念的硬约束；
#                            放宽它会把"本来只是 Arc 的开环"误判成 Ellipse，进而误杀真弧
#                            （Digit 3 上两个 left_opening Arc 的实测回归即由此而来）。
#                          → 不满足就【不是】 Detected Ellipse（它就不存在），
#                            不能拿它去否决 Arc。
#   ★ 判定"是不是 Detected Ellipse"【不再另跑一次椭圆检测】：ellipse_detection.py 在本
#     过滤里完全不参与 —— 因此没有第二次 RANSAC，结论也不再依赖调用时的全局随机状态
#     （同一帧 + 同一份配置 ⇒ 结论恒定）。
#   ★ 同一个拟合只有一个 opening_deg（同一个 ε 带上量的），而 Ellipse default 要求
#     opening <= 8°、Arc 规则通常要求 opening >= 10° —— 两个区间不相交，所以"同一条
#     候选既是 Detected Ellipse 又是 Detected Arc"通常不成立。真正被比较的是【同一个
#     候选池里另一个拟合】派生出的 Detected Ellipse。推论（正常且必须接受）：
#     一个缺口 > 8°/突出 > 10° 的真开环弧【本来就不是】Detected Ellipse，
#     它不会被本过滤剔除 —— 这是定义的必然结果，不是漏杀。
#   ★ 候选池 = 阶段一 Detection 产出的【全部形状合格的拟合】，不是阶段二 passed：
#     真正闭合的环往往正是被 Arc 的 opening_size 下限（>=10°）挡在阶段二之外的那一批，
#     只从 passed 里挑会永远挑不到它。
#
# 判据（用户口径）：
#   Arc 的检测对象足迹里，>= ARC_ELLIPSE_CONTAINMENT_RATIO（90%）落在某个 Detected
#   Ellipse 的足迹内 → 这条 Arc 被剔除；否则保留。
#   【单向包含率】_arc_contained_fraction(arc.object_points, ellipse.object_points)：
#       fraction = #{ arc 像素 : dist(p, ellipse 像素) <= ARC_ELLIPSE_CONTAINMENT_EPS } / #{ arc 像素 }
#   —— 只按【Arc 自己】归一化，与两个形状的尺寸差无关：Arc 被 Ellipse 整体复现 → 1.0；
#      Arc 只有一半压在椭圆上 → 约 0.5（不剔除）。这与"对称重合比例"不同，也不按较小
#      足迹归一化 —— 那是 Set 级"视觉重复"的口径，不是这里的口径。
#   为什么用"Arc 的像素落点"而不是"椭圆参数相近"：同一块笔画可以有很多组等价拟合
#   （长短轴互换、中心偏 1px、极扁 vs 极圆），参数空间不稳定；"Arc 的墨迹是不是都压在
#   这个椭圆上"才是稳定的判据。
#
# 下发配置（本文件仍不读任何 JSON / 文件，配置全部由调用方传入）：
#   由 multi_rule_detection.parse_arc_priority_ellipse_specs 决定：
#     · rule 自己声明了 Ellipse → 只用 rule 声明（rule 说了哪个圈算 Ellipse）；
#     · rule 一个 Ellipse 都没写 → 用【Ellipse 概念本身】兜底（basic_concepts.json 的
#       default：radius 0.08~0.5 / ellipse_opening_size 0~8 / filled False / 全图）。
#   为什么需要兜底：Ellipse 优先是【图像事实】（这个闭合笔画到底是不是一个椭圆），
#   不是"rule 里恰好写了 Ellipse 才有"—— 否则一条只写 Arc 的 rule 会漏杀"椭圆同时也是弧"
#   的误检（见 known_issues.md 18.6）。反过来，rule 已声明 Ellipse 时不叠加概念椭圆
#   （叠加会误杀规则本意的弧，实测 digit_8 真样本）。
# 开关：FAKE_ARC_FILTERING_ENABLED（模块级常量，测试/诊断可 monkey-patch 做 A/B）。
# ================================================================
#
# 命名约定：检测区域统一用 position（不用 region）；区间参数统一用 _range 后缀。

import numpy as np

from geometric_shape_detection import ellipse_common as EC

# ================================================================
# =============  对外【纯函数库 API】（供 Recognition 调用）  =========
# ================================================================
# 调用方（Digit 3 / Digit 9 Recognition）读取 JSON 后，把下列配置【作为参数传入本库】：
#   position / radius / arc_opening_size / opening_direction。
# 本文件【不读取任何 JSON】；RANSAC、内点阈值等内部参数全部来自 geometric_shape_detection/settings.py。

# prepare_image 为公共实现，直接复用（与 line_detection.prepare_image 语义一致）
prepare_image = EC.prepare_image


def _opening_center_angle(gap_point, cx, cy):
    """
    开口方向 = 弧的开口（缺口）中心所指的方向。
    返回缺口中心点相对椭圆中心的极角（数学角，y 向上，单位：度，范围 [0, 360)）。
    图像坐标 y 向下，所以用 -(y-cy) 换回数学角（y 向上）；越界角度按 360° 取模归一。
    gap_point 为空时返回 None。
    """
    if gap_point is None:
        return None
    dx = float(gap_point[0]) - cx
    dy_up = -((float(gap_point[1])) - cy)
    return float(np.degrees(np.arctan2(dy_up, dx)) % 360.0)


def _opening_direction_within(angle_deg, opening_direction):
    """
    判断【开口中心所指方向 angle_deg（单值）】是否落在 JSON 的
    opening_direction 角度区间（数学角 y 向上，[0, 360) 环形）内。

    区间写法：端点均在 [0, 360)；跨 0°/360° 的区间用 lo > hi 表示，
    例如 [295, 85] 表示 295°→360°→0°→85°（等价于旧写法 [-65, 85]）。
    跨度 >= 360°（如 any=[0,360]）→ 不限制方向。

    实现：把端点归一到 [0,360)，以区间中心为基准，按 360° 取最近等价角比较，
    |Δ| <= 半宽 即命中。跨 0° 与负角写法都能正确判定。
    """
    if opening_direction is None:
        return True
    if angle_deg is None:
        return False
    lo, hi = float(opening_direction[0]), float(opening_direction[1])
    raw_span = hi - lo
    if raw_span >= 360.0 - 1e-9 or raw_span <= -360.0 + 1e-9:
        return True                       # any=[0,360] / 覆盖整圈 → 不限制方向
    span = raw_span % 360.0
    lo_o = lo % 360.0
    center = (lo_o + span / 2.0) % 360.0
    half = span / 2.0
    da = ((float(angle_deg) - center + 180.0) % 360.0) - 180.0
    return abs(da) <= half + 1e-6


def ShapeConstraintFilteringFunction(cx, cy, a, b, theta, inliers,
                                     opening_deg, second_gap_deg,
                                     gap_pt, gap_dir,
                                     opening_center_deg, opening_valid,
                                     crop_h, crop_w, roi_scale,
                                     radius_range=None, radius_mode=None,
                                     opening_size_range=None,
                                     opening_direction=None, position=None,
                                     cnt=None):
    """
    【Shape Constraint Filtering Function（形状约束过滤函数）】
    对【单个】Arc 候选（拟合椭圆参数 cx,cy,a,b,theta + 原图 inliers）逐一判定下面
    【4 条 Properties 硬约束】是否同时满足；任一不满足 → 该候选被拒绝（passed=False）。

    4 条 Properties 硬约束（均来自 JSON，顺序即拒绝优先级）：
      ① Radius           ：半轴 a,b 相对裁剪图尺度落在 radius_range 内（EC.radius_within）；
                            a,b 是【用来探测该 Arc 的 Ellipse】的长短半轴；口径由 radius_mode
                            决定（small_radius = 两轴都在区间内；big_radius = 至少一轴在区间内）；
      ② opening_size     ：缺口角跨度 opening_deg ∈ opening_size_range；
      ③ opening_direction：缺口中心方向 ∈ opening_direction 区间（环形区间判定 + 退化保护）；
      ④ position         ：实弧段轮廓整段落在 position 内（EC.arc_contour_within_position）。

    说明：Arc 的两条【形状约束】——
        · 单值弧（一个弧，arc_single_valued）
        · 单开口（无多开口，second_gap_deg 判定）
      都已在阶段一 Detection（generate_arc_candidates）判定完毕，进入本函数的候选必然“形状合格”。
      本函数只做 Properties 过滤，不再判定形状。
    开口中间量（opening_deg / second_gap_deg / gap_pt / gap_dir / opening_center_deg /
    opening_valid）由 Detection 计算后传入，本函数直接复用，不重复 compute_gap。

    参数：
      cx, cy, a, b, theta       拟合椭圆参数（EC.ellipse_get_axis 的结果；a>=b，theta 半径弧度）
      inliers                   RANSAC 内点（原图坐标 Nx2）
      opening_deg, second_gap_deg, gap_pt, gap_dir, opening_center_deg, opening_valid
                                Detection 阶段算好的开口中间量（直接复用）
      crop_h, crop_w            裁剪图尺寸（position 几何约束用）
      roi_scale                 = max(crop_h, crop_w)，radius 相对尺度基准
      radius_range / radius_mode / opening_size_range / opening_direction / position
                                配置（同 detect_arcs_topk）
      cnt                       RANSAC 原始内点数（可选，不参与判定）

    返回 dict：
      {
        "passed": bool,                 # 4 条是否全部满足
        "reject_reason": str|None,      # radius/opening_size/opening_direction/position；全通过 "ok"
        "opening_deg", "second_gap_deg", "gap_point", "gap_direction",
        "opening_center_deg", "opening_valid",   # 开口/方向的中间量，供上层复用
        "radius_range_eff", "radius_mode_eff",
        "checks": {"radius":bool,"opening_size":bool,"opening_direction":bool,"position":bool},
        "inliers_in_position": 裁剪到 position 后的 RANSAC 内点（★仅诊断/兼容；
                               不参与任何 Object 判定，Object 口径的点是 object_points）
      }
    本函数为【纯函数】，不读取任何 JSON / 文件。
    """
    # —— ① Radius（a,b = 用来探测 Arc 的 Ellipse 的长短半轴）——
    radius_mode_eff = EC.normalize_radius_mode(radius_mode)
    radius_ok, radius_range_eff = EC.radius_within(
        a, b, roi_scale, radius_range, radius_mode=radius_mode_eff)

    # —— ② opening_size ——
    size_ok = True
    if opening_size_range is not None:
        if opening_deg is None:
            size_ok = False
        else:
            lo, hi = opening_size_range
            size_ok = (lo <= opening_deg <= hi)

    # —— ③ opening_direction（含退化保护） ——
    dir_ok = True
    if opening_direction is not None:
        if (gap_dir is False or gap_dir is None
                or opening_center_deg is None
                or not opening_valid
                or not _opening_direction_within(opening_center_deg, opening_direction)):
            dir_ok = False

    # —— ④ position（实弧段轮廓落在 position 内） ——
    x_lo, x_hi, y_lo, y_hi = EC.position_bounds(position, crop_h, crop_w)
    has_pos_bound = not (x_lo is None and x_hi is None and y_lo is None and y_hi is None)
    position_ok = True
    if has_pos_bound and opening_center_deg is not None:
        # opening_center_deg 是数学角(y向上，[0,360))，换成图像角(y向下) → 取负，
        # 再按 360° 归一到 [0,360)，保持角度约定与 Opening Direction 一致。
        image_center_deg = (-opening_center_deg) % 360.0
        position_ok = bool(EC.arc_contour_within_position(
            cx, cy, a, b, theta, image_center_deg, opening_deg,
            crop_h, crop_w, position))

    # —— 判定：任何一条不满足即拒绝（按优先级给出 reject_reason） ——
    if not radius_ok:
        reject_reason = "radius"
    elif not size_ok:
        reject_reason = "opening_size"
    elif not dir_ok:
        reject_reason = "opening_direction"
    elif not position_ok:
        reject_reason = "position"
    else:
        reject_reason = "ok"
    passed = (reject_reason == "ok")

    # —— inlier 裁剪到 position（★仅诊断/兼容：RANSAC 拟合证据，不参与任何 Object 判定；
    #    Object 口径的点是 detect_arcs_topk 里的 object_points） ——
    inls_out = inliers
    if has_pos_bound:
        px, py = inliers[:, 0], inliers[:, 1]
        keep = np.ones(len(inliers), dtype=bool)
        if x_lo is not None:
            keep &= (px >= x_lo)
        if x_hi is not None:
            keep &= (px <= x_hi)
        if y_lo is not None:
            keep &= (py >= y_lo)
        if y_hi is not None:
            keep &= (py <= y_hi)
        inls_out = inliers[keep]

    return {
        "passed": bool(passed),
        "reject_reason": reject_reason,
        "opening_deg": opening_deg,
        "second_gap_deg": second_gap_deg,
        "gap_point": gap_pt,
        "gap_direction": gap_dir,
        "opening_center_deg": opening_center_deg,
        "opening_valid": bool(opening_valid),
        "radius_range_eff": radius_range_eff,
        "radius_mode_eff": radius_mode_eff,
        "checks": {
            "radius": bool(radius_ok),
            "opening_size": bool(size_ok),
            "opening_direction": bool(dir_ok),
            "position": bool(position_ok),
        },
        "inliers_in_position": inls_out,
    }


def generate_arc_candidates(pts_all, crop_h, crop_w, position=None, top_k=None):
    """
    【阶段一 Detection —— 只做候选生成 + 几何配准 + 2 条 Arc 形状约束，不做用户属性过滤】

    职责（严格）：
      1) 用 position 掩码取出探测区域内前景点 pts_roi（区域裁剪属于“在哪里找”，非形状约束）；
      2) RANSAC 生成椭圆候选池；
      3) 对每条候选做【几何配准 + Arc 形状约束】（满足才进入阶段二 Filtering），判定顺序：
         · 由拟合参数求 cx,cy,a,b,theta；
         · ★ Object 有效域门：b < ε(1.5px) 的拟合直接剔除（ε 带会吞掉整个内部，
           “空心弧/实心块”不可分，见 EC.MIN_SEMI_MINOR_PX / EC.ellipse_band_valid）；
           被剔者计入 n_rejected_by_small；
         · 计算开口中间量：compute_gap 求 opening_deg / second_gap_deg / 缺口点 / 方向。
         · ★ Shape ①：single_opening —— 多开口（第二大空档过大）的候选剔除（只能有一个开口）；
           被剔者计入 n_rejected_by_multi_opening。
         · ★ Shape ②：arc_single_valued —— 把“逆向弯曲 / S 形（参数角折返，不落在同一椭圆上）”
           的候选剔除（一个弧）；被剔者计入 n_rejected_by_single_valued。
         （历史 Shape ③ arc_not_straight（近直线/rim-grazing）已于 2026-11-27 删除：
           与 Properties 的 opening_size 重复 —— 直笔画的 ε 带开口 ≈ 0°，必被其下限拒绝。）
         —— 除此之外【不因用户 JSON 属性而丢弃】任何候选；radius / arc_opening_size /
            opening_direction / position 全部留到阶段二 Filtering 判定。

    说明：单值弧（一个弧）、单开口（无多开口）都是
          “这是不是一个合法 Arc 形状”的问题，不满足即“不是一条合格弧”，因此在 Detection
          阶段剔除，而非在 Filtering 阶段。

    返回 dict（前景点太少 → 返回 None）：
      {
        "candidates": [ {pars,cx,cy,a,b,theta,n_inlier,coverage_ratio,visible_arc_len,
                         visible_pixels,inliers,object_points,length_ratio,gap_dir,gap_pt,
                         opening_deg,second_gap_deg,opening_center_deg,opening_valid}, ... ],
                         # coverage_ratio   = ε 带覆盖的弧长【占比】（Object 口径）
                         # visible_arc_len  = ε 带覆盖的弧长【绝对值】px
                         # visible_pixels   = 诊断字段（= visible_arc_len，不参与排序）
                         # object_points  = ε 带内的真实前景像素（Detected Object 本身，
                         #                   由 ellipse_object_arc 生成；inliers 仅为拟合证据）
        "pts_roi": pts_roi,
        "n_raw":    RANSAC 原始候选数,
        "n_rejected_by_single_valued": 单值弧(一个弧)剔除数,
        "n_rejected_by_multi_opening": 多开口剔除数,
        "n_rejected_by_small": 小椭圆(b<ε，ε 带吞掉内部)剔除数,
        "roi_scale": max(crop_h, crop_w),
      }
    """
    k = EC.RANSAC_TOP_K if top_k is None else int(top_k)
    pool = max(k, EC.RANSAC_CANDIDATE_POOL)

    mask, _rel = EC.position_mask(pts_all, crop_h, crop_w, position)
    pts_roi = pts_all[mask]
    if len(pts_roi) < EC.MARGIN_DROP_MIN_PTS:
        return None

    roi_scale = float(max(crop_h, crop_w))
    raw_cands = EC.ransac_ellipse(pts_roi, roi_size=roi_scale, top_k=pool)

    candidates = []
    n_rej_single_valued = 0
    n_rej_multi_opening = 0
    n_rej_small = 0
    for (cnt, pars, inls) in raw_cands:
        axis_res = EC.ellipse_get_axis(pars)
        if axis_res is None:
            continue
        cx, cy, a, b, theta = axis_res

        # ★ Object 有效域门（与 Ellipse 同一把尺子）：b < ε(1.5px) 时 ε 带把椭圆内部整个
        #   吞掉，“空心弧 / 实心块”不可分，开口与单值弧都失去意义 → 直接剔除。
        #   见 EC.MIN_SEMI_MINOR_PX / EC.ellipse_band_valid。
        if not EC.ellipse_band_valid(a, b):
            n_rej_small += 1
            continue

        # ★★ Detected Object 的唯一度量域：object_points ★★
        #   把拟合椭圆映射回原图，取【ε 带内的真实前景像素】（dist(p, 椭圆) <= REPROJECT_EPS_PX）
        #   —— 这就是 Object 本身。Arc 的开口 / 第二空档 / 开口方向 / 单值弧判定全部在
        #   object_points 上度量 —— RANSAC inlier 只是拟合证据（稀疏，密度会污染空档大小）。
        #   ★ coverage_ratio / object_points / 空档列表出自同一次 ellipse_object_arc 调用
        #     （唯一真源），后续判定复用 arc。visible_arc_len = ε 带覆盖的弧长（像素），
        #     仅作诊断字段，不参与排序。
        arc = EC.ellipse_object_arc(pts_roi, cx, cy, a, b, theta)
        obj_pts = arc["object_points"]
        coverage_ratio = float(arc["coverage"])
        visible_arc_len = float(arc["arc_len"])

        # 开口中间量（compute_gap 度量：开口大小 / 第二大空档 / 缺口点 / 方向）
        gap_dir, gap_pt, opening_deg, second_gap_deg = EC.compute_gap(
            obj_pts, cx, cy, a, b, theta, arc=arc)

        # ★ Arc Shape ①：单开口（不能有多开口）——第二大空档超过阈值即判多开口剔除。
        #   （先判“第二开口”，因为它比“实弧大断块”更具体；命中即计入 multi_opening，
        #    避免被后面较宽松的单值弧判定抢走，使两个形状约束计数各自有意义。）
        #   阈值：第二大空档的【弧长】同时超过
        #     ① max(MULTI_OPENING_MIN_DEG 换算的弧长, ARC_GAP_FLOOR_PX)，且
        #     ② MULTI_OPENING_MAX_OF_OPENING × 最大开口的弧长
        #   —— 二者都满足才算“第二个真开口”（弧长口径与分辨率无关）。
        gaps = arc["gaps"]
        if len(gaps) >= 2:
            second_gap_px = float(gaps[1]["len"])
            over_abs, _thr_px = EC.gap_over_threshold(
                second_gap_px, arc["P"], EC.MULTI_OPENING_MIN_DEG)
            if over_abs and second_gap_px > (EC.MULTI_OPENING_MAX_OF_OPENING
                                             * float(gaps[0]["len"])):
                n_rej_multi_opening += 1
                continue

        # ★ Arc Shape ②：单值弧（一个弧 / 不折返）——候选生成阶段的几何约束。
        #   放到 multi_opening 之后：只有“第二断开不够大但仍存在实弧大断块/折返”的候选，
        #   才落到单值弧这一关（阈值 SINGLE_VALUED_MAX_GAP_DEG 略宽于 multi_opening）。
        sv_ok, _sv_info = EC.arc_single_valued(obj_pts, cx, cy, a, b, theta, arc=arc)
        if not sv_ok:
            n_rej_single_valued += 1
            continue

        # （历史 Shape ③：不能是【近直线】拟合（rim-grazing）—— 已于 2026-11-27 删除。
        #   该约束与 Properties 的 opening_size 重复：直笔画的 ε 带开口 ≈ 0°，必被其下限拒绝。
        #   EC.arc_not_straight 仅作为几何工具保留，不再参与 Arc 判定。）

        # 开口中心方向（数学角）与“方向有效性”（缺口跨度接近整圈时方向无意义）
        opening_center_deg = _opening_center_angle(gap_pt, cx, cy)
        opening_valid = (opening_deg is not None
                         and opening_deg <= EC.OPENING_DIR_MAX_VALID_DEG)

        length_ratio = (2.0 * a) / (roi_scale + 1e-9)   # 以长轴占比作为“尺寸”参考
        # ★ Top-K 排序度量（Detected Object 覆盖范围口径）：
        #   visible_arc_len = 拟合椭圆映射回原图后，其可见弧长的【绝对值】（像素），
        #   仅作诊断字段。Top-K 只按 coverage_ratio 排序；历史（已废弃）曾用
        #   visible_arc_len 打头以避免“小闭合弧顶掉大弧”（Digit 2 实测见
        #   tests/diag_arc_sort.py 与 tests/test_arc_sort_key.py）。
        #   判定用的是探测区【全部前景点】（原图 ink），不是 inlier 子集。
        candidates.append({
            "pars": pars,
            "cx": float(cx), "cy": float(cy),
            "a": float(a), "b": float(b), "theta": theta,
            "n_inlier": int(cnt),
            "coverage_ratio": float(coverage_ratio),
            "visible_arc_len": float(visible_arc_len),
            "visible_pixels": float(visible_arc_len),  # 诊断字段，不参与排序
            "inliers": inls,
            "object_points": obj_pts,     # 对象采样点（Object 属性的度量域）
            "length_ratio": float(length_ratio),
            "gap_dir": gap_dir,
            "gap_pt": gap_pt,
            "opening_deg": opening_deg,
            "second_gap_deg": second_gap_deg,
            "opening_center_deg": opening_center_deg,
            "opening_valid": bool(opening_valid),
            # ★ 内部复用字段：ε 带度量结果（object_points / gaps / P / coverage 的唯一真源）。
            #   阶段三判"这个拟合叫不叫 Detected Ellipse"时直接复用它（突出 / 空档同源），
            #   不再重算一次 ε 带。不对外暴露（detect_arcs_topk 只返回 passed 后的候选）。
            "_arc": arc,
        })

    return {
        "candidates": candidates,
        "pts_roi": pts_roi,
        "n_raw": len(raw_cands),
        "n_rejected_by_single_valued": n_rej_single_valued,
        "n_rejected_by_multi_opening": n_rej_multi_opening,
        "n_rejected_by_small": n_rej_small,
        "roi_scale": roi_scale,
    }


def arc_sort_key(candidate):
    """
    【Top-K 排序键（Object Coverage Ratio 口径）】—— 单独成函数，便于诊断脚本
    monkey-patch 做 A/B（与 line_detection.line_sort_key 同一约定）。

    当前口径（2026-11 用户指定）：
      只按 coverage_ratio 降序；不再使用 visible_pixels / n_object_points。
      coverage_ratio 与 Visual Similarity 一样，都是“覆盖”语义的排序依据。

    ★ 历史记录：曾用 visible_arc_len 打头以避免“小闭合弧顶掉大弧”
      （Digit 2 实测：小弧 cov=0.887 / 32.3px 压过大弧 cov=0.887 / 46.4px）。
      现在按用户要求改为 coverage_ratio 单键，需用端到端回归确认该副作用。
    RANSAC 内点数 / inliers 不参与排序（拟合证据，不是对象属性）。
    """
    return (-float(candidate["coverage_ratio"]),)


# ================================================================
# =====  Fake arc filtering 参数（统一定义在 settings.py）  ======
# ================================================================
from geometric_shape_detection.detection_settings import (
    FAKE_ARC_FILTERING_ENABLED,
    ARC_ELLIPSE_CONTAINMENT_RATIO,
    ARC_ELLIPSE_CONTAINMENT_EPS,
    ARC_ELLIPSE_CONTAINMENT_MIN_UNIQUE,
)

def _unique_pixels(points):
    """
    点集 → 唯一像素坐标 (M,2) float（去重 + floor）。None / 空 / 形状非法 → (0,2)。
    为什么先去重：object_points 是等参数采样点，曲率大处点更密；直接数点会被采样密度
    误导，按"像素"数才是这条弧实际占住的长度。
    """
    if points is None:
        return np.zeros((0, 2), dtype=float)
    a = np.asarray(points, dtype=float)
    if a.size == 0:
        return np.zeros((0, 2), dtype=float)
    if a.ndim != 2 or a.shape[1] != 2:
        a = a.reshape(-1, 2) if a.size % 2 == 0 else np.zeros((0, 2), dtype=float)
    if len(a) == 0:
        return np.zeros((0, 2), dtype=float)
    return np.unique(np.floor(a), axis=0)


def _arc_contained_fraction(arc_points, ellipse_points,
                            eps=None, min_unique=None):
    """
    【Fake arc filtering 的判据】Arc 的检测对象足迹有多大比例落在 Ellipse 的足迹内：

        fraction = #{ p ∈ arc 像素 : dist(p, ellipse 像素) <= eps } / #{ arc 像素 }

    —— 单向包含率：只按【Arc 自己】归一化。Arc 被椭圆整体复现 → 1.0；
       Arc 只有一半压在椭圆上 → 约 0.5。与"对称重合 / 按较小足迹归一化"的口径不同
       （那是 overlapped_detected_object_filtering 的口径，本函数与之无关）。

    参数：
      arc_points     : Arc 候选的 object_points（原图坐标 Nx2）
      ellipse_points : "满足 JSON 定义的椭圆"的 object_points（原图坐标 Nx2）
      eps            : 像素成员容差（像素）；None 用 ARC_ELLIPSE_CONTAINMENT_EPS(1.0 =
                       1px 栅格容差：距离 <= 1px 视为同一足迹)。0 = 精确像素集合成员关系，
                       >1 仅用于诊断/容差实验（>=2px 会够到相邻的另一条笔画）。
      min_unique     : Arc 侧唯一像素数下限；None 用 ARC_ELLIPSE_CONTAINMENT_MIN_UNIQUE
    返回 (fraction, info)：
      info = {"n_arc_pixels", "n_inside", "n_ellipse_pixels", "eps",
              "max_dist", "degenerate"}
    退化（任一侧无点 / Arc 像素数不足）→ (0.0, info)，infos.degenerate=True，不抛异常。
    """
    eps = ARC_ELLIPSE_CONTAINMENT_EPS if eps is None else float(eps)
    min_unique = (ARC_ELLIPSE_CONTAINMENT_MIN_UNIQUE if min_unique is None
                  else int(min_unique))
    arc = _unique_pixels(arc_points)
    ell = _unique_pixels(ellipse_points)
    info = {"n_arc_pixels": int(len(arc)), "n_inside": 0,
            "n_ellipse_pixels": int(len(ell)), "eps": float(eps),
            "max_dist": None, "degenerate": False}
    if len(arc) == 0 or len(ell) == 0:
        info["degenerate"] = True
        return 0.0, info
    if len(arc) < min_unique:
        info["degenerate"] = True
        return 0.0, info
    # 逐块算"到最近椭圆像素的距离"（不依赖 scipy）：块大小按内存上限自适应。
    chunk = max(1, int(2_000_000 // max(len(ell), 1)))
    inside, max_d = 0, 0.0
    for s in range(0, len(arc), chunk):
        blk = arc[s:s + chunk]
        d = np.sqrt(((blk[:, None, :] - ell[None, :, :]) ** 2).sum(axis=2))
        dmin = d.min(axis=1)
        inside += int((dmin <= eps).sum())
        max_d = max(max_d, float(dmin.max()))
    info.update({"n_inside": int(inside), "max_dist": round(max_d, 4)})
    return float(inside) / float(len(arc)), info


def _fake_arc_filtering_info(reason, **kw):
    """Fake arc filtering 的 info 骨架（键与 fake_arc_filtering 的返回完全一致）。"""
    info = {"applied": False, "reason": reason,
            "containment_ratio": float(ARC_ELLIPSE_CONTAINMENT_RATIO),
            "containment_eps": float(ARC_ELLIPSE_CONTAINMENT_EPS),
            "n_specs": 0, "n_specs_skipped": 0, "skipped": [],
            "n_pool": 0, "n_ellipses": 0,
            "ellipse_rejects": {"radius": 0, "opening_size": 0, "position": 0,
                                "not_straight": 0, "protrusion": 0, "filled": 0,
                                "degenerate": 0},
            "n_rejected": 0, "rejected": []}
    info.update(kw)
    return info


def _usable_ellipse_specs(ellipse_specs):
    """
    从调用方传入的 Ellipse 配置列表里筛出【可用的】配置：
      · 必须是 dict（parse_ellipse_config 的产物）；
      · 必须有 radius_range 与 ellipse_opening_size_range（Ellipse 的硬约束，不允许缺席）。
    返回 (specs, skipped)：skipped = [{"index","reason"}]，用于诊断为何某个声明未参与过滤。
    """
    specs, skipped = [], []
    for i, s in enumerate(ellipse_specs or []):
        if not isinstance(s, dict):
            skipped.append({"index": i, "reason": "not-a-dict"})
            continue
        if (s.get("radius_range") is None
                or s.get("ellipse_opening_size_range") is None):
            skipped.append({"index": i, "reason": "incomplete-spec"})
            continue
        specs.append(s)
    return specs, skipped


def _candidate_theta_rad(cand):
    """
    候选的椭圆主轴角（弧度）。
    阶段一的拟合候选带 "theta"（弧度）；阶段二的 passed 候选带 "theta_deg"（度）。
    过滤的候选池默认就是 passed（测试/诊断直接调用时），所以两种都要吃。
    """
    if cand.get("theta") is not None:
        return float(cand["theta"])
    return float(np.radians(float(cand.get("theta_deg", 0.0))))


def detected_ellipse_from_candidate(cand, spec, crop_h, crop_w, img_crop,
                                    roi_scale=None):
    """
    【Detected Ellipse 判定】—— Arc Detection 内部的"这个拟合叫不叫椭圆"判定器。

    输入是【一个已经拟合好的椭圆】（Arc Detection 阶段一的候选 = 同一个 fitted ellipse），
    输出是"这个拟合派生出来的对象叫不叫 Detected Ellipse"：
      · 度量域与 Detected Arc 完全相同 —— 同一份 object_points（inliers + ε 合并 outliers，
        由 EC.ellipse_object_arc 生成，ε = REPROJECT_EPS_PX）；本函数【不重新拟合】、
        【不另跑一次探测】，只在同一份对象点上判 Ellipse 的 Default 条件；
      · 条件 = Basic Concept 里 Ellipse 的 Default（radius / ellipse_opening_size /
        filled / position）+ 2 条 Ellipse 形状约束（非近直线 / 无明显突出）。
        不满足 → 它【不是】 Detected Ellipse（不存在），调用方不能拿它去否决 Arc。

    判定顺序（先便宜的算术/几何，最贵的 filled 放最后；顺序即 reject_reason 优先级）：
      ① radius       ：EC.radius_within(a, b, roi_scale, spec["radius_range"],
                        spec.get("radius_mode"))；—— 这里判的是"用来探测 Arc 的这个 Ellipse
                        算不算 Detected Ellipse"，因此口径完全跟该 Ellipse spec 走；
      ② opening_size ：spec["ellipse_opening_size_range"] 与【该拟合自己的 opening_deg】
                       比较（同一个 ε 带上的最大空档，不另算一把尺子）；
                       ★ 严格使用 JSON 的值，不做任何"接口缺口容差"放宽：
                         concept Ellipse 的 default 是 [0°, 6°]；
      ③ position     ：整圈轮廓落在 spec["position"] 内（EC.arc_contour_within_position，
                       闭合整圈校验，与 ellipse_detection 的 position 判定同一条）；
      ④ not_straight ：EC.ellipse_not_straight（退化环 / 近直线不算椭圆）；
      ⑤ protrusion   ：EC.ellipse_max_protrusion_gap（圆周大段没有墨迹 = 有明显突出。
                       例：60° 缺口的 C 环可以是合格的 Arc，但它【不是】 Ellipse）；
                       复用阶段一算好的 ε 带度量（cand["_arc"]），不重复算 ε 带；
      ⑥ filled       ：原图像素口径（EC.ellipse_pixel_filled_metrics +
                       EC.ellipse_filled_matches）。filled=None → Knowledge Base 的
                       default False（空心），不等价于"不限制"。

    参数：
      cand          : 一个拟合候选（阶段一 dict 或阶段二 passed dict，二者字段都兼容）；
                      必须带 cx/cy/a/b/theta(_deg)/object_points/opening_deg
      spec          : 一份 Ellipse 配置（parse_ellipse_config 的产物）
      crop_h/crop_w : 裁剪图尺寸
      img_crop      : 原始图像像素（filled 的判定域，必需）
      roi_scale     : 归一化尺寸参照；None 用 max(crop_h, crop_w)（与阶段一同一把尺子）
    返回 dict：
      {"ok": bool, "reject_reason": str, "checks": {...},
       "opening_deg": float|None, "filled_metrics": dict|None}
      reject_reason ∈ radius / opening_size / position / not_straight / protrusion /
                      filled / degenerate（ok 时为 "ok"）
    """
    cx = float(cand["cx"])
    cy = float(cand["cy"])
    a = float(cand["a"])
    b = float(cand["b"])
    theta = _candidate_theta_rad(cand)
    obj_pts = cand.get("object_points")
    opening_deg = cand.get("opening_deg")
    checks = {"radius": False, "opening_size": False, "position": False,
              "not_straight": False, "protrusion": False, "filled": False}

    def _out(reason, metrics=None):
        return {"ok": bool(reason == "ok"), "reject_reason": reason,
                "checks": dict(checks), "opening_deg": opening_deg,
                "filled_metrics": metrics}

    if obj_pts is None or len(obj_pts) < EC.MIN_POINTS_FOR_ARC:
        # 对象点太少 → 连"这一圈有没有被墨迹支撑"都无从谈起 → 不是 Detected Ellipse
        return _out("degenerate")
    scale = float(max(crop_h, crop_w)) if roi_scale is None else float(roi_scale)

    # ① Radius（口径跟 Ellipse spec 的 radius_mode 走）
    checks["radius"] = bool(EC.radius_within(a, b, scale,
                                             spec.get("radius_range"),
                                             spec.get("radius_mode"))[0])
    if not checks["radius"]:
        return _out("radius")

    # ② opening_size（Ellipse 应接近闭合：同一个 ε 带上的 opening_deg）
    #    ★ 严格按 JSON 的区间判：concept Ellipse 的 default 是 [0°, 6°]。
    #      18.9 曾把概念兜底的上界放宽到 20°（closure_max_gap_deg），那会把
    #      10°~20° 的真开环 Arc 也判成 Ellipse，进而把 Digit 3 的两个 left_opening Arc
    #      全部误杀；这里不再提供任何特殊放宽。
    rng = spec.get("ellipse_opening_size_range")
    if opening_deg is None:
        return _out("opening_size")
    open_lo, open_hi = float(rng[0]), float(rng[1])
    checks["opening_size"] = bool(open_lo <= float(opening_deg) <= open_hi)
    if not checks["opening_size"]:
        return _out("opening_size")

    # ③ position（整圈轮廓落在 spec 的 position 内）
    x_lo, x_hi, y_lo, y_hi = EC.position_bounds(spec.get("position"), crop_h, crop_w)
    if x_lo is None and x_hi is None and y_lo is None and y_hi is None:
        checks["position"] = True
    else:
        checks["position"] = bool(EC.arc_contour_within_position(
            cx, cy, a, b, theta, None, float(opening_deg), crop_h, crop_w,
            spec.get("position")))
    if not checks["position"]:
        return _out("position")

    # ④ not_straight（退化环 / 近直线）
    checks["not_straight"] = bool(EC.ellipse_not_straight(obj_pts, a, b)[0])
    if not checks["not_straight"]:
        return _out("not_straight")

    # ⑤ protrusion（圆周大段无墨迹 → 有明显突出）。复用阶段一的 ε 带度量（cand["_arc"]）。
    #    严格使用 EC.ELLIPSE_MAX_PROTRUSION_GAP_DEG（默认 10°），不再随"接口缺口容差"放宽。
    checks["protrusion"] = bool(EC.ellipse_max_protrusion_gap(
        obj_pts, cx, cy, a, b, theta, arc=cand.get("_arc"))[0])
    if not checks["protrusion"]:
        return _out("protrusion")

    # ⑥ filled（原图像素口径；filled=None → Knowledge Base 的 default False）
    #    ★ 严格判定，不提供 ignore_filled：Ellipse 概念的 default 是 filled=False。
    metrics = EC.ellipse_pixel_filled_metrics(img_crop, obj_pts)
    filled = False if spec.get("filled") is None else bool(spec.get("filled"))
    checks["filled"] = bool(EC.ellipse_filled_matches(filled, metrics))
    if not checks["filled"]:
        return _out("filled", metrics)
    return _out("ok", metrics)


def fake_arc_filtering(candidates, crop_h, crop_w,
                       ellipse_specs=None, img_crop=None,
                       containment_ratio=None, containment_eps=None,
                       pool=None):
    """
    【Fake arc filtering】—— Arc Detection 专属：把"已经被一个 Detected Ellipse
    吃掉"的 Arc 候选剔除（同一个闭合形状不该在 Ellipse / Arc 上各数一次）。

    Detected Ellipse 与 Detected Arc 都由【Arc Detection 自己的同一批拟合】派生，构造完全
    相同（inliers 作拟合证据 + ε 合并 outliers ⇒ object_points），差别只在判定条件：
    Ellipse 用 Basic Concept 里 Ellipse 的 Default（radius / ellipse_opening_size /
    filled / position + 非近直线 + 无明显突出），Arc 用规则 Constraints。
    详见文件顶部长注释与 detected_ellipse_from_candidate()。

    判据（用户口径）：Arc 的检测对象足迹里 >= ARC_ELLIPSE_CONTAINMENT_RATIO（90%）落在
    某个 Detected Ellipse 的足迹内 → 剔除该 Arc。单向包含，只按 Arc 自己归一化。

    ★ 本函数只属于 Arc Detection：其它模块不能调用，也不与任何模块共用常量/判据；
      它与 multi_rule_detection.overlapped_detected_object_filtering（Set 内两个 object
      之间的视觉重复否决，结论是"整个 Set 作废"）是两件完全不同的事。

    时机：全部 Arc 候选都已探测完成（Detection + Filtering 都跑完）之后、Top-K 截断之前。

    参数：
      candidates    : 已通过 4 条 Properties 的 Arc 候选列表（Detected Arc，含 object_points）
      crop_h/crop_w : 裁剪图尺寸
      ellipse_specs : Ellipse 的 Default 条件（parse_ellipse_config 的产物，由
                      multi_rule_detection.parse_arc_priority_ellipse_specs 组装：
                        rule 声明了 Ellipse → 只用 rule 声明；
                        rule 没声明 Ellipse → 用 Ellipse 概念本身兜底）；
                      None / [] → 没有可用的椭圆定义，直接放行
                      （info["reason"]="no-ellipse-declared"）
      img_crop      : 原始图像像素（filled 判定域）；有可用 Ellipse 配置时必需
      containment_ratio : 包含率阈值 θ；None 用 ARC_ELLIPSE_CONTAINMENT_RATIO(0.90)
      containment_eps   : "落在椭圆足迹内"的像素成员容差；None 用
                          ARC_ELLIPSE_CONTAINMENT_EPS(1.0 = 1px 栅格容差)
      pool          : 【Detected Ellipse 的拟合候选池】= 阶段一 Detection 产出的全部形状
                      合格的拟合（detect_arcs_topk 传 det["candidates"]）。
                      为什么不用 candidates：真正闭合的环常被 Arc 的 opening_size 下限
                      （>=10°）挡在阶段二之外，只从已通过的 Arc 里挑会永远挑不到它。
                      None → 退回用 candidates 自己当池（直接调用本函数时用）；
                      注意此时"同一条候选既算 Arc 又算 Ellipse"要求两个 opening 区间相交，
                      而 Ellipse default 0~8° 与典型 Arc 10~100° 不相交 → 通常挑不到椭圆。

    返回 (kept, info)：
      kept = 过滤后仍保留的 Arc 候选（保持原顺序）
      info = {
        "applied": bool,            # 是否真的做了比较（False → 原样返回）
        "reason": str,              # disabled / no-ellipse-declared / no-arc-candidate /
                                    # no-valid-ellipse / ok
        "containment_ratio": float, # 本次使用的 θ（包含率下限）
        "containment_eps": float,   # 本次使用的距离容差
        "n_specs": int,             # 参与判定的 Ellipse 声明数
        "n_specs_skipped": int,     # 因配置不可用而未参与的声明数
        "skipped": [...],           # 未参与原因
        "n_pool": int,              # 参与 Detected Ellipse 判定的拟合候选数
        "n_ellipses": int,          # 其中被判成 Detected Ellipse 的条数
        "ellipse_rejects": {...},   # 各条 Ellipse 条件拒绝了几个(候选×声明)组合（诊断）
        "n_rejected": int,          # 因与 Detected Ellipse 重合而被剔除的 Arc 数
        "rejected": [ {"containment_ratio", "n_inside", "n_arc_pixels",
                       "ellipse_index", "ellipse_spec_index", "ellipse_pool_index",
                       "coverage_ratio", "cx","cy","a","b","opening_direction_deg",
                       "ellipse_cx","ellipse_cy","ellipse_a","ellipse_b",
                       "ellipse_opening_deg"}, ... ],
      }
    """
    theta = (ARC_ELLIPSE_CONTAINMENT_RATIO if containment_ratio is None
             else float(containment_ratio))
    eps = (ARC_ELLIPSE_CONTAINMENT_EPS if containment_eps is None
           else float(containment_eps))
    cands = list(candidates or [])
    info = _fake_arc_filtering_info("no-ellipse-declared",
                             containment_ratio=float(theta),
                             containment_eps=float(eps))

    if not FAKE_ARC_FILTERING_ENABLED:
        info["reason"] = "disabled"
        return cands, info
    specs, skipped = _usable_ellipse_specs(ellipse_specs)
    info["n_specs"] = len(specs)
    info["n_specs_skipped"] = len(skipped)
    info["skipped"] = skipped
    if not specs:
        # 没有任何（可用的）Ellipse 定义 → 不存在"Ellipse 优先"这回事 → 不做过滤。
        return cands, info
    if not cands:
        info["reason"] = "no-arc-candidate"
        return cands, info
    if img_crop is None:
        # filled 的判定域必须是原图像素：不静默放行，也不退回拟合参数
        # （与 ellipse_detection.generate_ellipse_candidates 同一约定）。
        raise ValueError(
            "Fake arc filtering 需要原始图像像素 img_crop（例如 prep['img_crop']）："
            "判断一个拟合是不是 Detected Ellipse 时必须用原图像素判定 filled，"
            "不能用拟合椭圆参数代替。")

    # ----------------------------------------------------------
    # ① 在【Arc Detection 自己的拟合候选池】里派生 Detected Ellipse
    #    同一个拟合：inliers 作拟合证据 + ε 合并 outliers ⇒ object_points
    #    （与 Detected Arc 是同一份度量域），再按 Ellipse 的 Default 条件判
    #    "这个拟合叫不叫 Detected Ellipse"。不满足 → 它不存在（不参与比较）。
    # ----------------------------------------------------------
    roi_scale = float(max(crop_h, crop_w))
    pool_c = list(pool) if pool is not None else cands
    info["n_pool"] = len(pool_c)
    el_rej = info["ellipse_rejects"]
    ellipses = []
    for si, spec in enumerate(specs):
        for ci, c in enumerate(pool_c):
            ev = detected_ellipse_from_candidate(c, spec, crop_h, crop_w, img_crop,
                                                 roi_scale=roi_scale)
            if ev["ok"]:
                ellipses.append({"spec_index": si, "pool_index": ci,
                                 "candidate": c, "judgement": ev})
            else:
                el_rej[ev["reject_reason"]] = el_rej.get(ev["reject_reason"], 0) + 1
    info["n_ellipses"] = len(ellipses)
    if not ellipses:
        # 这一池拟合里没有一个是 Detected Ellipse → 没有可优先的对象 → Arc 全部保留。
        info["reason"] = "no-valid-ellipse"
        return cands, info

    # ----------------------------------------------------------
    # ② 单向包含率比较：Arc 足迹里 >= θ 落在某个 Detected Ellipse 足迹内 → 剔除
    # ----------------------------------------------------------
    kept = []
    for c in cands:
        arc_pts = c.get("object_points")
        best_frac, best_i, best_info = 0.0, None, None
        for i, e in enumerate(ellipses):
            frac, cinfo = _arc_contained_fraction(
                arc_pts, e["candidate"].get("object_points"), eps=eps)
            if frac > best_frac:
                best_frac, best_i, best_info = frac, i, cinfo
            if frac >= theta:
                break          # 已被这个椭圆吃掉，不必再比更小的椭圆
        if best_i is not None and best_frac >= theta:
            el = ellipses[best_i]["candidate"]
            info["rejected"].append({
                "containment_ratio": round(float(best_frac), 4),
                "n_inside": int((best_info or {}).get("n_inside", 0)),
                "n_arc_pixels": int((best_info or {}).get("n_arc_pixels", 0)),
                "ellipse_index": int(best_i),
                "ellipse_spec_index": int(ellipses[best_i]["spec_index"]),
                "ellipse_pool_index": int(ellipses[best_i]["pool_index"]),
                "coverage_ratio": float(c.get("coverage_ratio", 0.0)),
                "cx": float(c.get("cx", 0.0)), "cy": float(c.get("cy", 0.0)),
                "a": float(c.get("a", 0.0)), "b": float(c.get("b", 0.0)),
                "opening_direction_deg": c.get("opening_direction_deg"),
                "ellipse_cx": float(el.get("cx", 0.0)),
                "ellipse_cy": float(el.get("cy", 0.0)),
                "ellipse_a": float(el.get("a", 0.0)),
                "ellipse_b": float(el.get("b", 0.0)),
                "ellipse_opening_deg": (None if el.get("opening_deg") is None
                                        else round(float(el["opening_deg"]), 3)),
            })
            continue
        kept.append(c)
    info["n_rejected"] = len(info["rejected"])
    info["applied"] = True
    info["reason"] = "ok"
    return kept, info


def detect_arcs_topk(pts_all, crop_h, crop_w, position=None,
                     radius_range=None, radius_mode=None,
                     opening_size_range=None,
                     opening_direction=None, top_k=None,
                     img_crop=None, ellipse_specs=None):
    """
    【对外入口】Arc 检测，严格分三阶段执行：
      阶段一 Detection  —— generate_arc_candidates()：RANSAC 生成候选池 + 2 条形状约束
                          （单开口 + 单值弧）；把“不是一条合格弧”的候选剔除。
      阶段二 Filtering  —— ShapeConstraintFilteringFunction()：对每个候选逐条判定
                          radius / arc_opening_size / opening_direction / position
                          四条 Properties。
      阶段三 Fake arc filtering —— fake_arc_filtering()（Arc Detection 专属）：
                          全部 Arc 候选都已探测完成之后，在【阶段一的同一批拟合】上判
                          "哪一个拟合派生出 Detected Ellipse"（同一批 inliers + ε 合并
                          outliers，再按 Basic Concept 的 Ellipse Default 条件判定），
                          若某个 Detected Ellipse 已经把这条 Arc 的检测对象足迹吃掉
                          （>= ARC_ELLIPSE_CONTAINMENT_RATIO = 90% 的 Arc 像素落在椭圆
                          足迹内），则删掉该 Arc（同一块闭合笔画不该在 Ellipse / Arc 上
                          各数一次）。见文件顶部长注释。
    三个阶段之间通过候选列表传递（Detection 产出合格候选 → Filtering 统一过滤 →
    Fake arc filtering 剔除与 Detected Ellipse 重复的弧 → Top-K 截断）。

    在 radius / arc_opening_size / opening_direction / position 四个 Properties 硬约束下做【Arc】检测。
    只接收调用方传入的配置参数（position / radius / arc_opening_size / opening_direction），
    其余检测参数取自 geometric_shape_detection/settings.py；本函数不读取任何 JSON。
    参数：
      position                探测区域（归一化坐标，常识坐标 y 向上）
      radius_range            长短半轴比例区间 (lo, hi)，相对裁剪图尺度
      radius_mode             Radius 判定口径（作用于【用来探测 Arc 的 Ellipse】）：
                                "small_radius"（默认）→ 长轴、短轴【都】在区间内；
                                "big_radius"           → 至少【一个】轴在区间内。
      opening_size_range      允许的缺口角大小区间（度 [lo,hi]）
      opening_direction 允许的开口中心所指方向区间（度 [lo,hi]，数学角 y 向上）
      top_k                   最终返回条数上限 K；None 时用 settings.py 的 RANSAC_TOP_K（模块别名 TOP_K）
      img_crop                原始图像像素（如 prep["img_crop"]）。阶段三判定"这个拟合叫不叫
                              Detected Ellipse"时必须用它判定 filled（与 ellipse_detection
                              同一约定）；只在 ellipse_specs 非空时才会被用到。
      ellipse_specs           Detected Ellipse 的 Default 条件（Ellipse 配置列表，
                              parse_ellipse_config 的产物，含 position / radius_range /
                              ellipse_opening_size_range / filled；由 multi_rule_detection.
                              parse_arc_priority_ellipse_specs 组装：
                                rule 声明了 Ellipse → 只用 rule 声明；
                                一个都没声明 → 用 Ellipse 概念本身兜底）。
                              None / [] → 没有可用椭圆定义，不做阶段三过滤；
                              非空 → 用它把阶段一的拟合判成 Detected Ellipse，
                              再与 Detected Arc 比足迹包含率。
    其余检测参数（RANSAC 迭代/阈值、候选池大小等）取自 geometric_shape_detection/settings.py。

    【约束分两类（Detection 形状 / Filtering 属性）】
      · Arc Shape Hard Constraints（Detection 阶段，非 Properties）——不满足即“不是一条合格弧”，
        判定顺序（generate_arc_candidates 内）：
        ① single_opening（无多开口）：第二大白空档 > max(MULTI_OPENING_MIN_DEG,
           MULTI_OPENING_MAX_OF_OPENING×opening_deg) 剔除，n_rejected_by_multi_opening；
        ② single_valued（一个弧）：逆向弯曲/S形（映射回原图后折返）剔除，n_rejected_by_single_valued。
        （历史 ③ not_straight（近直线/rim-grazing）已于 2026-11-27 删除 —— 与 Properties 的
          opening_size 重复：直笔画的 ε 带开口 ≈ 0°，必被其下限拒绝。）
      · Properties 硬约束（Filtering 阶段，来自 JSON）——每个候选必须同时满足下面四条才返回：
        ① Radius           ：半轴 a,b 相对裁剪图尺度落在 radius_range 内（EC.radius_within）；
                            口径由 radius_mode 决定（small_radius = 两轴都在区间内；
                            big_radius = 至少一个轴在区间内）；
        ② opening_size     ：缺口角跨度 opening_deg ∈ opening_size_range；
        ③ opening_direction：缺口中心方向 ∈ opening_direction 区间（环形区间判定）；
                             （退化保护：缺口跨度接近整圈时开口方向无效，直接判失败）
        ④ position         ：实弧段轮廓整段落在 position 内（EC.arc_contour_within_position）。
    流程（★关键：先在全量候选上过滤+排序+Fake arc filtering，最后才截断 Top-K）：
      0) RANSAC 取【候选池】后，在【候选生成阶段】做 2 条形状约束（顺序：单开口 →
         单值弧）：单开口（second_gap_deg 判定）+ 单值弧（arc_single_valued），
         剔除不合格弧形状；
      1) 逐条判定 Properties 硬约束 ①②③④，只保留【全部通过】的候选，并记录各约束拒绝计数；
      2) 全部通过者只按 coverage_ratio 降序排序（arc_sort_key）；
      3) 阶段三 Fake arc filtering（Arc Detection 专属）：先在【阶段一的同一批
         拟合】上判"哪个拟合派生出 Detected Ellipse"（同一批 inliers + ε 合并 outliers，
         再按 Ellipse Default 条件：radius / ellipse_opening_size / filled / position +
         非近直线 + 无明显突出），再逐条算"Arc 的检测对象足迹里有多少比例落在这个
         Detected Ellipse 的足迹内"，>= ARC_ELLIPSE_CONTAINMENT_RATIO（90%）的 Arc 被剔除
         （fake_arc_filtering；明细见 ellipse_priority，计数见 n_rejected_by_ellipse）。
         ★ 不满足 Ellipse Default 的拟合【不是】 Detected Ellipse（它不存在），不能用来否决
         Arc；因此缺口 > 6° 的真开环弧不会被"另一个环的椭圆"带走。
         ★ Ellipse 优先是图像事实，不因 rule 里有没有写 Ellipse 而改变。
         过滤之后才截断到前 K 条。visible_pixels（= visible_arc_len）仅保留作诊断字段，
         不参与排序。Set-level 覆盖由 multi_rule_detection.rerank_steps_by_set_coverage 负责。

    返回 dict（区分“检测到”与“约束全否”）：
      {
        "candidates": [ {ellipse_params,cx,cy,a,b,theta_deg,n_inlier,coverage_ratio,
                         visible_arc_len,length_ratio,inliers,gap_direction,
                         opening_direction_deg,gap_point,opening_deg,
                         "constraints": {"radius":{...},"opening_size":{...},
                                         "opening_direction":{...},"position":{...}},
                         "detected": True, "reason": "ok"}, ... ],
                         # 已按 coverage_ratio 降序、截断到 K；
                         # visible_pixels 仅诊断，不参与排序
        "n_raw": 候选池大小,
        "n_rejected_by_radius": ..., "n_rejected_by_opening_size": ...,
        "n_rejected_by_opening_direction": ..., "n_rejected_by_multi_opening": ...,
        "n_rejected_by_single_valued": ...,
        "n_rejected_by_small": ...,
        "n_rejected_by_position": ...,
        "n_rejected_by_ellipse": 因 fake_arc_filtering（Arc 的 90% 落在某个合格椭圆
                                 足迹内）而被剔除的 Arc 数,
        "ellipse_priority": fake_arc_filtering 的 info（
                            applied / reason / containment_ratio / containment_eps /
                            n_specs / n_ellipses / n_rejected / rejected[...]）,
        "n_passed": 通过全部约束【且未被 Fake arc filtering 剔除】的候选数,
        "detected": bool(n_passed > 0),
      }
      兼容：dict 同时提供 "topk" 键 == "candidates"。
    """
    k = EC.RANSAC_TOP_K if top_k is None else int(top_k)
    # Radius 口径在入口处就归一/校验：未知写法是配置 bug，无论有没有候选都必须报错。
    radius_mode = EC.normalize_radius_mode(radius_mode)

    def _empty(n_raw=0, n_rej_ellipse=0, ellipse_priority=None):
        return {"candidates": [], "topk": [], "n_raw": n_raw,
                "n_rejected_by_radius": 0, "n_rejected_by_opening_size": 0,
                "n_rejected_by_opening_direction": 0,
                "n_rejected_by_multi_opening": 0,
                "n_rejected_by_single_valued": 0,
                "n_rejected_by_small": 0,
                "n_rejected_by_position": 0,
                "n_rejected_by_ellipse": int(n_rej_ellipse),
                "ellipse_priority": ellipse_priority,
                "n_passed": 0, "detected": False}

    # ==========================================================
    # 阶段一 Detection：生成候选池 + 3 条形状约束框定（不做用户硬约束判定）
    # ==========================================================
    det = generate_arc_candidates(pts_all, crop_h, crop_w, position=position, top_k=top_k)
    if det is None:
        return _empty(ellipse_priority=_fake_arc_filtering_info("no-foreground-points"))
    cands = det["candidates"]
    roi_scale = det["roi_scale"]
    n_raw = det["n_raw"]
    n_rej_single_valued = det["n_rejected_by_single_valued"]
    # Arc Shape Constraint（多开口）拒绝数：由 Detection 阶段统计并透传。
    n_rej_multi = det["n_rejected_by_multi_opening"]
    n_rej_small = det["n_rejected_by_small"]
    if not cands:
        out = _empty(n_raw, ellipse_priority=_fake_arc_filtering_info("no-arc-candidate"))
        out["n_rejected_by_single_valued"] = n_rej_single_valued
        out["n_rejected_by_multi_opening"] = n_rej_multi
        out["n_rejected_by_small"] = n_rej_small
        return out

    # ==========================================================
    # 阶段二 Filtering：逐条判定 4 条 Properties 硬约束
    # （radius / arc_opening_size / opening_direction / position）
    # ==========================================================
    n_rej_radius = n_rej_size = n_rej_dir = n_rej_pos = 0
    passed = []
    for c in cands:
        cx, cy, a, b, theta = c["cx"], c["cy"], c["a"], c["b"], c["theta"]
        inls = c["inliers"]
        cnt = c["n_inlier"]
        pars = c["pars"]
        length_ratio = c["length_ratio"]

        # ★ 4 条 Properties 统一由 ShapeConstraintFilteringFunction 判定（只负责计数/装配）
        #   开口中间量由 Detection 阶段算好并随候选传入，避免重复 compute_gap。
        f = ShapeConstraintFilteringFunction(
            cx, cy, a, b, theta, inls,
            c["opening_deg"], c["second_gap_deg"],
            c["gap_pt"], c["gap_dir"],
            c["opening_center_deg"], c["opening_valid"],
            crop_h, crop_w, roi_scale,
            radius_range=radius_range, radius_mode=radius_mode,
            opening_size_range=opening_size_range,
            opening_direction=opening_direction,
            position=position, cnt=cnt)
        if not f["passed"]:
            reason = f["reject_reason"]
            if reason == "radius":
                n_rej_radius += 1
            elif reason == "opening_size":
                n_rej_size += 1
            elif reason == "opening_direction":
                n_rej_dir += 1
            elif reason == "position":
                n_rej_pos += 1
            continue

        gap_dir = f["gap_direction"]
        gap_pt = f["gap_point"]
        opening_deg = f["opening_deg"]
        second_gap_deg = f["second_gap_deg"]
        opening_center_deg = f["opening_center_deg"]
        opening_valid = f["opening_valid"]
        radius_range_eff = f["radius_range_eff"]
        radius_mode_eff = f["radius_mode_eff"]
        checks = f["checks"]
        inls_out = f["inliers_in_position"]
        # 对象采样点同样限定在 position 区域内（与 inlier 一致，便于上层直接使用）
        obj_out = c.get("object_points")
        if obj_out is not None and len(obj_out) > 0:
            omask, _ = EC.position_mask(obj_out, crop_h, crop_w, position)
            obj_out = obj_out[omask]

        passed.append({
            "ellipse_params": pars,
            "cx": float(cx), "cy": float(cy),
            "a": float(a), "b": float(b),
            "theta_deg": float(np.degrees(theta)),
            "n_inlier": int(len(inls_out)),
            "coverage_ratio": float(c["coverage_ratio"]),
            "visible_arc_len": float(c["visible_arc_len"]),
            "visible_pixels": float(c["visible_pixels"]),
            "length_ratio": float(length_ratio),
            "inliers": inls_out,          # 仅诊断（RANSAC 拟合证据）
            "object_points": obj_out,     # 对象采样点（Detected Object 的度量域）
            "n_object_points": int(len(obj_out)) if obj_out is not None else 0,
            "gap_direction": gap_dir if gap_dir is not False else None,
            "opening_direction_deg": opening_center_deg,
            "gap_point": gap_pt,
            "opening_deg": float(opening_deg) if opening_deg is not None else None,
            "second_gap_deg": float(second_gap_deg) if second_gap_deg is not None else None,
            "constraints": {
                "radius": {"a_ratio": round(float(a / (roi_scale + 1e-9)), 4),
                           "b_ratio": round(float(b / (roi_scale + 1e-9)), 4),
                           "range": radius_range_eff, "mode": radius_mode_eff,
                           "ok": bool(checks["radius"])},
                "opening_size": {"value": round(float(opening_deg), 3) if opening_deg is not None else None,
                                 "range": opening_size_range, "ok": bool(checks["opening_size"])},
                "opening_direction": {"value": round(float(opening_center_deg), 3) if opening_center_deg is not None else None,
                                      "range": opening_direction,
                                      "valid": bool(opening_valid), "ok": bool(checks["opening_direction"])},
                # 注意：single_opening（无多开口）与 single_valued（一个弧）是 Detection 形状约束，
                # 进入本装配的全部已合格，故不放进 constraints（Properties），仅保留 second_gap_deg 度量。
                "position": {"ok": bool(checks["position"])},
            },
            "detected": True,
            "reason": "ok",
        })

    # 全部通过者只按 coverage_ratio 降序排序，再截断到前 K 条：
    #   不再使用 visible_pixels / n_object_points。
    #   历史：曾用 visible_arc_len 打头避免“小闭合弧顶掉大弧”；
    #   现在按用户要求改为 coverage_ratio 单键，Set-level 覆盖由
    #   multi_rule_detection.rerank_steps_by_set_coverage 处理。
    # RANSAC 内点计数不参与排序。
    passed.sort(key=arc_sort_key)

    # ==========================================================
    # 阶段三 Fake arc filtering —— 【Arc Detection 专属】
    #   时机：全部 Arc 候选都已探测完成（Detection + Filtering 都跑完）之后、Top-K 截断之前。
    #   内容：先在【阶段一的同一批拟合】上判 Detected Ellipse（同一批 inliers + ε 合并
    #         outliers，再按 Ellipse Default 条件），再与 Detected Arc 比足迹包含率：
    #         >= 90% 的 Arc 像素落在某个 Detected Ellipse 足迹内 → 剔除该 Arc。
    #   pool=det["candidates"]：真正闭合的环常被 Arc 的 opening_size 下限挡在阶段二之外，
    #         所以 Detected Ellipse 必须从【候选池】里挑，而不是从 passed 里挑。
    #   ellipse_specs 为空（没有任何可用椭圆定义）→ 原样放行（不存在"Ellipse 优先"）。
    # ==========================================================
    passed, ellipse_priority = fake_arc_filtering(
        passed, crop_h, crop_w,
        ellipse_specs=ellipse_specs, img_crop=img_crop, pool=cands)

    candidates = passed[:k]
    return {
        "candidates": candidates,
        "topk": candidates,                 # 旧调用方兼容
        "n_raw": n_raw,
        "n_rejected_by_radius": n_rej_radius,
        "n_rejected_by_opening_size": n_rej_size,
        "n_rejected_by_opening_direction": n_rej_dir,
        "n_rejected_by_multi_opening": n_rej_multi,
        "n_rejected_by_single_valued": n_rej_single_valued,
        "n_rejected_by_small": n_rej_small,
        "n_rejected_by_position": n_rej_pos,
        "n_rejected_by_ellipse": int(ellipse_priority["n_rejected"]),
        "ellipse_priority": ellipse_priority,
        "n_passed": len(passed),
        "detected": len(passed) > 0,
    }


# ===================== 说明 =====================
# 本文件是【纯 arc 检测库】，不含任何 __main__ 演示、也绝不读取 JSON / 文件。
# 调用方（如 image_recognition/multi_rule_detection.py）负责读取 digit_*.json 并组装参数：
#   · 预处理：  prep = prepare_image(img)
#   · 检测：    topk = detect_arcs_topk(prep["pts_all"], prep["crop_h"], prep["crop_w"],
#                                       position=..., radius_range=...,
#                                       opening_size_range=..., opening_direction=...,
#                                       img_crop=prep["img_crop"],
#                                       ellipse_specs=parse_arc_priority_ellipse_specs(rule, basic_props))
#   · ellipse_specs 是 Detected Ellipse 的 Default 条件（parse_ellipse_config 的产物）：
#     rule 自己声明了 Ellipse → 只用声明；一个都没声明 → 用 Ellipse 概念本身（basic_concepts.json
#     的 default）兜底；由 multi_rule_detection.parse_arc_priority_ellipse_specs 组装（本文件不读 JSON）。
#     非空时做 Fake arc filtering（见文件顶部长注释）；为空则跳过。

