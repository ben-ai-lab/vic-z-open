# ellipse_detection.py
# RANSAC 【椭圆 Ellipse】检测【纯函数库】—— 本模块绝不读取任何 JSON / 文件。
# 调用方（如 Digit 9 Recognition）从 JSON 解析好配置后，把下列【逻辑参数】作为函数入参传入：
#   position / radius / ellipse_opening_size / filled
# 其余检测参数（RANSAC 迭代/阈值、Top-K、内点下限、二值化阈值等）
# 统一集中在 geometric_shape_detection/settings.py。Radius（椭圆尺寸）只有 radius_range 一个来源。
#
# 说明：本文件只负责 Ellipse（闭合环）检测，配置项与 basic_concepts.json 中
#   Ellipse 对象的属性一致：position, radius, ellipse_opening_size, filled。
#   Arc（带开口方向 的弧）检测请使用 arc_detection.py。
#   公共函数（预处理 / 椭圆拟合 / RANSAC / 区域掩码 / 开口检测 / 实心判定）见 ellipse_common.py。
#
# 命名约定：检测区域统一用 position（不用 region）；区间参数统一用 _range 后缀。

import numpy as np

from geometric_shape_detection import ellipse_common as EC

# ================================================================
# =============  对外【纯函数库 API】（供 Recognition 调用）  =========
# ================================================================
# 调用方（Digit 9 Recognition）读取 JSON 后，把下列配置【作为参数传入本库】：
#   position / radius / ellipse_opening_size / filled。
# 本文件【不读取任何 JSON】；RANSAC、内点阈值等内部参数全部来自 geometric_shape_detection/settings.py。

# prepare_image 为公共实现，直接复用（与 line_detection.prepare_image 语义一致）
prepare_image = EC.prepare_image



def generate_ellipse_candidates(pts_all, crop_h, crop_w, position=None,
                                filled=None, top_k=None, img_crop=None):
    """
    【阶段一 Detection —— 只做候选生成 + 几何配准 + 2 条 Ellipse 形状约束，不做用户属性过滤】

    职责（严格）：
      1) 用 position 掩码取出探测区域内前景点 pts_roi（区域裁剪属于“在哪里找”，非形状约束）；
      2) RANSAC 生成椭圆候选池；
      3) 对每条候选做【几何配准 + 形状约束 + 中间量测量】：
         · 由拟合参数求 cx,cy,a,b,theta；
         · ★ Object 有效域门：b < ε(1.5px) 的拟合直接剔除（ε 带会吞掉整个内部，
           “空心环/实心点”不可分，见 EC.MIN_SEMI_MINOR_PX / EC.ellipse_band_valid）；
           被剔者计入 n_rejected_by_small；
         · ★ Shape Constraint ①：ellipse_not_straight —— 退化环（近直线）剔除：一条直笔画
           被拟合成极扁椭圆时，椭圆两条长边同时压在同一条笔画两侧（rim-grazing），整圈
           “看起来”闭合但其实是折成两半的直线。判据 = aspect（b/a）+ object_points
           弯曲度（RMS/跨度）；被剔者计入 n_rejected_by_not_straight。
         · ★ Shape Constraint ②：ellipse_max_protrusion_gap —— 圆周（按映射回原图后的
           【几何极角】分箱，Detected Object 口径）上若存在【连续一大段空箱】
           （拟合椭圆的某一段没有被真实笔画支撑），说明有明显的不规则突出 → 剔除
           （计入 n_rejected_by_protrusion）。这是“是不是一圈规整椭圆”的问题，属于形状约束。
         · compute_gap 求开口方向/缺口点/开口角 opening_deg（由映射回原图的 arc 度量）；
         · filled 总是在【原始图像像素】上计算实心/空心（None 已在入口归一成默认 False）
           metrics（solidity / has_visible_hole / hole_area / hole_diameter）。

    重要：除“退化拟合”与“形状不合格（近直线 / 明显突出）”外，本阶段【不因用户属性而丢弃】
          任何候选；radius / opening_size / filled / position 全部留到阶段二 Filtering 判定。

    返回 dict（前景点太少 → 返回 None）：
      {
        "candidates": [ {pars,cx,cy,a,b,theta,n_inlier,coverage_ratio,inliers,object_points,
                         length_ratio,gap_dir,gap_pt,opening_deg,second_gap_deg,
                         solidity,has_visible_hole,hole_area,hole_diameter,filled_metrics,
                         protrusion_ok,max_gap_deg}, ... ],
        #   coverage_ratio = ε 带覆盖的弧长占比（Object 口径，Top-K 排序键）
        #   object_points  = ε 带内的真实前景像素（Detected Object 本身，Object 属性的
        #                    唯一度量域；inliers 只是 RANSAC 拟合证据，不参与属性判定）
        #   solidity 等    = 原始图像像素口径的实心/空心度量（总是计算；None→默认 False）
        "pts_roi": pts_roi,
        "n_raw":    RANSAC 候选数,
        "n_rejected_by_not_straight": 因“退化环（近直线）”形状约束剔除的候选数,
        "n_rejected_by_protrusion": 因“明显突出”形状约束剔除的候选数,
        "n_rejected_by_small": 因“b < ε（ε 带会吞掉内部）”有效域门剔除的候选数,
        "roi_scale": max(crop_h, crop_w),
      }
    """
    # ★ filled 的默认值来自 Knowledge Base（basic_concepts.json: filled.default = false）。
    #   调用方没传（None）时代码曾把它当成“不限制 filled”，等于把 JSON 里写死的默认值
    #   悄悄放宽成“实心空心都行”。这里统一归一成 False，保证默认值真正被执行；
    #   只有显式 filled=True 才按实心判定。
    filled = False if filled is None else bool(filled)

    # filled 的判定域必须是【原始图像像素】。没有 img_crop 时绝不退回拟合椭圆参数，
    # 也不静默放行 —— 直接报错，让调用方把 prep["img_crop"] 传进来。
    if img_crop is None:
        raise ValueError(
            "filled 判定必须传入原始图像像素 img_crop（例如 prep['img_crop']）；"
            "实心/空心不能用拟合椭圆参数代替原图像素判定。")

    k = EC.RANSAC_TOP_K if top_k is None else int(top_k)
    pool = max(k, EC.RANSAC_CANDIDATE_POOL)

    mask, _rel = EC.position_mask(pts_all, crop_h, crop_w, position)
    pts_roi = pts_all[mask]
    if len(pts_roi) < EC.MARGIN_DROP_MIN_PTS:
        return None

    roi_scale = float(max(crop_h, crop_w))
    raw_cands = EC.ransac_ellipse(pts_roi, roi_size=roi_scale, top_k=pool)

    candidates = []
    n_rej_protrusion = 0
    n_rej_not_straight = 0
    n_rej_small = 0
    for (cnt, pars, inls) in raw_cands:
        axis_res = EC.ellipse_get_axis(pars)
        if axis_res is None:
            continue
        cx, cy, a, b, theta = axis_res

        # ★ 小椭圆有效性（Object 口径的有效域）：b < ε(1.5px) 时 ε 带把椭圆内部整个吞掉，
        #   “空心环 / 实心点”不可分 → 开口 / 覆盖率 / 单值弧都没有意义，直接剔除。
        #   （不满足就往下量出的属性是假的；见 EC.MIN_SEMI_MINOR_PX 的实测理由。）
        if not EC.ellipse_band_valid(a, b):
            n_rej_small += 1
            continue

        # ★★ Detected Object 的唯一度量域：object_points ★★
        #   把拟合椭圆映射回原图，取【ε 带内的真实前景像素】（dist(p, 椭圆) <= REPROJECT_EPS_PX）
        #   —— 这就是 Object 本身；以下所有 Object 属性（突出空档 / 开口 / 第二空档 / 开口方向）
        #   一律在 object_points 上度量。RANSAC inlier 只是拟合证据（稀疏，密度会污染空档大小），
        #   不参与任何对象属性判定。
        #   ★ 覆盖率 / object_points / 空档列表出自同一次 ellipse_object_arc 调用（唯一真源），
        #     后续判定复用 arc（不重复算 ε 带与弧长 LUT）。
        #   visible_arc_len = ε 带覆盖的弧长（像素），与 coverage_ratio 同源。
        arc = EC.ellipse_object_arc(pts_roi, cx, cy, a, b, theta)
        obj_pts = arc["object_points"]
        coverage_ratio = float(arc["coverage"])
        visible_arc_len = float(arc["arc_len"])

        # ★ Ellipse Shape Constraint ①：不能是【退化（近直线）环】—— 一条直笔画被拟合成
        #   极扁椭圆时，椭圆的两条长边同时压在同一条笔画两侧（rim-grazing），整圈“看起来”
        #   闭合但其实是“一条被折成两半的直线”。判据 = EC.ellipse_not_straight
        #   （aspect=b/a + object_points 弯曲度 RMS/跨度，阈值见 EC.ELLIPSE_MIN_*）。
        ns_ok, _ns_info = EC.ellipse_not_straight(obj_pts, a, b)
        if not ns_ok:
            n_rej_not_straight += 1
            continue

        # ★ Ellipse Shape Constraint ②：不能有明显突出（圆周大段无墨迹覆盖）
        prot_ok, prot_info = EC.ellipse_max_protrusion_gap(
            obj_pts, cx, cy, a, b, theta, arc=arc)
        if not prot_ok:
            n_rej_protrusion += 1
            continue

        length_ratio = (2.0 * a) / (roi_scale + 1e-9)   # 以长轴占比作为“尺寸”参考
        # ★ Object 度量（Detected Object 口径）：ε 带覆盖的弧长占比 —— 取代
        #   “内点数 / 探测区前景点数”（后者只是 RANSAC 记账）。
        #   最终 Top-K 只按 coverage_ratio 降序；visible_pixels 仅保留作诊断字段，
        #   不参与排序，也不再作 tie-breaker。
        #   判定用的是探测区【全部前景点】（原图 ink），不是 inlier 子集。
        # 缺口（开口）检测（度量域 = object_points，空档先在弧长上量再换算成角度）
        gap_dir, gap_pt, opening_deg, second_gap_deg = EC.compute_gap(
            obj_pts, cx, cy, a, b, theta, arc=arc)
        # filled 一律要计算（None 已在入口归一成默认 False）；判定域是【原始图像像素】：
        # 用实际笔画采样点 object_points 定出对象实际外轮廓，统计“外轮廓内是否被墨迹
        # 填满”与“有没有被墨迹包围的可见孔洞”。拟合椭圆参数不参与实心/空心判定。
        filled_metrics = EC.ellipse_pixel_filled_metrics(img_crop, obj_pts)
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
            "solidity": float(filled_metrics["solidity"]) if filled_metrics else None,
            "has_visible_hole": (bool(filled_metrics["has_visible_hole"])
                                 if filled_metrics else None),
            "hole_area": int(filled_metrics["hole_area"]) if filled_metrics else None,
            "hole_diameter": (float(filled_metrics["hole_diameter"])
                              if filled_metrics else None),
            "filled_metrics": filled_metrics,
            "protrusion_ok": bool(prot_ok),
            "max_gap_deg": prot_info.get("max_gap_deg"),
        })

    return {
        "candidates": candidates,
        "pts_roi": pts_roi,
        "n_raw": len(raw_cands),
        "n_rejected_by_small": n_rej_small,
        "n_rejected_by_not_straight": n_rej_not_straight,
        "n_rejected_by_protrusion": n_rej_protrusion,
        "roi_scale": roi_scale,
    }


def ShapeConstraintFilteringFunction(cx, cy, a, b, theta,
                                     opening_deg, filled_metrics,
                                     crop_h, crop_w, roi_scale,
                                     radius_range=None, radius_mode=None,
                                     ellipse_opening_size_range=None,
                                     filled=None, position=None):
    """
    【阶段二 Filtering —— Shape Constraint Filtering Function（形状约束过滤函数）】

    对【单个】已经过阶段一几何配准的椭圆候选，逐条判定下面【4 条硬约束】是否同时满足；
    任一不满足 → 该候选被拒绝（passed=False）并给出 reject_reason。

    4 条硬约束（顺序即拒绝优先级）：
      ① Radius       ：半轴 a,b 相对裁剪图尺度落在 radius_range 内（EC.radius_within）；
                        口径由 radius_mode 决定（small_radius = 两轴都在区间内；
                        big_radius = 至少一个轴在区间内）；
      ② opening_size ：缺口角跨度 opening_deg ∈ ellipse_opening_size_range；
      ③ filled       ：实心/空心。判定域是【原始图像像素】的 filled_metrics
                       （solidity + 外轮廓内被墨迹包围的可见孔洞），由 EC.ellipse_filled_matches
                       统一判定；filled=None → 按 Knowledge Base 的 filled.default=False（空心）
                       执行，**不等价于“不限制”**。
      ④ position     ：整条轮廓落在 position 内（EC.arc_contour_within_position，闭合整圈校验）。

    入参（均由阶段一 Detection 的几何配准/像素度量提供）：
      cx,cy,a,b,theta, opening_deg, filled_metrics, crop_h, crop_w, roi_scale
      radius_range / radius_mode / ellipse_opening_size_range / filled / position 为配置
      （同 detect_ellipses_topk）

    返回 dict：
      {
        "passed": bool,
        "reject_reason": str|None,   # radius/opening_size/filled/position；全通过为 "ok"
        "radius_range_eff": (lo,hi),
        "radius_mode_eff": "small_radius"|"big_radius",
        "checks": {"radius":bool,"opening_size":bool,"filled":bool,"position":bool},
      }
    本函数为【纯函数】，不读取任何 JSON / 文件，也不生成候选。
    """
    # ★ filled=None ≠ “不限制”：按 Knowledge Base（basic_concepts.json: filled.default=false）执行。
    filled = False if filled is None else bool(filled)

    # ① Radius（唯一判定入口；small/big 只改变 a、b 两轴的合成方式）
    radius_mode_eff = EC.normalize_radius_mode(radius_mode)
    radius_ok, radius_range_eff = EC.radius_within(
        a, b, roi_scale, radius_range, radius_mode=radius_mode_eff)

    # ② opening_size（Ellipse 应接近闭合）
    size_ok = True
    if ellipse_opening_size_range is not None:
        if opening_deg is None:
            size_ok = False
        else:
            lo, hi = ellipse_opening_size_range
            size_ok = (lo <= opening_deg <= hi)

    # ③ filled（实心/空心）—— 只用原图像素口径的 metrics，不看拟合椭圆内圈
    filled_ok = EC.ellipse_filled_matches(bool(filled), filled_metrics)

    # ④ position（闭合整圈轮廓落在 position 内）
    x_lo, x_hi, y_lo, y_hi = EC.position_bounds(position, crop_h, crop_w)
    has_pos_bound = not (x_lo is None and x_hi is None and y_lo is None and y_hi is None)
    position_ok = True
    if has_pos_bound:
        position_ok = bool(EC.arc_contour_within_position(
            cx, cy, a, b, theta, None, opening_deg,
            crop_h, crop_w, position))

    # —— 判定：任何一条不满足即拒绝（按优先级给出 reject_reason） ——
    if not radius_ok:
        reject_reason = "radius"
    elif not size_ok:
        reject_reason = "opening_size"
    elif not filled_ok:
        reject_reason = "filled"
    elif not position_ok:
        reject_reason = "position"
    else:
        reject_reason = "ok"

    return {
        "passed": bool(reject_reason == "ok"),
        "reject_reason": reject_reason,
        "radius_range_eff": radius_range_eff,
        "radius_mode_eff": radius_mode_eff,
        "checks": {
            "radius": bool(radius_ok),
            "opening_size": bool(size_ok),
            "filled": bool(filled_ok),
            "position": bool(position_ok),
        },
    }


def ellipse_sort_key(candidate):
    """
    【Top-K 排序键（Object Coverage Ratio 口径）】—— 单独成函数，便于诊断/AB 脚本
    monkey-patch（与 line_detection.line_sort_key、arc_detection.arc_sort_key 同一约定）。

    当前口径（2026-11 用户指定）：
      只按 coverage_ratio 降序；不再使用 visible_pixels / n_object_points。
      coverage_ratio 与 Visual Similarity 一样，都是“覆盖”语义的排序依据。
    a/b 仍保留在候选里供诊断，但不参与排序。
    Radius / opening_size / filled / position 四条 Constraint 均在 Filtering 阶段
    判定，本排序只作用于【已经通过全部 Constraint】的候选，不改变约束本身。
    RANSAC 内点数 / inliers 不参与排序（拟合证据，不是对象属性）。
    """
    return (-float(candidate["coverage_ratio"]),)


def detect_ellipses_topk(pts_all, crop_h, crop_w, position=None,
                         radius_range=None, radius_mode=None,
                         ellipse_opening_size_range=None,
                         filled=None, top_k=None, img_crop=None):
    """
    【对外入口】Ellipse 检测，严格分两阶段执行：
      阶段一 Detection  —— generate_ellipse_candidates()：RANSAC 生成候选池 + 1 条形状约束
                          （不能有明显突出：圆周大段无 inlier 支撑即剔除）。
      阶段二 Filtering  —— ShapeConstraintFilteringFunction()：对每个候选逐条判定
                          Radius / opening_size / filled / position 四条 Properties。
    两阶段之间通过候选列表传递（Detection 产出合格候选 → Filtering 统一过滤 → Top-K 截断）。

    在 Radius / opening_size / filled / position 四个 Properties 硬约束下做【椭圆 Ellipse】检测。
    只接收调用方传入的配置参数（position / radius / ellipse_opening_size / filled），
    其余检测参数取自 geometric_shape_detection/settings.py；本函数不读取任何 JSON。
    参数：
      position                   探测区域（归一化坐标，常识坐标 y 向上）
      radius_range               长短半轴比例区间 (lo, hi)，相对裁剪图尺度
      radius_mode                Radius 判定口径：
                                    "small_radius"（默认）→ 长轴、短轴【都】在区间内；
                                    "big_radius"           → 至少【一个】轴在区间内。
                                  只作用于 detect_ellipses_topk 检测到的 Ellipse 本身。
      ellipse_opening_size_range 允许的缺口角大小区间（度 [lo,hi]）；Ellipse 闭合时约 [0,5]
      filled                     是否为实心椭圆（True=实心，False=空心；作为硬约束真实判定）
                                 为 None 时按 Knowledge Base 的 filled.default = False（空心）执行；
                                  不再表示“不限制”（缺省值绝不静默放宽硬约束）。
      top_k                      最终返回条数上限 K；None 时用 ellipse_common.RANSAC_TOP_K
      img_crop                   原始图像像素（与 pts_all 同坐标，如 prep["img_crop"]）。
                                  filled 一律【必须】提供（None 也会归一成默认 False）：实心/空心只在原图像素上判定，
                                  绝不退回用拟合椭圆的内圈覆盖率。

    【约束分两类（Detection 形状 / Filtering 属性）】
      · Ellipse Shape Hard Constraints（Detection 阶段，非 Properties）：
        ① not_straight：退化环（近直线）剔除 —— aspect=b/a 与 object_points 弯曲度
           （RMS/跨度）同时过低即判“一条直笔画被折成两半的椭圆”，剔除数计入
           n_rejected_by_not_straight（阈值见 EC.ELLIPSE_MIN_ASPECT /
           EC.ELLIPSE_MIN_STRAIGHTNESS）；
        ② no_protrusion：不能有明显突出——把 object_points 映射回原图椭圆后按【几何极角】
           分箱，圆周最大连续空角度 > ELLIPSE_MAX_PROTRUSION_GAP_DEG 即“不是一圈规整
           椭圆”，在阶段一剔除（计入 n_rejected_by_protrusion）。
      · Properties 硬约束（Filtering 阶段，来自 JSON）——每个候选必须同时满足下面四条才返回：
        ① Radius        ：半轴 a,b 相对裁剪图尺度落在 radius_range 内（EC.radius_within）；
                          口径由 radius_mode 决定（small_radius = 两轴都在区间内；
                          big_radius = 至少一个轴在区间内）；
        ② opening_size  ：缺口角跨度 opening_deg ∈ ellipse_opening_size_range；
        ③ filled        ：实心/空心。判定域是【原始图像像素】：
                          · 用真实笔画采样点 object_points 的凸包作“实际外轮廓”；
                          · solidity = 外轮廓内被墨迹填满的像素数 / 外轮廓面积；
                          · 外轮廓内被墨迹包围、面积/内切直径足够大的孔洞；
                          · filled=True （实心）：无可见孔洞且 solidity >=
                            ELLIPSE_FILLED_MIN_SOLIDITY 才通过；
                          · filled=False（空心）：有可见孔洞或 solidity < 阈值 才通过；
                          · 泄漏孔（被细缝连到外部）不算“被包围”，由 solidity 下降兜底；
                          · filled=None → 按 filled.default=False（空心）执行，不再等于“不限制”。
        ④ position      ：整条轮廓落在 position 内（EC.arc_contour_within_position，闭合整圈校验）。

    返回 dict（区分“检测到”与“约束全否”）：
      {
        "candidates": [ {ellipse_params,cx,cy,a,b,theta_deg,n_inlier,coverage_ratio,
                         visible_arc_len,visible_pixels,length_ratio,inliers,filled,
                         solidity,has_visible_hole,
                         hole_area,hole_diameter,gap_direction,gap_point,opening_deg,
                         "constraints": {"radius":{...},"opening_size":{...},
                                         "filled":{...},"position":{...}},
                         "detected": True, "reason": "ok"}, ... ],
                         # 已按 coverage_ratio 降序、截断到 K；
                         # visible_pixels 仅作诊断字段，不参与排序/tie-break
        "n_raw": 候选池大小,
        "n_rejected_by_radius": ..., "n_rejected_by_opening_size": ...,
        "n_rejected_by_filled": ..., "n_rejected_by_protrusion": ...,
        "n_rejected_by_not_straight": ..., "n_rejected_by_small": ...,
        "n_rejected_by_position": ...,
        "n_passed": 通过全部约束的候选数,
        "detected": bool(n_passed > 0),
      }
      兼容：dict 同时提供 "topk" 键 == "candidates"。
    """
    k = EC.RANSAC_TOP_K if top_k is None else int(top_k)
    # Radius 口径在入口处就归一/校验：未知写法是配置 bug，无论有没有候选都必须报错。
    radius_mode = EC.normalize_radius_mode(radius_mode)

    # ★ filled 的默认值来自 Knowledge Base（basic_concepts.json: filled.default = false）。
    #   调用方没传（None）时代码曾把它当成“不限制 filled”，等于把 JSON 里写死的默认值
    #   悄悄放宽成“实心空心都行”。这里统一归一成 False，保证默认值真正被执行；
    #   只有显式 filled=True 才按实心判定。
    filled = False if filled is None else bool(filled)

    def _empty(n_raw=0):
        return {"candidates": [], "topk": [], "n_raw": n_raw,
                "n_rejected_by_radius": 0, "n_rejected_by_opening_size": 0,
                "n_rejected_by_filled": 0, "n_rejected_by_protrusion": 0,
                "n_rejected_by_not_straight": 0, "n_rejected_by_small": 0,
                "n_rejected_by_position": 0,
                "n_passed": 0, "detected": False}

    # ==========================================================
    # 阶段一 Detection：生成候选池 + 2 条形状约束（近直线 / 明显突出）+ 中间量测量
    #                   —— 不做任何用户属性判定
    # ==========================================================
    det = generate_ellipse_candidates(pts_all, crop_h, crop_w, position=position,
                                      filled=filled, top_k=top_k, img_crop=img_crop)
    if det is None:
        return _empty()
    cands = det["candidates"]
    roi_scale = det["roi_scale"]
    n_raw = det["n_raw"]
    # Ellipse Shape Constraint（退化环 / 明显突出 / 小到 ε 带吞掉内部）拒绝数：由 Detection 统计并透传。
    n_rej_protrusion = det.get("n_rejected_by_protrusion", 0)
    n_rej_not_straight = det.get("n_rejected_by_not_straight", 0)
    n_rej_small = det.get("n_rejected_by_small", 0)
    if not cands:
        out = _empty(n_raw)
        out["n_rejected_by_protrusion"] = n_rej_protrusion
        out["n_rejected_by_not_straight"] = n_rej_not_straight
        out["n_rejected_by_small"] = n_rej_small
        return out

    # position 几何约束的边界（图像坐标），用于把 inlier 裁剪到 position 内。
    x_lo, x_hi, y_lo, y_hi = EC.position_bounds(position, crop_h, crop_w)
    has_pos_bound = not (x_lo is None and x_hi is None and y_lo is None and y_hi is None)

    # ==========================================================
    # 阶段二 Filtering：逐条判定 4 条硬约束
    # ==========================================================
    n_rej_radius = n_rej_size = n_rej_filled = n_rej_pos = 0
    passed = []
    for c in cands:
        cx, cy, a, b, theta = c["cx"], c["cy"], c["a"], c["b"], c["theta"]
        pars = c["pars"]
        inls = c["inliers"]
        length_ratio = c["length_ratio"]
        opening_deg = c["opening_deg"]
        gap_dir = c["gap_dir"]
        gap_pt = c["gap_pt"]
        filled_metrics = c.get("filled_metrics")

        f = ShapeConstraintFilteringFunction(
            cx, cy, a, b, theta, opening_deg, filled_metrics,
            crop_h, crop_w, roi_scale,
            radius_range=radius_range, radius_mode=radius_mode,
            ellipse_opening_size_range=ellipse_opening_size_range,
            filled=filled, position=position)
        if not f["passed"]:
            reason = f["reject_reason"]
            if reason == "radius":
                n_rej_radius += 1
            elif reason == "opening_size":
                n_rej_size += 1
            elif reason == "filled":
                n_rej_filled += 1
            elif reason == "position":
                n_rej_pos += 1
            continue

        radius_range_eff = f["radius_range_eff"]
        radius_mode_eff = f["radius_mode_eff"]
        checks = f["checks"]

        # inlier 严格限定在 position 区域内（保证返回给上层/相似度的点不越界）。
        inls_out = inls
        obj_out = c.get("object_points")
        if has_pos_bound:
            def _clip_to_pos(pts):
                if pts is None or len(pts) == 0:
                    return pts
                px, py = pts[:, 0], pts[:, 1]
                keep = np.ones(len(pts), dtype=bool)
                if x_lo is not None:
                    keep &= (px >= x_lo)
                if x_hi is not None:
                    keep &= (px <= x_hi)
                if y_lo is not None:
                    keep &= (py >= y_lo)
                if y_hi is not None:
                    keep &= (py <= y_hi)
                return pts[keep]
            inls_out = _clip_to_pos(inls)
            obj_out = _clip_to_pos(obj_out)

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
            "filled": filled,
            "solidity": (round(float(c["solidity"]), 4)
                         if c.get("solidity") is not None else None),
            "has_visible_hole": c.get("has_visible_hole"),
            "hole_area": c.get("hole_area"),
            "hole_diameter": (round(float(c["hole_diameter"]), 2)
                              if c.get("hole_diameter") is not None else None),
            "gap_direction": gap_dir if gap_dir is not False else None,
            "gap_point": gap_pt,
            "opening_deg": float(opening_deg) if opening_deg is not None else None,
            "constraints": {
                "radius": {"a_ratio": round(float(a / (roi_scale + 1e-9)), 4),
                           "b_ratio": round(float(b / (roi_scale + 1e-9)), 4),
                           "range": radius_range_eff, "mode": radius_mode_eff,
                           "ok": bool(checks["radius"])},
                "opening_size": {"value": round(float(opening_deg), 3) if opening_deg is not None else None,
                                 "range": ellipse_opening_size_range, "ok": bool(checks["opening_size"])},
                "filled": {"value": filled,
                           "solidity": (round(float(c["solidity"]), 4)
                                        if c.get("solidity") is not None else None),
                           "has_visible_hole": c.get("has_visible_hole"),
                           "hole_area": c.get("hole_area"),
                           "hole_diameter": (round(float(c["hole_diameter"]), 2)
                                             if c.get("hole_diameter") is not None else None),
                           "ok": bool(checks["filled"])},
                "position": {"ok": bool(checks["position"])},
            },
            "detected": True,
            "reason": "ok",
        })

    # 全部通过者只按 coverage_ratio 降序排序，再截断到前 K 条；
    # 不再使用 visible_pixels / n_object_points。
    # RANSAC 内点计数不参与排序。Constraint 仍在 Filtering 阶段判定，排序不改变约束。
    passed.sort(key=ellipse_sort_key)
    candidates = passed[:k]
    return {
        "candidates": candidates,
        "topk": candidates,                 # 旧调用方兼容
        "n_raw": n_raw,
        "n_rejected_by_radius": n_rej_radius,
        "n_rejected_by_opening_size": n_rej_size,
        "n_rejected_by_filled": n_rej_filled,
        "n_rejected_by_protrusion": n_rej_protrusion,
        "n_rejected_by_not_straight": n_rej_not_straight,
        "n_rejected_by_small": n_rej_small,
        "n_rejected_by_position": n_rej_pos,
        "n_passed": len(passed),
        "detected": len(passed) > 0,
    }


# ===================== 说明 =====================
# 本文件是【纯椭圆检测库】，不含任何 __main__ 演示、也绝不读取 JSON / 文件。
# 调用方（如 image_recognition/multi_rule_detection.py）负责读取 digit_*.json 并组装参数：
#   · 预处理：  prep = prepare_image(img)
#   · 检测：    topk = detect_ellipses_topk(prep["pts_all"], prep["crop_h"], prep["crop_w"],
#                                           position=..., radius_range=...,
#                                           ellipse_opening_size_range=..., filled=...)
