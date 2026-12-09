# ellipse_common.py
# RANSAC 椭圆【公共函数库】—— arc_detection.py 与 ellipse_detection.py 共享的椭圆拟合 / 预处理 /
# 区域掩码 / 开口检测 / 实心判定等函数，全部集中于此，避免两份逐字重复。
# 本模块【不读取任何 JSON / 文件】；全部可调常量集中在 geometric_shape_detection/settings.py。
#
# 命名约定（与 basic_concepts.json 严格对齐）：
#   · 检测区域一律称 position（不用 region）；
#   · 所有区间参数一律用 _range 后缀（不用 _interval）。

import numpy as np
from skimage.transform import rotate
from skimage.measure import label, regionprops
from skimage.morphology import binary_erosion, convex_hull_image, medial_axis

# ================================================================
# ==========  可调参数统一定义在 settings.py（此处仅引入）  ========
# ================================================================
# 二值化 / RANSAC / 形状约束 / 实心判定等全部可调参数集中在
# geometric_shape_detection/settings.py。这里 import 进本模块命名空间，
# 保持模块内旧引用（EC.XXX）与外部调用方 / 诊断脚本完全兼容。
from geometric_shape_detection.detection_settings import (
    BINARY_THRESH,
    MARGIN_DROP_MIN_PTS,
    MARGIN_PAD,
    RANSAC_NUM_ITER,
    RANSAC_INLIER_THRESH,
    RANSAC_MIN_INLIER_RATIO,
    RANSAC_TOP_K,
    RANSAC_CANDIDATE_POOL,
    MIN_POINTS_FOR_ARC,
    MIN_REPROJECTED_ARC_DEG,
    ARC_MIN_ASPECT,
    ARC_MIN_STRAIGHTNESS,
    ELLIPSE_MIN_ASPECT,
    ELLIPSE_MIN_STRAIGHTNESS,
    OBJECT_TOL_PX,
    OBJECT_CONTOUR_SAMPLES,
    REPROJECT_EPS_PX,
    OBJECT_VISIBILITY_TOL_PX,
    MIN_SEMI_MINOR_PX,
    OBJECT_SIGHT_HALF_PX,
    ARC_GAP_FLOOR_PX,
    SINGLE_VALUED_MAX_GAP_DEG,
    MULTI_OPENING_MIN_DEG,
    MULTI_OPENING_MAX_OF_OPENING,
    ELLIPSE_PROTRUSION_NBINS,
    ELLIPSE_MAX_PROTRUSION_GAP_DEG,
    ELLIPSE_FILLED_WINDOW_MARGIN,
    ELLIPSE_FILLED_MIN_HOLE_AREA,
    ELLIPSE_FILLED_MIN_HOLE_DIAMETER,
    ELLIPSE_FILLED_HOLE_SCALE_ENABLED,
    ELLIPSE_FILLED_MIN_HOLE_REL_AREA,
    ELLIPSE_FILLED_MIN_HOLE_REL_DIAMETER,
    ELLIPSE_FILLED_MIN_SOLIDITY,
    OPENING_DIR_MAX_VALID_DEG,
    POSITION_TOL_PX,
    POSITION_CONTOUR_SAMPLES,
    POSITION_CLOSED_OPENING_DEG,
    DESKEW_MIN_AREA,
    DESKEW_MIN_ASPECT,
)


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


def ellipse_pixel_filled_metrics(img_crop, object_points, margin=None):
    """
    用【原始图像像素】判定实心 / 空心（不按拟合椭圆划内圈）。

    参数：
      img_crop       原始图像（已做统一预处理/裁剪，且与检测坐标一致）；二值化用 BINARY_THRESH
      object_points  候选椭圆上【实际落在笔画上】的对象采样点（原图坐标 Nx2）
      margin         局部窗口向外扩的像素数（默认 ELLIPSE_FILLED_WINDOW_MARGIN）

    返回 dict（像素/采样点不足、无法判定时返回 None）：
      {
        "solidity":         外轮廓内被墨迹填满的比例（0~1），
        "has_visible_hole": 外轮廓内是否存在被墨迹包围的“肉眼可见”孔洞,
        "hole_area":        最大可见孔洞的像素面积,
        "hole_diameter":    最大可见孔洞的最大内切直径（像素）,
        "bbox":             (x0, x1, y0, y1) 局部窗口,
      }

    说明：
      · “外轮廓”= object_points（真实笔画采样点）的凸包，不是拟合椭圆的 (cx,cy,a,b,theta)；
      · solidity 只数【原图二值像素】在外轮廓内被墨迹填满的比例；
      · 外轮廓内被墨迹包围的空白 = 可见孔洞；与 hull 边界相连的缺口不算孔洞，
        但缺口大时 solidity 会下降（空心的泄漏孔也由 solidity 兜底）；
      · 只有同时满足面积 / 内切直径下限的孔洞才算“可见孔洞”（过滤细缝与栅格噪点）。
        这两个下限【随对象尺寸自适应】：大对象用绝对下限
        （ELLIPSE_FILLED_MIN_HOLE_AREA / _DIAMETER），小对象按比例下调
        （ELLIPSE_FILLED_MIN_HOLE_REL_AREA / _REL_DIAMETER）。原因见常量区注释。
    """
    if img_crop is None or object_points is None:
        return None

    pts = np.asarray(object_points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
        return None

    img = np.asarray(img_crop)
    if img.ndim != 2:
        return None
    h, w = img.shape

    margin = ELLIPSE_FILLED_WINDOW_MARGIN if margin is None else int(margin)
    x0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
    x1 = min(w - 1, int(np.ceil(pts[:, 0].max())) + margin)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
    y1 = min(h - 1, int(np.ceil(pts[:, 1].max())) + margin)
    if x1 < x0 or y1 < y0:
        return None

    # 只二值化局部窗口：filled 度量只看对象自身外轮廓附近，无需处理整幅图。
    local = img[y0:y1 + 1, x0:x1 + 1] > BINARY_THRESH
    lh, lw = local.shape

    # 真实笔画采样点 → 实际外轮廓（凸包）。拟合椭圆的 a/b/theta 不参与。
    sample_mask = np.zeros_like(local, dtype=bool)
    sx = np.clip(np.round(pts[:, 0]).astype(int) - x0, 0, lw - 1)
    sy = np.clip(np.round(pts[:, 1]).astype(int) - y0, 0, lh - 1)
    sample_mask[sy, sx] = True
    if int(np.count_nonzero(sample_mask)) < 3:
        return None
    hull = convex_hull_image(sample_mask)
    hull_area = int(np.count_nonzero(hull))
    if hull_area <= 0:
        return None

    ink = local & hull
    ink_area = int(np.count_nonzero(ink))
    if ink_area < 3:
        return None
    solidity = float(ink_area) / float(hull_area)

    # 外轮廓内没有被墨迹填充、且被墨迹包围的空白 = 可见孔洞。
    # 注意：与 hull 边界相连的空白是“外轮廓上的缺口”（如椭圆开口/缺口），不是孔洞；
    #       这种缺口若大，会由 solidity 下降体现，不会被误当成孔洞。
    empty = hull & (~ink)
    empty_labels, n_empty = label(empty, return_num=True)

    # ★ 孔洞下限随对象尺寸自适应（只向下放宽，绝不超过绝对值）：
    #   hull 短边 12~18px 的粗笔画小圈，圈内真实孔洞只有 1~2px；若用 4px²/3px 的
    #   绝对下限，真正闭合的环会被误判成实心 → 不存在 Detected Ellipse。
    if ELLIPSE_FILLED_HOLE_SCALE_ENABLED:
        hull_ys, hull_xs = np.nonzero(hull)
        hull_short = float(min(hull_xs.max() - hull_xs.min() + 1,
                               hull_ys.max() - hull_ys.min() + 1))
        min_hole_area = max(1, min(int(ELLIPSE_FILLED_MIN_HOLE_AREA),
                                   int(round(ELLIPSE_FILLED_MIN_HOLE_REL_AREA
                                             * hull_area))))
        min_hole_diameter = max(1.0, min(float(ELLIPSE_FILLED_MIN_HOLE_DIAMETER),
                                         float(ELLIPSE_FILLED_MIN_HOLE_REL_DIAMETER)
                                         * hull_short))
    else:
        min_hole_area = int(ELLIPSE_FILLED_MIN_HOLE_AREA)
        min_hole_diameter = float(ELLIPSE_FILLED_MIN_HOLE_DIAMETER)

    hull_boundary = hull & (~binary_erosion(hull, footprint=np.ones((3, 3), bool)))
    border_ids = np.unique(empty_labels[hull_boundary & empty])
    max_hole_area = 0
    max_hole_diameter = 0.0
    has_visible_hole = False
    for hole_id in range(1, int(n_empty) + 1):
        if hole_id in border_ids:
            continue
        one = (empty_labels == hole_id)
        area = int(np.count_nonzero(one))
        if area < min_hole_area:
            # 面积都不到下限，内切直径不可能达到下限；跳过 medial_axis 省时。
            continue
        # medial_axis 的 return_distance 即“到最近边界的距离”（内切圆半径）；
        # 最大内切直径 = 2 * 最大半径。只用于过滤 1~2px 的细缝/栅格噪点。
        _, dist = medial_axis(one, return_distance=True)
        diameter = float(np.max(dist) * 2.0) if dist.size else 0.0
        if diameter < min_hole_diameter:
            # 面积够但太细（细缝/栅格噪点），不算“可见孔洞”。
            continue
        # 只要【任意一个】孔洞同时满足面积与内切直径下限，就存在可见孔洞；
        # 输出记录其中面积最大的那个（不能只看最大面积：最大面积可能是一条细缝）。
        has_visible_hole = True
        if area > max_hole_area or (area == max_hole_area and diameter > max_hole_diameter):
            max_hole_area = area
            max_hole_diameter = diameter

    return {
        "solidity": float(min(max(solidity, 0.0), 1.0)),
        "has_visible_hole": has_visible_hole,
        "hole_area": int(max_hole_area),
        "hole_diameter": float(max_hole_diameter),
        "bbox": (int(x0), int(x1), int(y0), int(y1)),
    }


def ellipse_filled_matches(filled, metrics):
    """
    用原图像素口径的 metrics 判定“是否符合 filled=True/False”。

    · filled=True （实心）：外轮廓内没有可见孔洞，且墨迹填满实际外轮廓
      （solidity >= ELLIPSE_FILLED_MIN_SOLIDITY）；
    · filled=False（空心）：外轮廓内有可见孔洞，或墨迹明显没填满实际外轮廓
      （泄漏孔被细缝连到外部时不算“被包围”，但 solidity 会明显偏低）；
    · metrics 为 None（没有原图像素/采样点不足）→ False（fail-closed，绝不静默放行）。
    """
    if metrics is None:
        return False
    solidity = float(metrics.get("solidity", 0.0))
    has_hole = bool(metrics.get("has_visible_hole", False))
    if bool(filled):
        return (not has_hole) and (solidity >= ELLIPSE_FILLED_MIN_SOLIDITY)
    return has_hole or (solidity < ELLIPSE_FILLED_MIN_SOLIDITY)


# OPENING_DIR_MAX_VALID_DEG / POSITION_* / DESKEW_* 等可调常量已随参数区
# 统一移到 geometric_shape_detection/settings.py，并在文件顶部 import 回本模块。

# ================================================================
# ==================  预处理 / 扶正  ==============================
# ================================================================
def deskew_to_vertical(img):
    """
    用 skimage regionprops 的 orientation（主轴相对竖直列轴的角度，正=顺时针偏离竖直）
    旋转 -orientation 把主轴扶正到竖直。只统计【最大连通域】，抗碎笔画/噪点干扰。
    退化保护：最大连通域过小、或长宽比接近 1（方向不可靠）时直接返回原图，避免乱转。
    """
    b = (img > BINARY_THRESH)
    lab = label(b)
    props = regionprops(lab)
    if not props:
        return img
    p = max(props, key=lambda r: r.area)        # 取最大连通域
    if p.area < DESKEW_MIN_AREA:
        return img

    # 长宽比保护：用区域 bbox 的较长边 / 较短边判断是否接近方形
    minr, minc, maxr, maxc = p.bbox
    h = max(maxr - minr, 1)
    w = max(maxc - minc, 1)
    aspect = max(h, w) / min(h, w)
    if aspect < DESKEW_MIN_ASPECT:
        return img

    orient_deg = np.degrees(p.orientation)      # 主轴偏离竖直的角度

    img_rot = rotate(
        img.astype(float),
        angle=-orient_deg,                      # 旋转 -orientation 扶正到竖直
        resize=False,
        order=1,
        mode="constant",
        cval=0,
        preserve_range=True
    )
    return img_rot


def prepare_image(img):
    """
    统一预处理：先扶正，再去 margin 裁剪到前景 bbox，最后在裁剪图里取前景点。
    返回 dict：{img, img_crop, crop_h, crop_w, x0, y0, pts_all}；前景太少返回 None。
    """
    img = deskew_to_vertical(img)

    binary_full = (img > BINARY_THRESH)
    ys_f, xs_f = np.where(binary_full)
    if len(xs_f) < MARGIN_DROP_MIN_PTS:
        return None
    x0, x1 = xs_f.min(), xs_f.max()
    y0, y1 = ys_f.min(), ys_f.max()
    H_img, W_img = img.shape
    x0 = max(0, x0 - MARGIN_PAD)
    y0 = max(0, y0 - MARGIN_PAD)
    x1 = min(W_img - 1, x1 + MARGIN_PAD)
    y1 = min(H_img - 1, y1 + MARGIN_PAD)
    img_crop = img[y0:y1+1, x0:x1+1]
    crop_h, crop_w = img_crop.shape

    binary = (img_crop > BINARY_THRESH).astype(bool)
    y_all, x_all = np.where(binary)
    pts_all = np.column_stack([x_all, y_all])
    if len(pts_all) < MARGIN_DROP_MIN_PTS:
        return None

    return {
        "img": img, "img_crop": img_crop,
        "crop_h": crop_h, "crop_w": crop_w,
        "x0": x0, "y0": y0, "pts_all": pts_all,
    }


# ================================================================
# ==================  区域掩码  ==================================
# ================================================================
def position_mask(pts_all, crop_h, crop_w, position):
    """
    按 position 配置（常识坐标 y 向上）过滤前景点，返回 (mask, rel_label)。
    position 形如 {"y":[lo,hi]} / {"x":[lo,hi]} / [ {...}, {...} ]（union）。
    """
    def _one(reg):
        if not isinstance(reg, dict):
            return None, None
        if "y" in reg and isinstance(reg["y"], (list, tuple)) and len(reg["y"]) == 2:
            lo, hi = float(reg["y"][0]), float(reg["y"][1])
            y_lo, y_hi = 1.0 - hi, 1.0 - lo          # 常识坐标→图像坐标翻转
            coord = pts_all[:, 1]
            m = (coord >= y_lo * crop_h) & (coord <= y_hi * crop_h)
            name = "top" if (lo + hi) / 2.0 >= 0.5 else "bottom"
            return m, f"{name}[y:{lo:.2f}~{hi:.2f}]"
        if "x" in reg and isinstance(reg["x"], (list, tuple)) and len(reg["x"]) == 2:
            lo, hi = float(reg["x"][0]), float(reg["x"][1])
            coord = pts_all[:, 0]
            m = (coord >= lo * crop_w) & (coord <= hi * crop_w)
            name = "right_side" if (lo + hi) / 2.0 >= 0.5 else "left_side"
            return m, f"{name}[x:{lo:.2f}~{hi:.2f}]"
        return None, None

    if position is None:
        return np.ones(len(pts_all), dtype=bool), "全图"
    if isinstance(position, dict):
        m, label = _one(position)
        if m is None:
            return np.ones(len(pts_all), dtype=bool), "全图"
        return m, label
    if isinstance(position, (list, tuple)):
        masks, labels = [], []
        for reg in position:
            m, label = _one(reg)
            if m is not None:
                masks.append(m)
                labels.append(label)
        if not masks:
            return np.ones(len(pts_all), dtype=bool), "全图"
        mask = np.zeros(len(pts_all), dtype=bool)
        for m in masks:
            mask |= m
        return mask, " | ".join(labels)
    return np.ones(len(pts_all), dtype=bool), "全图"


def position_bounds(position, crop_h, crop_w):
    """
    把 position 配置转换成【图像坐标】下的矩形边界 (x_lo, x_hi, y_lo, y_hi)。
    · 未约束的轴返回 None（表示该轴不设边界）；
    · 常识坐标 y 向上 → 图像坐标 y 向下翻转（y_lo=1-hi, y_hi=1-lo），与 position_mask 一致；
    · x 轴方向一致，不翻转。
    · position 为 union（list）时取各矩形的【外接并集】边界（用于越界判定只需最宽松外包）。
    返回 (x_lo, x_hi, y_lo, y_hi)（像素坐标），position 为 None 时全 None。
    """
    x_lo = x_hi = y_lo = y_hi = None

    def _merge(reg):
        nonlocal x_lo, x_hi, y_lo, y_hi
        if not isinstance(reg, dict):
            return
        if "y" in reg and isinstance(reg["y"], (list, tuple)) and len(reg["y"]) == 2:
            lo, hi = float(reg["y"][0]), float(reg["y"][1])
            ry_lo, ry_hi = (1.0 - hi) * crop_h, (1.0 - lo) * crop_h
            y_lo = ry_lo if y_lo is None else min(y_lo, ry_lo)
            y_hi = ry_hi if y_hi is None else max(y_hi, ry_hi)
        if "x" in reg and isinstance(reg["x"], (list, tuple)) and len(reg["x"]) == 2:
            lo, hi = float(reg["x"][0]), float(reg["x"][1])
            rx_lo, rx_hi = lo * crop_w, hi * crop_w
            x_lo = rx_lo if x_lo is None else min(x_lo, rx_lo)
            x_hi = rx_hi if x_hi is None else max(x_hi, rx_hi)

    if position is None:
        return None, None, None, None
    if isinstance(position, dict):
        _merge(position)
    elif isinstance(position, (list, tuple)):
        for reg in position:
            _merge(reg)
    return x_lo, x_hi, y_lo, y_hi


def _ellipse_contour_points(cx, cy, a, b, theta, n):
    """
    按参数方程采样椭圆整圈轮廓点（图像坐标）。
    theta 为 ellipse_get_axis 返回的主轴角（弧度，作用于 x/y 的旋转）。
    返回 (samples[N,2], t_param[N])，t_param ∈ [0, 2π) 为参数角。
    """
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    ct_th, st_th = np.cos(theta), np.sin(theta)
    # 椭圆参数点：(a·cos t, b·sin t) 再旋转 theta
    #   x = cx + (a·cos t)·cosθ - (b·sin t)·sinθ
    #   y = cy + (a·cos t)·sinθ + (b·sin t)·cosθ
    x = cx + a * ct * ct_th - b * st * st_th
    y = cy + a * ct * st_th + b * st * ct_th
    pts = np.column_stack([x, y])
    return pts, t


def arc_contour_within_position(cx, cy, a, b, theta, opening_center_deg,
                                opening_deg, crop_h, crop_w, position,
                                tol=None):
    """
    判定椭圆【实弧段】轮廓是否落在 position 区域内（用于 position 几何约束）。

    语义（与用户约定一致）：
      · Arc：开口(opening)方向那一段是【虚的】，不做越界约束；只校验【实弧段】。
      · Ellipse（闭合，opening_deg 很小/None）：校验整条轮廓。
      · 有容差 POSITION_TOL_PX：实弧段轮廓点允许越出边界不超过该像素数（“一丁点误差”）。

    参数：
      cx, cy, a, b, theta       ellipse_get_axis 的结果（图像坐标，半轴 a>=b）
      opening_center_deg        开口中心所指方向（数学角或图像角均可，调用方已按其约定给）
      opening_deg               开口角跨度（度）；None 或 < POSITION_CLOSED_OPENING_DEG 视为闭合
      position                  原始 position 配置（dict / list / None）
    返回 True 表示【在区域内（含容差）】，False 表示越界。
    position 为 None（不设区域）或未给出任何轴边界 → 直接 True。
    """
    if tol is None:
        tol = POSITION_TOL_PX
    x_lo, x_hi, y_lo, y_hi = position_bounds(position, crop_h, crop_w)
    if x_lo is None and x_hi is None and y_lo is None and y_hi is None:
        return True   # 无区域约束

    pts, t = _ellipse_contour_points(cx, cy, a, b, theta, POSITION_CONTOUR_SAMPLES)

    # 判断是否闭合环（Ellipse）：开口太小、或未提供开口方向（Ellipse 无方向）→ 校验整圈
    closed = (opening_deg is None) or (opening_deg < POSITION_CLOSED_OPENING_DEG) \
        or (opening_center_deg is None)
    if closed:
        check_pts = pts
    else:
        # Arc：排除开口方向那一段“虚弧”。
        # 计算每个采样点在【椭圆自身参数系】下相对中心的方向角，判断是否落在开口区间内。
        # 先把开口中心方向换算成参数角：把 (dx,dy) 反旋转 theta 再去 atan2(b*..., a*...)。
        # opening_center_deg 约定为图像坐标角（atan2(dy_img, dx_img)）。
        oc = np.radians(opening_center_deg)
        dx, dy = np.cos(oc), np.sin(oc)
        dxr = dx * np.cos(theta) + dy * np.sin(theta)
        dyr = -dx * np.sin(theta) + dy * np.cos(theta)
        t_center = np.arctan2(dyr / (b + 1e-9), dxr / (a + 1e-9))
        half = 0.5 * np.radians(opening_deg)
        # 参数角与 t 的环形差
        d = np.abs(((t - t_center + np.pi) % (2.0 * np.pi)) - np.pi)
        solid_mask = d > half   # 实弧段（不在开口虚段内）
        if not np.any(solid_mask):
            # 实弧段为空（几乎全开口）→ 退回整圈判定，避免误判为通过
            check_pts = pts
        else:
            check_pts = pts[solid_mask]

    x, y = check_pts[:, 0], check_pts[:, 1]
    ok = np.ones(len(check_pts), dtype=bool)
    if x_lo is not None:
        ok &= (x >= x_lo - tol)
    if x_hi is not None:
        ok &= (x <= x_hi + tol)
    if y_lo is not None:
        ok &= (y >= y_lo - tol)
    if y_hi is not None:
        ok &= (y <= y_hi + tol)
    return bool(np.all(ok))


# ================================================================
# ==================  椭圆拟合 / RANSAC  ==========================
# ================================================================
def fit_ellipse(points):
    x = points[:, 0]
    y = points[:, 1]
    D_mat = np.vstack([x*x, x*y, y*y, x, y, np.ones_like(x)]).T
    S = D_mat.T @ D_mat
    # 用针对对称矩阵的实特征分解 eigh（返回实数特征值/向量），避免 eig 在
    # 退化/病态 S 上返回复数（复数 params 会让后续 np.arctan2 抛 TypeError）。
    try:
        eigvals, eigvecs = np.linalg.eigh(S)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(eigvals)):
        return None
    idx = np.argmin(eigvals)
    params = np.real(eigvecs[:, idx]).astype(float)
    if not np.all(np.isfinite(params)):
        return None
    A, B, C = params[0], params[1], params[2]
    if B**2 - 4*A*C >= 0:
        return None
    return params


def ellipse_get_axis(params):
    params = np.asarray(params, dtype=float).ravel()
    if params.size != 6 or not np.all(np.isfinite(params)):
        return None
    A, B, C, D, E, F = params
    disc = B**2 - 4*A*C
    if disc >= 0:
        return None
    mat = np.array([[2*A, B], [B, 2*C]])
    rhs = np.array([-D, -E])
    try:
        cx, cy = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        return None
    denom = A*cx*cx + B*cx*cy + C*cy*cy - F
    if np.isclose(denom, 0):
        return None
    M = np.array([[A, B/2], [B/2, C]])
    eigvals, _ = np.linalg.eig(M)
    lam1, lam2 = eigvals
    # 退化保护：任一特征值接近 0 时 denom/lam 会除零（lam=0，触发
    # "divide by zero encountered in scalar divide" 警告）或给出极大半轴。
    # 这种情况该 conic 实际退化为直线/双曲线，不是有效椭圆，直接丢弃。
    if (not np.all(np.isfinite(eigvals))) or np.isclose(lam1, 0) or np.isclose(lam2, 0):
        return None
    a = np.sqrt(np.abs(denom/lam1))
    b = np.sqrt(np.abs(denom/lam2))
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    if a < b:
        a, b = b, a
    # theta 必须是【长轴 a】的方向。标准 conic 公式 0.5*atan2(B, A-C) 给出的是
    # 短轴方向（与 a 轴相差 90°）；这里 +90° 后归一到 [0, pi)，保证
    # (a,b,theta) 与椭圆主轴一致（fill / position / 缺口点都依赖它）。
    theta = (0.5 * np.arctan2(B, A - C) + np.pi / 2.0) % np.pi
    if np.isclose(theta, np.pi):
        theta = 0.0
    return cx, cy, a, b, theta


# ================================================================
# ==================  Radius 的两种判定口径  =====================
# ================================================================
# small_radius（small）：
#   Ellipse Detection —— 检测到的 Ellipse 的长短轴【都】落在区间内；
#   Arc Detection     —— 用来探测 Arc 的 Ellipse 的长短轴【都】落在区间内。
# big_radius（big）：
#   Ellipse Detection —— 检测到的 Ellipse 至少【一个】轴落在区间内；
#   Arc Detection     —— 用来探测 Arc 的 Ellipse 至少【一个】轴落在区间内。
# 两者共用同一个 radius_range，只改变“a/b 两个轴如何合成”的逻辑：
#   small = AND（旧行为），big = OR。
RADIUS_MODE_SMALL = "small_radius"
RADIUS_MODE_BIG = "big_radius"
RADIUS_MODES = (RADIUS_MODE_SMALL, RADIUS_MODE_BIG)

# 允许的短写 / 同义词 → 标准模式名。只做明确的别名映射，未知写法直接报错，
# 绝不静默回退成某一种口径。
_RADIUS_MODE_ALIASES = {
    "small_radius": RADIUS_MODE_SMALL,
    "small": RADIUS_MODE_SMALL,
    "all": RADIUS_MODE_SMALL,          # 两个轴都必须在区间内
    "both": RADIUS_MODE_SMALL,
    "big_radius": RADIUS_MODE_BIG,
    "big": RADIUS_MODE_BIG,
    "any": RADIUS_MODE_BIG,            # 任一轴在区间内即可
    "one": RADIUS_MODE_BIG,
    "either": RADIUS_MODE_BIG,
}


def normalize_radius_mode(mode):
    """
    把 radius 的判定口径归一成 RADIUS_MODE_SMALL / RADIUS_MODE_BIG。

    None → RADIUS_MODE_SMALL（保持旧行为：长短轴都必须在区间内）。
    未知写法 → raise ValueError（配置 bug 必须显式暴露，不能悄悄选一种口径）。
    """
    if mode is None:
        return RADIUS_MODE_SMALL
    token = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    normalized = _RADIUS_MODE_ALIASES.get(token)
    if normalized is None:
        raise ValueError(
            f"未知的 radius 判定口径 {mode!r}：只允许 "
            f"{RADIUS_MODE_SMALL!r}（长短轴都在区间内）或 "
            f"{RADIUS_MODE_BIG!r}（至少一个轴在区间内）。")
    return normalized


def radius_within(a, b, roi_scale, radius_range, radius_mode=None):
    """
    Radius（椭圆尺寸）唯一判定入口：判断半轴 a,b 相对裁剪图尺度是否落在半径区间内。

    radius_range 必须【显式传入】（来自 basic_concepts.json 的 radius.default，
    或 digit JSON 里的具体 radius）。本库不提供任何硬编码默认值，以保证与 JSON 严格一致；
    传 None 视为配置缺失，直接抛 ValueError（而非用一个可能失配的默认值静默兜底）。

    radius_mode:
      · "small_radius"（默认）—— a、b【都】必须在 [lo,hi] 内（AND，旧行为）；
      · "big_radius"           —— a、b 至少【一个】在 [lo,hi] 内（OR）。
    对 Ellipse Detection，a,b 是检测到的 Ellipse 的长短半轴；
    对 Arc Detection，a,b 是用来探测 Arc 的那个 Ellipse 的长短半轴。
    返回 (ok, effective_range)。
    """
    if radius_range is None:
        raise ValueError(
            "radius_range 不能为 None：Radius 约束必须来自 basic_concepts.json 的 "
            "radius.default（或 digit JSON 的 radius），不得在检测库内硬编码默认值。")
    mode = normalize_radius_mode(radius_mode)
    r_lo, r_hi = radius_range
    # 只防止 roi_scale=0；不再额外 +1e-9，否则恰好等于区间端点的比例会被推出去，
    # 与“区间端点包含”的语义不一致。
    scale = float(roi_scale)
    if scale <= 0.0:
        scale = 1e-9
    a_ratio = a / scale
    b_ratio = b / scale
    a_ok = (r_lo <= a_ratio <= r_hi)
    b_ok = (r_lo <= b_ratio <= r_hi)
    ok = (a_ok and b_ok) if mode == RADIUS_MODE_SMALL else (a_ok or b_ok)
    return bool(ok), (r_lo, r_hi)


def ellipse_algebraic_distance(params, pts):
    A, B, C, D, E, F = params
    x, y = pts[:, 0], pts[:, 1]
    return A*x*x + B*x*y + C*y*y + D*x + E*y + F


def ransac_ellipse(edge_points, roi_size=None, top_k=None):
    """
    只做纯 RANSAC 拟合，不再对椭圆尺寸做任何硬过滤（尺寸约束统一交给上层
    detect_*_topk 的 radius_range 判定，保证 Radius 只有一个配置来源）。
    top_k: 保留内点数最多的前 K 个【原始 RANSAC 候选】（仅候选池）；
           None 时用 settings.py 的 RANSAC_TOP_K。最终 Top-K 由 detect_*_topk
           的 Object 口径排序决定（Ellipse 按面积、Arc 按可见弧长 + 面积）。
    """
    if roi_size is None:
        roi_size = float(max(edge_points[:, 0].max() - edge_points[:, 0].min(),
                             edge_points[:, 1].max() - edge_points[:, 1].min(), 1))

    candidates = []
    n = len(edge_points)
    sample_size = 5
    min_inliers = max(sample_size, int(round(n * RANSAC_MIN_INLIER_RATIO)))

    for _ in range(RANSAC_NUM_ITER):
        if n < sample_size:
            break
        samp_idx = np.random.choice(n, sample_size, replace=False)
        samp = edge_points[samp_idx]
        try:
            pars = fit_ellipse(samp)
        except np.linalg.LinAlgError:
            continue
        if pars is None:
            continue
        if ellipse_get_axis(pars) is None:
            continue

        dists = ellipse_algebraic_distance(pars, edge_points)
        inlier_mask = np.abs(dists) < RANSAC_INLIER_THRESH
        inliers = edge_points[inlier_mask]
        cnt = len(inliers)
        if cnt >= min_inliers:
            candidates.append((cnt, pars, inliers))
    candidates.sort(key=lambda t: t[0], reverse=True)
    if top_k is None:
        top_k = RANSAC_TOP_K
    return candidates[:top_k]


# ================================================================
# ======  Detected Object 公共映射（所有 Object 判定的唯一口径）  ======
# ================================================================
# 【口径（严格，不可更改，2026-11 用户指定）】
#   RANSAC inliers 只是“拟合证据”，它们本身（稀疏、受代数阈值影响）不能代表对象。
#   对 Object 的任何判定（开口大小/方向、单值弧、圆周覆盖、…）都必须先把拟合椭圆
#   连同这些点【映射回原图】，在“原始图像上真实可见的几何”上测量。
#
#   ★ 唯一的对象定义（Line / Arc / Ellipse 三者共用同一个 ε）：
#        object_points = { p ∈ 原图前景像素 : dist(p, 拟合椭圆) <= REPROJECT_EPS_PX }
#     再由 ellipse_object_arc 把这批像素投影成【弧长坐标 s∈[0,P)】，每个像素覆盖
#     ±OBJECT_SIGHT_HALF_PX（半像素足迹）→ 得到“被墨迹覆盖的弧段 / 空档结构”。
#     compute_gap / arc_single_valued / ellipse_max_protrusion_gap 都从**同一个 arc 字典**
#     里读 gaps（调用方传 arc=... 时不再重算），保证三者口径完全一致。
#
#   ★ 有效域（没有它就没有“内部”可谈）：
#        MIN_SEMI_MINOR_PX = ε          —— 短半轴 b < ε 时 ε 带会吞掉整个椭圆内部
#        ellipse_band_valid(a, b, eps)  —— Detection 阶段的硬门，被拒者计入
#                                          n_rejected_by_small（Ellipse / Arc 共用）
#
#   另外几个（导出/兼容）接口：
#     · gap_over_threshold            —— 角度阈值 → 分辨率无关的弧长阈值（唯一的换算点）；
#     · path_gap_structure            —— 一维路径（Line 等）的同一套“覆盖→空档”结构；
#     · reprojected_arc_span_deg      —— 实弧最小可测张角（几何退化门，替代“内点个数门”）：
#                                        仍以 ellipse_reprojection_angles 的几何极角为输入；
#     · ellipse_object_points(+_coverage_length) —— 严格口径的薄包装（object_points /
#                                        coverage / visible_arc_len）；
#     · ellipse_object_visibility / ellipse_reprojection_coverage —— **LEGACY**
#                                        （720 点等参数重采样 + 视线可见性），仅供 A/B 与
#                                        诊断对照，不再作为 Object 口径。
def ellipse_reprojection_angles(pts, cx, cy, a, b, theta):
    """
    把原图点【映射回拟合椭圆】（Detected Object），返回两个角（弧度，(-π, π]）：
      · t   : 椭圆参数角（xr = a·cos t, yr = b·sin t，主轴系）
      · ang : 映射后椭圆上真实点相对圆心的【几何极角】（图像坐标，y 向下）

    映射步骤（全部在原图坐标下）：
      1) 点相对椭圆中心反旋转 theta → 主轴系 (xr, yr)；
      2) 求它在椭圆上的参数 t = atan2(yr/b, xr/a)；
      3) 取椭圆上 t 处的实际点 (a·cos t, b·sin t)，旋转回图像坐标 →
         该点相对圆心的几何极角 ang = atan2(ey_img, ex_img)。

    ★ 为什么 Object 判定必须用 ang、不能用 t：
      圆（a≈b）时两者相同；细长椭圆上同一个参数角 t 对应的【可见张角】并不相同
      （ang 是 t 的严格单调递增函数：dang/dt = a·b / (a²cos²t + b²sin²t)），
      人眼/原图上量到的是 ang。a/b=2 时：跨长轴端的 60° 参数缺口在原图上只有
      40.89°，跨短轴端的 60° 参数缺口却有 98.21° —— 用 t 度量会把这两种“看起来
      完全不同”的缺口算成一样大，与 Object 的真实几何不符。
      ang 单调 ⇒ 点的环形次序与断块结构同 t 完全一致，改变的只是角度的【度量】。
    """
    pts = np.asarray(pts, dtype=float)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    ct, st = np.cos(theta), np.sin(theta)
    # 反旋转到椭圆主轴系
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    # 参数角 t（椭圆参数化 xr=a·cos t, yr=b·sin t）
    t = np.arctan2(yr / (b + 1e-9), xr / (a + 1e-9))
    # 椭圆上 t 处的实际点（映射回原图弧上的点），相对中心求几何极角
    ex = a * np.cos(t)
    ey = b * np.sin(t)
    ex_img = ex * ct - ey * st      # 旋转回图像坐标
    ey_img = ex * st + ey * ct
    ang = np.arctan2(ey_img, ex_img)
    return t, ang


# ================================================================
# ======  Detected Object（严格口径）：ε 带 + 弧长支撑  ========
# ================================================================
def _arc_lut(cx, cy, a, b, theta, n=None):
    """
    椭圆整圈【弧长参数化】查找表（t → s → ang），供 Object 口径统一使用。

    返回 dict：
      contour  : 轮廓采样点 (n,2)（原图坐标）
      t        : 参数角（0~2π，单调递增）
      s        : 每个轮廓点对应的弧长坐标（px，从 t=0 起算，单调递增，∈[0, P)）
      ang      : 每个轮廓点相对圆心的【几何极角】（已 unwrap，沿 t 单调递增）
      P        : 整圈周长（px）
      s_ext/ang_ext : 把 s/ang 环形续接成 3 圈，便于对 s1 = s0 + L 直接插值
    采样点数按周长自适应（≥720，弦长 ≤ ~1px），保证小椭圆不缺精度、大椭圆不爆内存。
    """
    if n is None:
        # Ramanujan 近似估计周长 → 采样点数 ≈ 周长（弦长 ~1px），夹在 [720, 4096]
        per = np.pi * (3.0 * (a + b)
                       - np.sqrt(max((3.0 * a + b) * (a + 3.0 * b), 0.0)))
        n = int(np.clip(int(np.ceil(per)), 720, 4096))
    n = max(int(n) - int(n) % 4, 4)
    contour, t = _ellipse_contour_points(cx, cy, a, b, theta, n)
    chord = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1)
    P = float(chord.sum())
    if not np.isfinite(P) or P <= 1e-9:
        return None
    s = np.concatenate([[0.0], np.cumsum(chord)[:-1]])
    ang = np.unwrap(np.arctan2(contour[:, 1] - cy, contour[:, 0] - cx))
    return {"contour": contour, "t": t, "s": s, "ang": ang, "P": P, "n": n,
            "cx": float(cx), "cy": float(cy), "a": float(a), "b": float(b),
            "theta": float(theta),
            "s_ext": np.concatenate([s, s + P, s + 2.0 * P]),
            "ang_ext": np.concatenate([ang, ang + 2.0 * np.pi,
                                       ang + 4.0 * np.pi])}


def ellipse_arc_geometry(cx, cy, a, b, theta, n=None):
    """
    椭圆整圈【弧长参数化】的公开入口：返回 (t, s, ang, P)。

    用途：把“沿椭圆的像素距离（弧长）”换算成用户看到的【圆心几何张角】，
    即把与分辨率无关的 px 阈值 / 空档长度，映射回“开口多少度”。
    """
    lut = _arc_lut(cx, cy, a, b, theta, n)
    if lut is None:
        return (np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    return lut["t"], lut["s"], lut["ang"], lut["P"]


def _band_points(pts, contour, eps):
    """
    【ε 带】取点：返回前景点中“到轮廓折线的欧氏距离 <= eps”的那些点（原图坐标）。

    这是 Detected Object 的定义实现（不依赖 RANSAC inlier）：
      · 先用轮廓包围盒（外扩 eps）粗筛，远处墨迹不可能落在带内；
      · 再分块算点到轮廓采样点的距离（块大小按轮廓点数自适应，避免大图时矩阵爆掉）。
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    lo = contour.min(axis=0) - eps
    hi = contour.max(axis=0) + eps
    in_box = np.all((pts >= lo) & (pts <= hi), axis=1)
    cand = pts[in_box]
    if len(cand) == 0:
        return np.zeros((0, 2), dtype=float)
    keep = np.zeros(len(cand), dtype=bool)
    chunk = max(int(262144 // max(len(contour), 1)), 32)
    thr = eps * eps + 1e-9
    for i in range(0, len(cand), chunk):
        blk = cand[i:i + chunk]
        d2 = ((blk[:, None, :] - contour[None, :, :]) ** 2).sum(axis=-1)
        keep[i:i + chunk] = d2.min(axis=1) <= thr
    return cand[keep]


def _arc_cover_cells(s, P, half=None, cell_px=None):
    """
    把“沿椭圆的弧长坐标 s”变成【被覆盖的弧长格】（环形 bool 数组）。

    每个对象像素覆盖 [s - half, s + half]（像素在切线方向的半像素足迹），
    相邻像素（含对角 1.41px 间距）因此自然连成一片 —— 连续笔画的内部空档为 0。
    返回 (cov, n_cells, cell_len_px)。
    """
    s = np.asarray(s, dtype=float).reshape(-1)
    half = OBJECT_SIGHT_HALF_PX if half is None else float(half)
    cell = float(cell_px) if cell_px else max(0.1, P / 8000.0)
    n = max(int(np.ceil(P / cell)), 2)
    cov = np.zeros(n, dtype=bool)
    if len(s) == 0:
        return cov, n, cell
    idx = np.round(s / cell).astype(np.int64) % n
    r = int(np.ceil(half / cell))
    for d in range(-r, r + 1):
        cov[(idx + d) % n] = True
    return cov, n, cell


def _circular_empty_runs(cov):
    """
    环形 bool 数组中【连续 False 段】的位置与长度：返回 [(start_cell, len_cells), ...]。

    · 椭圆是【环】：首尾各一段空档其实是同一段（跨过 s=0 的那个开口）→ 必须合并，
      否则同一个开口会被拆成两个缺口，开口大小与“第二空档”全都算错；
    · 空列表表示整圈都被覆盖（闭合对象：没有开口）；
    · 合并后的 (start, len) 仍以原坐标给出（s0 = start·cell），长度可能跨过 P。
    """
    n = len(cov)
    if n == 0 or cov.all():
        return []
    if not cov.any():
        return [(0, n)]
    runs = []
    i = 0
    while i < n:
        if not cov[i]:
            j = i
            while j < n and not cov[j]:
                j += 1
            runs.append([i, j - i])
            i = j
        else:
            i += 1
    if len(runs) >= 2 and runs[0][0] == 0 and runs[-1][0] + runs[-1][1] == n:
        first_len = runs.pop(0)[1]
        runs[-1][1] += first_len
    return [tuple(r) for r in runs]


def ellipse_object_arc(pts, cx, cy, a, b, theta, eps=None):
    """
    【Detected Object（严格口径）】—— 一次给出 Object 的点集 + 它的【弧长支撑结构】。

    定义（与 settings.py 参数区一致）：
        object_points = { p ∈ pts : dist(p, 拟合椭圆) <= eps }
    然后沿椭圆把每个点按弧长 s 落位，每个点覆盖 [s-half, s+half]（半像素足迹），
    合并成“被墨迹覆盖的弧段”，其补集就是【空档 (gap)】—— 所有 Object 属性
    （开口大小 / 第二空档 / 单值弧 / 突出 / 覆盖率）都由这同一份空档列表导出，
    保证几处判定口径完全一致、且与图像分辨率无关。

    参数：
      pts            : 探测区域内的【全部前景点】（原图坐标 Nx2）
      cx, cy, a, b, theta : 拟合椭圆参数（a>=b 半轴，theta 主轴弧度，图像坐标）
      eps            : 统一 ε（像素）；None 用 REPROJECT_EPS_PX(1.5)
    返回 dict：
      object_points : (M,2) ε 带内的前景像素（= Object 本身；可能为空 → 对象不可见）
      s             : (M,) 每个对象点在椭圆上的弧长坐标（px）
      P             : 椭圆周长（px）
      eps           : 实际使用的 ε
      gaps          : 空档列表 [{len, s0, s1, deg}]，按弧长 len 降序（deg = 空档两端
                      圆弧点的圆心几何张角跨度）；闭合对象 → []（没有开口）
      coverage      : 被墨迹覆盖的弧长占比（0~1）
      arc_len       : 被覆盖的弧长绝对值（px）
      n_points      : len(object_points)
    几何退化（P 非法）→ 空结构（coverage=0）。
    """
    eps = REPROJECT_EPS_PX if eps is None else float(eps)
    out = {"object_points": np.zeros((0, 2), dtype=float),
           "s": np.zeros(0), "P": 0.0, "eps": eps, "gaps": [],
           "coverage": 0.0, "arc_len": 0.0, "n_points": 0,
           "s_ext": np.zeros(0), "ang_ext": np.zeros(0)}
    lut = _arc_lut(cx, cy, a, b, theta)
    if lut is None:
        return out
    P = lut["P"]
    out["P"] = P
    # 弧长 → 圆心张角 的环形查找表（compute_gap 换算“缺口中心角”时复用）
    out["s_ext"] = lut["s_ext"]
    out["ang_ext"] = lut["ang_ext"]

    band = _band_points(pts, lut["contour"], eps)
    out["object_points"] = band
    out["n_points"] = int(len(band))
    if len(band) == 0:
        return out

    # 每个对象点的弧长坐标 s：参数角 t（与 compute_gap 同一映射）→ 弧长
    t, _ang = ellipse_reprojection_angles(band, cx, cy, a, b, theta)
    s = np.mod(np.interp(np.mod(t, 2.0 * np.pi), lut["t"], lut["s"]), P)
    out["s"] = s

    cov, _n_cells, cell = _arc_cover_cells(s, P)
    runs = _circular_empty_runs(cov)
    s_ext, ang_ext = lut["s_ext"], lut["ang_ext"]
    gaps = []
    empty_len = 0.0
    for start, ln in runs:
        length = float(ln) * cell
        s0 = float(start) * cell
        s1 = s0 + length
        a0 = float(np.interp(s0, s_ext, ang_ext))
        a1 = float(np.interp(s1, s_ext, ang_ext))
        gaps.append({"len": length, "s0": s0, "s1": s1,
                     "deg": float(np.degrees(a1 - a0))})
        empty_len += length
    gaps.sort(key=lambda g: g["len"], reverse=True)
    out["gaps"] = gaps
    out["arc_len"] = max(P - empty_len, 0.0)
    out["coverage"] = float(out["arc_len"] / P)
    return out


def gap_over_threshold(gap_len_px, P, max_deg):
    """
    空档超限判定（与分辨率解耦）：空档弧长 > max(角度阈值换算的弧长, ARC_GAP_FLOOR_PX)。

    · 角度阈值换算：max_deg/360 × P（同一角度在大对象上允许更长的弧长，符合几何直觉）；
    · 分辨率下限 ARC_GAP_FLOOR_PX(1px)：像素点域的切向间距最大 √2 px，减去半像素足迹后
      仍会剩下 ~0.4px 的伪缝隙；小对象上角度阈值换算出的弧长会小于这个量级，必须兜住，
      否则闭合环会被判成“有断块”。
    返回 (is_over: bool, threshold_px: float)。
    """
    thr = max(float(max_deg) / 360.0 * float(P), ARC_GAP_FLOOR_PX)
    return (float(gap_len_px) > thr), thr


def path_gap_structure(s, L, half=None, cell_px=0.5):
    """
    【一维路径的覆盖→空档结构】—— 直线段 / 任意弧长参数化路径共用的“空档”度量。

    与椭圆版（_arc_cover_cells / _circular_empty_runs）同一口径，区别只有两点：
      · 路径是【开区间】[0, L]：两端的空段是“路径的端点”，不是断口 → 不算空档；
      · 没有环形回绕问题。

    每个前景点沿路径的弧长坐标 s_i 覆盖 [s_i - half, s_i + half]（像素在路径方向的半像素
    足迹），合并成“被墨迹覆盖的弧段”；其补集（在 [0, L] 内）就是空档（断口）。

    参数：
      s       : (N,) 每个前景点沿路径的弧长坐标（px）
      L       : 路径长度（px）
      half    : 半像素足迹（px）；None 用 OBJECT_SIGHT_HALF_PX(0.5)
      cell_px : 弧长格宽（px），默认 0.5（比 1px 细，保证 1px 级空档可分辨）
    ★ 量化偏差（读阈值时必须知道）：覆盖格用闭区间采样（lo/hi 都含端点），所以测得空档
      比“真实空白”只会【偏小】、不会偏大，最多小 cell_px(0.5px)。合并起来，
      两段墨迹最近的像素中心距 d 会量成约 d − 1.5px（1.0px 是两端各半像素足迹，
      属于几何定义；0.5px 是格子量化）。ARC_GAP_FLOOR_PX / LINE_MAX_GAP_PX 等阈值
      都是在这个“偏小”的口径下标定的，改 cell_px 需要重标定。
    返回 dict：
      gaps     : [{len, s0, s1}]，按 len 降序（px；s0/s1 为沿路径的弧长坐标）
      coverage : 被覆盖的弧长占比（0~1）
      arc_len  : 被覆盖的弧长（px）
      max_gap  : 最大空档长度（px；无空档 → 0.0）
      L        : 路径长度
    """
    s = np.asarray(s, dtype=float).reshape(-1)
    L = float(L)
    if not np.isfinite(L) or L <= 1e-9:
        return {"gaps": [], "coverage": 0.0, "arc_len": 0.0, "max_gap": 0.0, "L": 0.0}
    half = OBJECT_SIGHT_HALF_PX if half is None else float(half)
    cell = float(cell_px) if cell_px else 0.5
    n = max(int(np.ceil(L / cell)) + 1, 2)
    cov = np.zeros(n, dtype=bool)
    if len(s) > 0:
        lo = np.floor((s - half) / cell).astype(np.int64)
        hi = np.ceil((s + half) / cell).astype(np.int64)
        lo = np.clip(lo, 0, n - 1)
        hi = np.clip(hi, 0, n - 1)
        # 逐点覆盖 [lo, hi]（含端点）：用差分数组，O(N + n)
        diff = np.zeros(n + 1, dtype=np.int64)
        np.add.at(diff, lo, 1)
        np.add.at(diff, hi + 1, -1)
        cov = np.cumsum(diff[:n]) > 0

    gaps = []
    empty_len = 0.0
    i = 0
    while i < n:
        if not cov[i]:
            j = i
            while j < n and not cov[j]:
                j += 1
            # 两端贴边的空段是路径端点（线段的头/尾），不是断口
            if i > 0 and j < n:
                length = float(j - i) * cell
                gaps.append({"len": length, "s0": float(i) * cell,
                             "s1": float(j) * cell})
                empty_len += length
            i = j
        else:
            i += 1
    gaps.sort(key=lambda g: g["len"], reverse=True)
    arc_len = max(L - empty_len, 0.0)
    return {"gaps": gaps, "coverage": float(arc_len / L), "arc_len": arc_len,
            "max_gap": float(gaps[0]["len"]) if gaps else 0.0, "L": L}


def reprojected_arc_span_deg(ang):
    """
    检测对象实弧的【最小覆盖张角】(0~360, 度)：能包住所有几何极角的最小连续弧长。

    · 1 个点 → 0；点全挤在一小段圆周上 → 很小的值；整圈（几乎没有空档）→ 接近 360。
    · 用途：几何退化门（MIN_REPROJECTED_ARC_DEG）—— 判定“这条候选的实弧是否短到无法
      度量开口/单值/覆盖”，取代“内点个数 < 3”这种与 RANSAC 记账相关的门槛。
    """
    a = np.sort(np.asarray(ang, float))
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.append(a, a[0] + 2.0 * np.pi))
    return float(360.0 - np.degrees(gaps.max()))


def ink_covered(samples, pts, tol_px=1):
    """
    对每个采样点判定：【原图上它的 (2·tol_px+1)² 像素邻域内是否有真实前景点】。

    这是 Detected Object 口径最直接的“是否落在笔画上”判定：采样点取自映射回原图的
    几何（直线段 / 椭圆轮廓），pts 是原图前景点；判定只看像素邻域，不看 RANSAC 内点集合，
    因此与内点密度无关。用前景栅格 + 积分图实现，任意窗口 O(1) 查询。

    参数：
      samples : 原图坐标采样点 Nx2（如重投影线段上的等距点、椭圆轮廓采样点）
      pts     : 原图前景点 Mx2
      tol_px  : 邻域半径（像素），默认 1（抗栅格化/取整误差）
    返回：bool 数组（长度 N）。
    """
    samples = np.asarray(samples, float)
    pts = np.asarray(pts, float)
    if len(samples) == 0:
        return np.zeros(0, dtype=bool)
    if len(pts) == 0:
        return np.zeros(len(samples), dtype=bool)
    r = max(0, int(tol_px))
    xi = np.round(pts[:, 0]).astype(int)
    yi = np.round(pts[:, 1]).astype(int)
    x0, y0 = int(xi.min()) - r - 1, int(yi.min()) - r - 1
    W = int(xi.max()) + r + 2 - x0
    H = int(yi.max()) + r + 2 - y0
    grid = np.zeros((H, W), dtype=np.int32)
    np.add.at(grid, (yi - y0, xi - x0), 1)
    ii = np.zeros((H + 1, W + 1), dtype=np.int32)      # 积分图：窗口和 = 前景点数
    ii[1:, 1:] = grid.cumsum(0).cumsum(1)
    cxi = np.round(samples[:, 0]).astype(int) - x0
    cyi = np.round(samples[:, 1]).astype(int) - y0
    lo_x, hi_x = np.clip(cxi - r, 0, W), np.clip(cxi + r + 1, 0, W)
    lo_y, hi_y = np.clip(cyi - r, 0, H), np.clip(cyi + r + 1, 0, H)
    inside = (cxi >= 0) & (cxi < W) & (cyi >= 0) & (cyi < H)
    window_sum = ii[hi_y, hi_x] - ii[lo_y, hi_x] - ii[hi_y, lo_x] + ii[lo_y, lo_x]
    return inside & (window_sum > 0)


def ink_visible_rays(contour, pts, cx, cy, tol_px=None):
    """
    对每个椭圆轮廓采样点判定：【从椭圆圆心穿过它的那条视线上，是否真有墨迹覆盖】。

    这是 Detected Object 口径下“采样点对原图可见吗”的判定（Ellipse / Arc 的
    object_points 用它，见 ellipse_object_points）。与 ink_covered 的区别是本函数的
    【局部性】是“沿圆周方向”的，而不是“沿像素方窗”的：

      · ink_covered 用 (2r+1)² 方窗：小对象（r≈1）时对角可摸到 1.41px，叠加取整误差
        实际 ~2.2px，等价于沿圆周 ±20°~25° 的横向涂布 → 2px 宽的黑色走廊会被斜着
        “涂”上墨迹，真实开口被量成 0~1°（见本文件 OBJECT_VISIBILITY_TOL_PX 处的说明）。
      · 本函数按【视线角】判定：墨迹像素在切线方向只占半像素（OBJECT_SIGHT_HALF_PX），
        它相对圆心的角半宽 dth = asin(half/r)。所以“可见”只取决于该方向上是否真有
        笔画，开口大小就是真正看得见的那段空档。

    参数：
      contour : 椭圆轮廓采样点 Nx2（原图坐标）
      pts     : 原图前景点 Mx2
      cx, cy  : 椭圆圆心（原图坐标）—— 视线的出发点
      tol_px  : 墨迹与轮廓的最大距离（像素）；None 用 OBJECT_VISIBILITY_TOL_PX
    返回：bool 数组（长度 N）。
    """
    contour = np.asarray(contour, float).reshape(-1, 2)
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(contour) == 0:
        return np.zeros(0, dtype=bool)
    if len(pts) == 0:
        return np.zeros(len(contour), dtype=bool)
    tol = OBJECT_VISIBILITY_TOL_PX if tol_px is None else float(tol_px)

    # 0) 便宜的粗筛：先只留椭圆包围盒（外扩 tol）内的墨迹 —— 远处墨迹不可能压住这条轮廓，
    #    先砍掉它们，后面的距离/角度计算只在局部点集上做（大图时省掉大部分开销）。
    lo = contour.min(axis=0) - tol
    hi = contour.max(axis=0) + tol
    in_box = ((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
              & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
    pts = pts[in_box]
    if len(pts) == 0:
        return np.zeros(len(contour), dtype=bool)

    # 1) 只有“贴着这条椭圆”的墨迹才算这个对象的笔画（否则图像别处的笔画会补上空档）。
    #    分块算距离，避免大图时 N×M 距离矩阵过大。
    keep = np.zeros(len(pts), dtype=bool)
    for s in range(0, len(pts), 4096):
        blk = pts[s:s + 4096]
        d2 = ((contour[:, None, :] - blk[None, :, :]) ** 2).sum(axis=-1)
        keep[s:s + 4096] = d2.min(axis=0) <= tol * tol
    near = pts[keep]
    if len(near) == 0:
        return np.zeros(len(contour), dtype=bool)

    # 2) 视线角比较：每个墨迹像素覆盖 [θ-dth, θ+dth]（dth = 半像素在该半径下张开的角）
    r = np.hypot(near[:, 0] - cx, near[:, 1] - cy)
    th_ink = np.arctan2(near[:, 1] - cy, near[:, 0] - cx)
    dth = np.arcsin(np.clip(OBJECT_SIGHT_HALF_PX / np.maximum(r, 1e-6), -1.0, 1.0))
    th_s = np.arctan2(contour[:, 1] - cy, contour[:, 0] - cx)

    visible = np.zeros(len(contour), dtype=bool)
    for s in range(0, len(near), 4096):
        d = np.mod(th_s[:, None] - th_ink[None, s:s + 4096] + np.pi, 2.0 * np.pi) - np.pi
        visible |= (np.abs(d) <= dth[None, s:s + 4096]).any(axis=1)
    return visible


def ellipse_object_visibility(pts, cx, cy, a, b, theta, tol_px=None, n_contour=None):
    """
    【LEGACY（等参数重采样 + 视线可见性）】—— 保留用于 A/B 对比与诊断，**不再**作为
    Object 口径：Object 已改为“ε 带内的原图前景像素”（ellipse_object_arc，2026-11）。

    旧口径的问题：720 点等参数采样是人为密度，换到真实像素点域后切向间距恒 ~1px，
    角度阈值会随 1/r 放大（r=5 时一个像素 ≈11°），阈值不再分辨率稳定（见模块顶部说明）。

    返回 (contour, visible, coverage, visible_arc_len)：
      contour        : 整圈等参数采样点 Nx2（原图坐标）
      visible        : bool[N] —— 该采样点在原图上是否可见（ink_visible_rays 的视线判定）
      coverage       : 可见弧长【占比】（弦长加权，0~1）
      visible_arc_len: 可见弧长【绝对值】（像素，弦长加权）= coverage × 整圈周长

    参数同 ellipse_object_points。
    """
    if tol_px is None:
        tol_px = OBJECT_VISIBILITY_TOL_PX
    n = OBJECT_CONTOUR_SAMPLES if n_contour is None else max(8, int(n_contour))
    contour, _t = _ellipse_contour_points(cx, cy, a, b, theta, n)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(contour) == 0:
        return contour.reshape(0, 2), np.zeros(0, dtype=bool), 0.0, 0.0
    if len(pts) == 0:
        return contour, np.zeros(len(contour), dtype=bool), 0.0, 0.0
    visible = ink_visible_rays(contour, pts, cx, cy, tol_px)
    # 每个采样点的弧长权重 = 与下一采样点的弦长（整圈求和 ≈ 周长）
    chord = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1)
    total = float(chord.sum())
    visible_len = float(chord[visible].sum())
    coverage = 0.0 if total <= 1e-12 else float(visible_len / total)
    return contour, visible, coverage, visible_len


def ellipse_reprojection_coverage(pts, cx, cy, a, b, theta, tol_px=None, n_contour=None):
    """
    重投影椭圆的【覆盖率】(0~1) —— Object 口径的“撑住了多少”：拟合椭圆整圈轮廓中
    在原图上【看得见】（视线方向有笔画压住）的【弧长】占比。

    实现（全部在原图几何下，与内点密度无关）：
      1) 按参数方程取整圈轮廓采样点，用相邻采样点的弦长作为弧长权重；
      2) 每个轮廓采样点用 ink_visible_rays 判定可见性（与 object_points 完全同一套口径）；
      3) 覆盖率 = 可见采样点权重之和 / 总权重。

    ★ 与 inlier 计数无关（不改 RANSAC 记账），也不受 inlier 稀疏程度影响；与 protrusion 的
      空箱统计互补：protrusion 看“最长连续空档”，本函数看“总体可见的弧长比例”。
      ★ 注意：这是【按对象自身周长归一化】的比值，排序时会偏向小对象；需要“覆盖范围
        大小”时用 ellipse_object_visibility 的 visible_arc_len（绝对值）。
    """
    return ellipse_object_visibility(pts, cx, cy, a, b, theta, tol_px, n_contour)[2]


def ellipse_object_points_and_coverage(pts, cx, cy, a, b, theta, tol_px=None,
                                       n_contour=None):
    """
    一次算出 (object_points, coverage) —— 探测流程里两者都要，出自同一次弧长支撑判定，
    不必把 ε 带筛选跑两遍。

    口径与 ellipse_object_arc 完全一致（严格 Detected Object）：
      object_points = ε 带内的原图前景像素；coverage = 被覆盖的弧长占比。
    n_contour 仅为兼容旧签名保留（新实现按周长自适应）。
    """
    arc = ellipse_object_arc(pts, cx, cy, a, b, theta, eps=tol_px)
    return arc["object_points"], arc["coverage"]


def ellipse_object_points_coverage_length(pts, cx, cy, a, b, theta, tol_px=None,
                                          n_contour=None):
    """
    一次算出 (object_points, coverage, visible_arc_len) —— Ellipse/Arc 流程三个都要：
      · object_points  = ε 带内的前景像素（Detected Object 本身，见 ellipse_object_arc）；
      · coverage       = 被墨迹覆盖的弧长占比（0~1，按对象自身周长归一化）；
      · visible_arc_len= 被覆盖的弧长绝对值（像素，= coverage × 整圈周长）——
                         仅作诊断字段（visible_pixels 的来源），不参与 Top-K 排序。
    三者出自同一次【弧长支撑】判定，不重复计算。n_contour 仅为兼容旧签名保留
    （新实现的轮廓采样数按周长自适应）。
    """
    arc = ellipse_object_arc(pts, cx, cy, a, b, theta, eps=tol_px)
    return arc["object_points"], arc["coverage"], arc["arc_len"]


def ellipse_object_points(pts, cx, cy, a, b, theta, tol_px=None, n_contour=None):
    """
    Detected Object 的【对象点集】(object_points) —— 本库所有椭圆/弧 Object 属性的
    唯一度量域（opening / 第二空档 / 开口方向 / 单值弧 / 圆周突出 / 实心 / 重叠）。

    定义（严格，2026-11 用户指定）：
        object_points = { p ∈ 前景点 : dist(p, 拟合椭圆) <= ε }，ε = REPROJECT_EPS_PX (1.5px)
    即“把椭圆映射回原图后，真实落在它附近的那圈墨迹像素”。Line / Arc / Ellipse 用同一个 ε。

    ★ 为什么不是 RANSAC inlier（必须分清）：
      · inlier / consensus set 是【拟合证据】：点数和分布由迭代次数、内点阈值、笔画粗细
        决定；实测（tests/diag_reproj_eps.py）代数阈值 0.04 的椭圆 inlier 到椭圆的欧氏距离
        P50≈3.0px、max≈6.9px —— 直接并进来会把“不像这个形状”的墨迹也算成对象；
      · ε 带内的前景像素已经完整包含肉眼属于该形状的全部墨迹，且与拟合记账无关。
    ★ 为什么也不是“等参数重采样 + 可见性筛选”（旧实现，现已改为 legacy）：
      旧实现先按 720 点等参数采样再用视线判定，采样密度是人为的：换成原图像素点域后
      切向间距恒为 ~1px，角度阈值会随 1/r 放大（r=5 时一个像素 ≈11°），阈值失效。
      现在改为“先取 ε 带像素、再沿弧长度量”（见 ellipse_object_arc）。

    参数：
      pts        : 探测区域内【全部前景点】（原图坐标 Mx2）
      cx,cy,a,b,theta : 拟合椭圆参数（a>=b 半轴，theta 主轴弧度，图像坐标）
      tol_px     : 统一 ε（像素）；None 用 REPROJECT_EPS_PX（1.5）
      n_contour  : 兼容旧签名保留（新实现按周长自适应）
    返回 Mx2 数组（ε 带内的前景像素，可能为空 → 这条候选在图上几乎不可见）。
    """
    return ellipse_object_arc(pts, cx, cy, a, b, theta, eps=tol_px)["object_points"]



# ================================================================
# ==================  开口（缺口）检测  ==========================
# ================================================================
def compute_gap(support, cx, cy, a, b, theta, inlier_px_tol=None, arc=None):
    """
    计算 arc 的【开口（缺口）】——严格按用户定义：由【映射回原始图像的 arc】计算，
    而不是在 RANSAC 参数空间/内点质心系下计算。

    ================================================================
    【开口属性的计算口径（严格，不可更改）】
    ================================================================
    RANSAC 只负责拟合出椭圆 (cx,cy,a,b,theta)。拟合完成后，【对象】= 这条椭圆映射回
    原始图像的结果（= ε 带内的真实前景像素）；开口（以及第二空档、开口方向）必须由
    【对象自身】测量，而不是由 RANSAC inlier（只是拟合证据）测量。

    度量分两步（2026-11 统一口径，见模块顶部 REPROJECT_EPS_PX / ARC_GAP_FLOOR_PX）：
      1) 【对象】= ellipse_object_arc：ε 带内的前景像素，按弧长 s 落位到椭圆上，
         每点覆盖 [s-half, s+half]（半像素足迹），合并成“被墨迹覆盖的弧段”；
      2) 【空档】= 覆盖弧段的补集，先在【弧长 (px)】上量（与分辨率无关），
         再换算成缺口两端的【圆心几何张角】跨度（度）输出给用户。

    ★ 为什么不在点的角度上直接找最大空档（旧实现）：
      像素点在圆周上的切向间距恒为 ~1px → 角度间距 = atan(1/r)（r=5 时 ≈11°），
      闭合环会被量出 10~20° 的伪空档，阈值随分辨率失效（实测 tests/diag_eps_angles.py：
      旧口径在像素点域上 ~100% 判“折返”）。弧长口径没有这个问题。

    【已确认的角度口径】opening size 用【圆心几何张角】，不是椭圆参数角：
      人眼看到的是“圆心—缺口两端”两条射线的夹角；圆上二者相同；对细长椭圆，
      短轴端的同一参数缺口在几何上更宽，只有圆心几何张角与视觉一致。
      实测（tests/diag_arc_intervals.py，MNIST 189 条候选）：换成像素点域 + 弧长口径后，
      开口与旧口径的差 P50 = −0.9°（无系统性偏差，P95 = +4.7°）。

    参数：
      support        : 【对象点集 object_points】原图坐标 Nx2（EC.ellipse_object_arc 的产物）。
                       传 RANSAC inlier 仅用于诊断/向后兼容（那是拟合证据，不是对象）。
      cx, cy, a, b, theta : 拟合椭圆参数（a>=b 半轴，theta 主轴弧度，图像坐标）
      inlier_px_tol  : 保留参数（向后兼容，未使用）
      arc            : 已算好的 ellipse_object_arc 结果（探测流程里复用，避免重复计算）；
                       None 时按 ε 带现算。
    返回 (gap_direction, gap_point, opening_deg, second_gap_deg)：
      · 几何退化（点数 < MIN_POINTS_FOR_ARC，或实弧覆盖的圆心张角 < MIN_REPROJECTED_ARC_DEG）
        → (False, None, None, None)；
      · 闭合对象（整圈都有墨迹，没有空档）→ (None, None, 0.0, 0.0)：
        开口大小 0°、方向无意义（调用方按 opening_deg 判定，不需要 None 检查）；
      · 其余情况给出 opening_deg（0~360）与缺口中心点（椭圆上的位置）供上层判定；
      · second_gap_deg：除最大空档外的【第二大空档】的圆心张角（度）。用于上层判定
        “弧是否只有一个开口”——第二大空档若也很大，说明这条弧有第二个明显断开
        （多开口），应被拒绝。
    """
    pts = np.asarray(support, dtype=float).reshape(-1, 2)
    if len(pts) < MIN_POINTS_FOR_ARC:
        # 点数不足以确定两个角位置：四个返回值全部给空（必须与正常分支的 4 元组一致，
        # 否则调用方 ShapeConstraintFilteringFunction 按 4 个解包会 ValueError 崩溃）。
        return False, None, None, None

    # === Detected Object 的弧长支撑（ε 带 + 弧长空档，见 ellipse_object_arc）===
    if arc is None:
        arc = ellipse_object_arc(pts, cx, cy, a, b, theta)

    # === 几何退化门：实弧覆盖的圆心张角太短 → 无法定位缺口 ===
    if arc["coverage"] * 360.0 < MIN_REPROJECTED_ARC_DEG:
        return False, None, None, None

    gaps = arc["gaps"]
    if not gaps:
        # 整圈都有墨迹 → 闭合对象：开口 0°，没有“缺口方向”这个东西（给 None，不编造方向）。
        return None, None, 0.0, 0.0

    # 最大空档 = 开口；第二大空档 = 第二个断开（供“单开口”硬约束）
    opening_deg = float(gaps[0]["deg"])
    second_gap_deg = float(gaps[1]["deg"]) if len(gaps) >= 2 else 0.0

    # 缺口中心 = 该空档的弧长中点 → 换算成圆心几何张角 → 椭圆上的真实点
    P = float(arc["P"])
    s_mid = float((gaps[0]["s0"] + 0.5 * gaps[0]["len"]) % P)
    gap_center_ang = float(np.interp(s_mid, arc["s_ext"], arc["ang_ext"]))
    gap_center_ang = float((gap_center_ang + np.pi) % (2.0 * np.pi) - np.pi)

    # 缺口中心在椭圆上的位置（沿缺口中心射线与椭圆的真实交点）
    phi = gap_center_ang
    phi_ell = phi - theta
    r_ell = (a * b) / np.sqrt((b * np.cos(phi_ell)) ** 2
                              + (a * np.sin(phi_ell)) ** 2 + 1e-12)
    gap_pt = np.array([cx + r_ell * np.cos(phi),
                       cy + r_ell * np.sin(phi)])

    # 粗粒度方向标签（仅供可视化；y 向下图像坐标）
    dx_g = np.cos(gap_center_ang)
    dy_g = np.sin(gap_center_ang)
    if abs(dy_g) > abs(dx_g):
        direction = "down" if dy_g > 0 else "up"
    else:
        direction = "right" if dx_g > 0 else "left"

    return direction, gap_pt, opening_deg, second_gap_deg


# ================================================================
# ============  单值弧判定（Candidate Arc Detection 阶段）  =======
# ================================================================
def arc_single_valued(support, cx, cy, a, b, theta, max_gap_deg=None, arc=None):
    """
    【单值弧判定】—— 严格规范：Arc 必须是【某一条椭圆】上的一段，不能是逆向弯曲（S 形，
    两段反向圆弧拼接）。

    【Detected Object 口径】度量域是【object_points = ε 带内的真实前景像素】，不是
    RANSAC inlier，也不是“等参数重采样点”。每个像素沿椭圆落位到弧长 s，覆盖
    [s-half, s+half]；覆盖弧段的补集 = 空档列表（ellipse_object_arc）。
      · 真·单椭圆弧：去掉最大空档（=开口）后，内部没有“断裂” → 只剩像素级伪缝隙；
      · 逆向弯曲（S 形）映射回椭圆后【折返】（走到极值再返回），实弧段会被切成 >=2 个分离块，
        内部空档是【像素级显著的断裂】（实测 P50≈2.3px、P95≈9px）。
    ★ 阈值在【弧长】上判（与分辨率无关）：
        solid_max_gap_px <= max(max_gap_deg/360 × P, ARC_GAP_FLOOR_PX)
      实测（tests/diag_arc_intervals.py，MNIST）：闭合环内部空档 P50=0.05px / P95=0.47px，
      开放弧 P50=2.25px —— 用“8° 换算 + 1px 下限”（P≈48 时 ≈1.07px）即可干净分开；
      旧实现在角度域判 8°，换到像素点域后 1px 切向间距 ≈ 11° 会把闭合环全判成折返。
    该判定属于【候选生成阶段】的几何约束（把“不是单椭圆上的一段弧”的候选在源头剔除），
    与用户 JSON 指定的 Hard Constraint（radius/opening_size/opening_direction/...）无关。

    参数：
      support  : 【object_points】原图坐标 Nx2（ε 带像素）；
                 传 RANSAC inlier 仅用于诊断/向后兼容（inlier 密度会产生伪断块间隙）
      cx,cy,a,b,theta : 拟合椭圆参数（a>=b 半轴，theta 主轴弧度，图像坐标）
      max_gap_deg : 实弧段内部“断块”间隙上限（度，按 P 换算成弧长）；None 时用
                    SINGLE_VALUED_MAX_GAP_DEG
      arc      : 已算好的 ellipse_object_arc 结果（复用，避免重复计算）
    返回 (ok: bool, info: dict)：
      ok   = True 表示是单值弧（连续、无折返）；
      info = {"reason", "opening_deg", "solid_max_gap_deg", "solid_max_gap_px",
              "threshold_px", "angle_space", "n"}，供诊断。
      几何退化（点数 < MIN_POINTS_FOR_ARC，或实弧覆盖张角 < MIN_REPROJECTED_ARC_DEG）
      → 无法证明是单值弧 → ok=False（reason="too-few" / "degenerate-reprojected-arc"）。
    """
    if max_gap_deg is None:
        max_gap_deg = SINGLE_VALUED_MAX_GAP_DEG
    pts = np.asarray(support, dtype=float).reshape(-1, 2)
    if len(pts) < MIN_POINTS_FOR_ARC:
        # 点数不足无法判定单值性（与 compute_gap 的退化口径一致）→ 视为不满足
        return False, {"reason": "too-few", "opening_deg": None,
                       "solid_max_gap_deg": None, "solid_max_gap_px": None,
                       "threshold_px": None,
                       "angle_space": "arc-length", "n": len(pts)}

    if arc is None:
        arc = ellipse_object_arc(pts, cx, cy, a, b, theta)

    # === 几何退化门：实弧覆盖的圆心张角太短 → 不可判定 ===
    if arc["coverage"] * 360.0 < MIN_REPROJECTED_ARC_DEG:
        return False, {"reason": "degenerate-reprojected-arc", "opening_deg": None,
                       "solid_max_gap_deg": None, "solid_max_gap_px": None,
                       "threshold_px": None,
                       "angle_space": "arc-length", "n": len(pts)}

    gaps = arc["gaps"]
    opening_deg = float(gaps[0]["deg"]) if gaps else 0.0
    if len(gaps) < 2:
        # 只有一个空档（=开口）或完全没有空档 → 实弧段连续，不是折返
        return True, {"reason": "single-block",
                      "opening_deg": opening_deg, "solid_max_gap_deg": 0.0,
                      "solid_max_gap_px": 0.0, "threshold_px": ARC_GAP_FLOOR_PX,
                      "angle_space": "arc-length", "n": len(pts)}

    # 实弧段内部最大断裂 = 第二大空档（最大的是开口）
    internal = gaps[1]
    over, thr = gap_over_threshold(internal["len"], arc["P"], max_gap_deg)
    ok = not over
    return ok, {
        "reason": "ok" if ok else "inflection",
        "opening_deg": opening_deg,
        "solid_max_gap_deg": float(internal["deg"]),
        "solid_max_gap_px": float(internal["len"]),
        "threshold_px": float(thr),
        "angle_space": "arc-length",
        "n": len(pts),
    }


# ================================================================
# ======  弧/椭圆形状约束：近直线（rim-grazing）拒绝  =============
# ================================================================
def object_straightness(points):
    """
    【对象采样点的弯曲度】—— 度量“这些采样点在原图上是不是近似共线”。

    【Detected Object 口径】度量域是【对象采样点 object_points】（拟合几何映射回原图后，
    轮廓上被真实笔画覆盖的等参数采样点），不是 RANSAC inlier。

    算法（与直线拟合无关，纯几何 + PCA，不做迭代）：
      1) 取点集质心 c，对 q = p - c 做 PCA，主轴方向 d = 最大特征值对应的特征向量；
      2) span = 点沿 d 的投影跨度（= 对象长度）；
      3) rms  = 点沿法向 n 的投影的 RMS（= 点离“自身最佳拟合直线”的均方距离）；
      4) straightness = rms / span  —— 无量纲，与图像尺度无关。
    参考值：
      · 完全共线 → 0；
      · 正圆 → 0.354（= 1/(2√2)）；
      · 长短半轴比 b/a 的椭圆 → ≈0.354·(b/a)。
    因此“近直线”⇔ straightness 很小。退化（<3 点 / span≈0）→ (None, info)。

    参数：
      points : 原图坐标 Nx2（object_points）
    返回 (straightness, info)：
      straightness : float 或 None（几何退化时）；
      info         : {"n", "span", "rms", "reason"}，供诊断与拒绝原因记录。
    """
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) < 3:
        return None, {"n": len(p), "span": 0.0, "rms": None,
                      "reason": "too-few"}
    q = p - p.mean(axis=0)
    # PCA 主轴：2x2 特征分解，取最大特征值的特征向量
    w, v = np.linalg.eigh(q.T @ q)
    d = v[:, int(np.argmax(w))]
    n = np.array([-d[1], d[0]])
    along = q @ d
    perp = q @ n
    span = float(along.max() - along.min())
    if span < 1e-6:
        return None, {"n": len(p), "span": span, "rms": None,
                      "reason": "degenerate-span"}
    rms = float(np.sqrt(np.mean(perp ** 2)))
    return rms / span, {"n": len(p), "span": span, "rms": rms, "reason": "ok"}


def _not_straight_check(support, a, b, min_aspect, min_straightness):
    """近直线判定的公共实现（arc_not_straight / ellipse_not_straight 共用）。

    判据：aspect = b/a >= min_aspect 且 straightness >= min_straightness。
    返回 (ok, info)；info 带 aspect / straightness / 具体失败项，供上层记拒绝原因。
    """
    aspect = float(b) / float(a) if float(a) > 1e-9 else 0.0
    straightness, sinfo = object_straightness(support)
    info = {"aspect": round(aspect, 4),
            "straightness": (round(straightness, 4)
                             if straightness is not None else None),
            "min_aspect": float(min_aspect),
            "min_straightness": float(min_straightness),
            "n": sinfo.get("n"), "span": round(float(sinfo.get("span") or 0.0), 3),
            "angle_space": "object-points"}
    fails = []
    if aspect < min_aspect:
        fails.append("flat-aspect")
    if straightness is None:
        # 几何退化（点太少 / 跨度≈0）→ 无法证明它是弯的 → 不通过
        fails.append("degenerate-" + str(sinfo.get("reason")))
    elif straightness < min_straightness:
        fails.append("collinear")
    info["reason"] = "ok" if not fails else "+".join(fails)
    return (len(fails) == 0), info


def arc_not_straight(support, a, b, min_aspect=None, min_straightness=None):
    """
    【弧形状约束：不能是近直线拟合】—— ★ 已不参与 Arc 判定（2026-11-27 起）。

    ★ 现状：Arc Detection 生成候选时【不再调用本函数】。原因（用户口径）：
      该约束与 Arc 的 opening_size 硬约束重复 —— 直笔画被压成椭圆后 ε 带沿圆周几乎
      连续（开口 ≈ 0°），必然被 opening_size 下限拒绝；而开口足够大的候选本来就不可能
      是直线装成的弧。本函数仅作为【几何工具】保留（标定 / 对照分析 / 历史复现）。
      Ellipse 侧仍使用 ellipse_not_straight()（阈值更宽）。

    典型失败模式（rim-grazing）：一条直笔画被拟合成极扁椭圆，椭圆的两条长边同时压在同
    一条笔画两侧，覆盖率/开口/半径/位置全部“看起来”满足 —— 但它不是弧，是直线。
    两条判据（object_points 口径，见 settings.py 的 ARC_MIN_ASPECT / ARC_MIN_STRAIGHTNESS 说明）：
      ① aspect = b/a >= min_aspect；
      ② straightness（object_straightness）>= min_straightness。
    必须同时满足；任一不满足 → ok=False（reason="flat-aspect" / "collinear" / "degenerate-*"）。

    参数：
      support        : 对象采样点 object_points（原图坐标 Nx2）
      a, b           : 拟合椭圆半轴（a>=b，图像坐标）
      min_aspect     : 长短半轴比下限；None 用 ARC_MIN_ASPECT
      min_straightness : 弯曲度下限；None 用 ARC_MIN_STRAIGHTNESS
    返回 (ok: bool, info: dict)
    """
    return _not_straight_check(
        support, a, b,
        ARC_MIN_ASPECT if min_aspect is None else min_aspect,
        ARC_MIN_STRAIGHTNESS if min_straightness is None else min_straightness)


def ellipse_not_straight(support, a, b, min_aspect=None, min_straightness=None):
    """
    【椭圆形状约束：不能是退化（近直线）环】—— Candidate Ellipse Detection 阶段。

    与 arc_not_straight 同一判据、更宽的阈值（真环本身就可能是很扁的椭圆）：
      ① aspect = b/a >= ELLIPSE_MIN_ASPECT；
      ② straightness >= ELLIPSE_MIN_STRAIGHTNESS。
    参数 / 返回值同上（ok=False 表示该拟合只是“一条被折成两半的直线”，不是一圈环）。
    """
    return _not_straight_check(
        support, a, b,
        ELLIPSE_MIN_ASPECT if min_aspect is None else min_aspect,
        ELLIPSE_MIN_STRAIGHTNESS if min_straightness is None else min_straightness)


# ================================================================
# ======  椭圆形状约束：不能有明显突出（Candidate Ellipse Detection） ======
# ================================================================
def ellipse_max_protrusion_gap(support, cx, cy, a, b, theta,
                               nbins=None, max_gap_deg=None, arc=None):
    """
    【椭圆形状约束：不能有明显突出】—— 严格规范：Ellipse 必须是字符的一圈【规整椭圆环】，
    不能有一段被不规则突出的笔画拉歪（凸起）。

    原理（与 Line 的 Gap、Arc 的开口同一“空档”思想，度量域 = 弧长）：
      1) 度量域 = 【object_points】：ε 带内的真实前景像素（EC.ellipse_object_arc），
         不用 RANSAC inlier（inlier 是拟合证据，其稀疏度直接决定“空箱”数量）；
      2) 每个像素沿椭圆落位到弧长 s，覆盖 [s-half, s+half] → 覆盖弧段的补集 = 空档；
      3) 真·椭圆环整圈被墨迹覆盖 → 最大空档只有像素级伪缝隙（实测 P50=0.05px / P95=0.47px）；
         若圆周上存在【大段没有笔画】的弧 → 说明别处存在明显的不规则突出
         （凸起把拟合椭圆挤偏，导致相对方向的一段圆周落空）。
    实测：闭合椭圆最大空档 ≈0~1px；开放弧 P50≈2.3px、P50 角度≈45°。
    ★ 阈值在【弧长】上判（gap_over_threshold：度数换算 + ARC_GAP_FLOOR_PX 下限），
      不再用角度分箱（分箱是分辨率相关的：小对象上 1px 切向间距 ≈ 11°）。

    参数：
      support            : 【object_points】原图坐标 Nx2（ε 带像素）；
                           传 RANSAC inlier 仅用于诊断/向后兼容
      cx,cy,a,b,theta    : 拟合椭圆参数（a>=b 半轴，theta 主轴弧度，图像坐标）
      nbins              : 保留参数（旧的角度分箱数，现已不用；空档在弧长上度量为连续量）
      max_gap_deg        : 最大空档角度上限（度，按 P 换算成弧长）；None 用
                           ELLIPSE_MAX_PROTRUSION_GAP_DEG
      arc                : 已算好的 ellipse_object_arc 结果（复用，避免重复计算）
    返回 (ok: bool, info: dict)：
      ok   = True 表示无明显突出（形状规整）；
      info = {"max_gap_deg", "max_gap_px", "threshold_px", "coverage", "n",
              "angle_space", "reason"}，供诊断。
      几何退化（点数 < MIN_POINTS_FOR_ARC，或实弧覆盖张角 < MIN_REPROJECTED_ARC_DEG）
      → 无法证明是规整椭圆环 → ok=False（reason="degenerate-reprojected-arc"）。
    """
    if max_gap_deg is None:
        max_gap_deg = ELLIPSE_MAX_PROTRUSION_GAP_DEG
    pts = np.asarray(support, dtype=float).reshape(-1, 2)
    if len(pts) < MIN_POINTS_FOR_ARC:
        # 点数不足无法成圈 → 无法证明是规整椭圆环，视为不满足形状约束
        return False, {"max_gap_deg": None, "max_gap_px": None, "threshold_px": None,
                       "coverage": 0.0, "n": len(pts),
                       "angle_space": "arc-length",
                       "reason": "degenerate-reprojected-arc"}

    if arc is None:
        arc = ellipse_object_arc(pts, cx, cy, a, b, theta)

    # === 几何退化门：实弧覆盖的圆心张角太短 → 圆周覆盖无从谈起 ===
    if arc["coverage"] * 360.0 < MIN_REPROJECTED_ARC_DEG:
        return False, {"max_gap_deg": None, "max_gap_px": None, "threshold_px": None,
                       "coverage": float(arc["coverage"]), "n": len(pts),
                       "angle_space": "arc-length",
                       "reason": "degenerate-reprojected-arc"}

    gaps = arc["gaps"]
    max_gap_px = float(gaps[0]["len"]) if gaps else 0.0
    max_gap_val = float(gaps[0]["deg"]) if gaps else 0.0
    over, thr = gap_over_threshold(max_gap_px, arc["P"], max_gap_deg)
    ok = not over
    return ok, {
        "max_gap_deg": max_gap_val,
        "max_gap_px": max_gap_px,
        "threshold_px": float(thr),
        "coverage": float(arc["coverage"]),
        "n": len(pts),
        "angle_space": "arc-length",
        "reason": "ok" if ok else "protrusion",
    }

