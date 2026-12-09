# line_detection.py
# RANSAC 直线检测【纯函数库】—— 本模块绝不读取任何 JSON / 文件。
# 调用方只传入三个逻辑参数：Position（探测区域）、Length（长度区间）、Angle（角度区间）；
# 其余所有检测参数（RANSAC 迭代/阈值、Top-K、内点下限、二值化阈值等）均集中在
# geometric_shape_detection/settings.py 的 “line_detection.py” 段（本模块映射回旧名字）。
#
# 命名约定（与 basic_concepts.json 严格对齐）：
#   · 检测区域统一用 position（不用 region）；
#   · 区间参数统一用 _range 后缀（不用 _interval）。
import numpy as np
from skimage.measure import label

from geometric_shape_detection import ellipse_common as EC   # 复用公共的 deskew（regionprops 版 + 退化保护），三处扶正统一

# ================================================================
# ==========  可调参数统一定义在 settings.py（此处仅引入）  ========
# ================================================================
# 直线检测的全部可调参数集中在 geometric_shape_detection/settings.py
# 的 “line_detection.py” 段（统一加 LINE_ 前缀）。这里把它们映射回本模块
# 沿用的旧名字，保持调用方 / 测试（会在运行时修改 LD.XXX）兼容。
import geometric_shape_detection.detection_settings as _settings

TOP_K = _settings.LINE_TOP_K
RANSAC_CANDIDATE_POOL = _settings.LINE_RANSAC_CANDIDATE_POOL
BINARY_THRESH = _settings.BINARY_THRESH
MARGIN_DROP_MIN_PTS = _settings.MARGIN_DROP_MIN_PTS
MARGIN_PAD = _settings.MARGIN_PAD
RANSAC_NUM_ITER = _settings.LINE_RANSAC_NUM_ITER
RANSAC_INLIER_THRESH = _settings.LINE_RANSAC_INLIER_THRESH
RANSAC_MIN_INLIER_RATIO = _settings.LINE_RANSAC_MIN_INLIER_RATIO
MIN_OBJECT_LENGTH_PX = _settings.LINE_MIN_OBJECT_LENGTH_PX
LINE_MAX_GAP_PX = _settings.LINE_MAX_GAP_PX
LINE_MAX_GAP_RATIO = _settings.LINE_MAX_GAP_RATIO
LINE_OBJECT_EPS_PX = _settings.LINE_OBJECT_EPS_PX
# ---- Fake line filtering（三条 Line 围出的闭合三角形 = 一个椭圆）----
FAKE_LINE_FILTERING_ENABLED = _settings.LINE_FAKE_FILTERING_ENABLED
LINE_FAKE_CLOSED_JOIN_TOL_PX = _settings.LINE_FAKE_CLOSED_JOIN_TOL_PX
LINE_FAKE_CLOSED_MIN_JOIN_ANGLE_DEG = _settings.LINE_FAKE_CLOSED_MIN_JOIN_ANGLE_DEG
LINE_FAKE_CLOSED_MIN_AREA_PX2 = _settings.LINE_FAKE_CLOSED_MIN_AREA_PX2
LINE_FAKE_CLOSED_INNER_MARGIN_PX = _settings.LINE_FAKE_CLOSED_INNER_MARGIN_PX
LINE_FAKE_CLOSED_MIN_CLEARANCE_PX = _settings.LINE_FAKE_CLOSED_MIN_CLEARANCE_PX
LINE_FAKE_CLOSED_CORNER_RADIUS_PX = _settings.LINE_FAKE_CLOSED_CORNER_RADIUS_PX
LINE_FAKE_CLOSED_CORNER_OUT_PX = _settings.LINE_FAKE_CLOSED_CORNER_OUT_PX
LINE_FAKE_CLOSED_CORNER_MIN_POINTS = _settings.LINE_FAKE_CLOSED_CORNER_MIN_POINTS

# ================================================================
# ==========  以上为 settings.py 可调参数映射，以下为实现  =========
# ================================================================

# ===================== 【扶正函数：将字符主轴校正到竖直方向】 =====================
# 三处（line / arc / ellipse）统一复用 ellipse_common.deskew_to_vertical
# （regionprops 版，仅取最大连通域、含面积/长宽比退化保护）。
deskew_to_vertical = EC.deskew_to_vertical

# ===================== 直线拟合与 RANSAC 相关函数（角度参数化：x·cosθ + y·sinθ = ρ） =====================
def fit_line(points):
    """
    用两点确定一条直线，返回角度参数 (theta, rho)：
        法向量 n = (cosθ, sinθ)，直线方程 x·cosθ + y·sinθ = ρ
    θ ∈ [0, π)，对竖直/水平线都稳健（无 y=mx+c 的竖直退化问题）
    """
    p1, p2 = points[0], points[1]
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = np.hypot(dx, dy)
    if norm < 1e-9:
        return None  # 两点重合，无法确定方向
    # 法向量 = 方向向量旋转 90° → (-dy, dx) 归一化
    nx, ny = -dy / norm, dx / norm
    theta = np.arctan2(ny, nx)          # 法向角
    if theta < 0:
        theta += np.pi                  # 归一到 [0, π)
        nx, ny = -nx, -ny
    rho = nx * p1[0] + ny * p1[1]       # 直线到原点有符号距离
    return theta, rho

def line_distance(pts, theta, rho):
    """点到直线 x·cosθ + y·sinθ = ρ 的垂直距离（像素）"""
    return np.abs(pts[:,0] * np.cos(theta) + pts[:,1] * np.sin(theta) - rho)


def line_band_components(object_pts, vx, vy, span=None):
    """
    把一条候选直线 ε 点带内的前景点按【8-连通】拆成若干“墨迹段”，
    用于判断这条“线”到底是不是【一段连续笔画】。

    ★ 为什么除了 line_max_gap（弧长空档）还要做 2D 连通性：
      line_max_gap 只沿直线方向做 1D 投影。ε=1.5px 的点带里如果有【几段互不相连】
      的墨迹，只要它们的纵向投影互相重叠，1D 投影就量不出任何空档 —— 一条穿过空白
      的“直线”会被判成 gap_px = 0。
      实测（digit_4_combined 在 MNIST label 9，idx=2648）：rule#4 的
      “vertical_mid horizontal Line_2” 横穿 9 的圈内空白，点带由 3 段墨迹组成
      （左圈壁 / 右圈壁 / 右侧竖笔），1D gap = 0 → 被当成连续直线，P(Set)=0.729。
      ⇒ 直线是【一段连续笔画】，因此 ε 带内墨迹必须构成【一个】8-连通分量。

    参数：
      object_pts : ε 点带内的前景点（line_reprojected_points 的结果，原图坐标 Nx2）
      vx, vy     : 单位主方向（用于量每个连通分量的投影跨度）
      span       : 整条点带的投影跨度；None 时按 object_pts 现算
    返回 dict：
      n_components : 8-连通分量个数
      largest_n    : 最大分量的像素数
      largest_span : 最大分量沿主方向的投影跨度（px）
      span         : 整条点带的投影跨度（px）
      ok           : bool —— 是否“一段连续笔画”（严格要求 n_components == 1）
    """
    pts = np.asarray(object_pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return {"n_components": 0, "largest_n": 0, "largest_span": 0.0,
                "span": 0.0, "ok": False}
    vdir = np.array([float(vx), float(vy)], float)
    proj = pts @ vdir
    if span is None:
        span = float(proj.max() - proj.min())
    span = float(span)
    if span <= 1e-9:
        return {"n_components": 0, "largest_n": 0, "largest_span": 0.0,
                "span": 0.0, "ok": False}

    # 栅格化成像素掩码：pts 本身就是前景像素中心（整数坐标），8-连通 label 即可。
    xi = np.round(pts[:, 0]).astype(np.int64)
    yi = np.round(pts[:, 1]).astype(np.int64)
    x0, y0 = int(xi.min()), int(yi.min())
    mask = np.zeros((int(yi.max()) - y0 + 1, int(xi.max()) - x0 + 1), dtype=bool)
    mask[yi - y0, xi - x0] = True
    lab = label(mask, connectivity=2)          # connectivity=2 → 8-连通
    n_comp = int(lab.max())

    largest_n = 0
    largest_span = 0.0
    py = yi - y0
    px = xi - x0
    comp_ids = lab[py, px]
    for cid in range(1, n_comp + 1):
        sel = comp_ids == cid
        if not np.any(sel):
            continue
        n = int(np.count_nonzero(sel))
        p = proj[sel]
        s = float(p.max() - p.min())
        if n > largest_n or (n == largest_n and s > largest_span):
            largest_n, largest_span = n, s
    # 严格：ε 带必须只有【一个】8-连通分量 —— 这才是“一段连续笔画”。
    ok = (n_comp == 1)
    return {"n_components": n_comp, "largest_n": int(largest_n),
            "largest_span": float(largest_span), "span": span, "ok": bool(ok)}


def line_max_gap(object_pts, vx, vy, half=None):
    """
    计算一条直线候选【沿主方向】的最大连续空档（像素）——直线 Gap 硬约束的核心度量。

    ★ 输入口径（Detected Object，严格）：传入的必须是【把候选直线映射回原图后、落在
      直线 ±ε 带内的真实前景点】（line_reprojected_points），**不是** RANSAC inlier。
      原因：inlier 只是“拟合证据”（受采样与阈值影响、稀疏），而 Object 的可见几何是
      “原图上这条直线被真实笔画覆盖到哪”；Gap 必须在这个被覆盖的几何上测量。

    做法（与 Ellipse/Arc 同一套“弧长空档”口径，EC.path_gap_structure）：
      1) 把这些点沿单位主方向 (vx,vy) 投影成弧长坐标 s，跨度 = 线段可见长度 span；
      2) 每个像素覆盖 [s-0.5, s+0.5]（半像素足迹）→ 合并成被覆盖的弧段；
      3) [0, span] 内未被覆盖的弧段 = 断口；取最长的一段作为 gap_px。
      要求直线【中间不能有任何断开】（2026-11-26 用户口径），因此 gap_px 必须同时满足：
          · gap_px <= LINE_MAX_GAP_PX              （绝对像素上限 = 0，任何断口都不行）
          · gap_px <= LINE_MAX_GAP_RATIO × 跨度    （相对比例上限 = 0，任何断口都不行）

    参数：
      object_pts : 落在该直线 ε 带内的前景点（Detected Object 的点集，原图坐标 Nx2）
      vx, vy          : 单位主方向（图像坐标）
      half            : 半像素足迹（px）；None 用 EC.OBJECT_SIGHT_HALF_PX(0.5)
    返回：
      (gap_px, span)：gap_px 为最大断口（弧长，像素）；span 为投影跨度（像素）。
      · 点数 < 2 时返回 (inf, 0.0)（无法构成线，视为断开）；
      · 端点贴边的空段不算断口（那是线段的头/尾），见 EC.path_gap_structure。
    """
    pts = np.asarray(object_pts, float)
    if len(pts) < 2:
        return float("inf"), 0.0
    proj = pts @ np.array([vx, vy], float)      # 沿主方向的一维投影
    span = float(proj.max() - proj.min())
    if span <= 1e-9:
        return float("inf"), 0.0
    st = EC.path_gap_structure(proj - proj.min(), span, half=half)
    return float(st["max_gap"]), span


def line_reprojected_points(pts_all, theta, rho, eps_px=None):
    """
    把候选直线【映射回原图】（Detected Object）：取探测区域内所有落在
    “直线 ±ε 带内”的真实前景点。这条点带就是【这条直线在原图上实际覆盖的几何】，
    Gap（断口）/ 覆盖率 / 端点长度都在这条点带上测量（而不是在 RANSAC inlier 上测量）。

    参数：
      pts_all : 探测区域内前景点（原图坐标 Nx2）
      theta, rho : 拟合直线的角度参数（x·cosθ + y·sinθ = ρ）
      eps_px  : 半带宽 ε（像素）；None 用 LINE_OBJECT_EPS_PX（= EC.REPROJECT_EPS_PX，
                与 Ellipse / Arc 统一；不再用 RANSAC_INLIER_THRESH 当对象带宽）
    返回 Nx2 数组（可能为空）。
    """
    if eps_px is None:
        eps_px = LINE_OBJECT_EPS_PX
    pts = np.asarray(pts_all, float)
    if len(pts) == 0:
        return pts.reshape(0, 2)
    return pts[line_distance(pts, theta, rho) <= eps_px]


def line_object_points(p0, p1, pts, eps_px=None, tol_px=None, step_px=None):
    """
    直线对象的【对象点集 object_points】—— Line 侧所有 Object 级判定的度量域
    （位置 / 两 Object 是否重叠 / 视觉相似度），**不是** RANSAC inlier。

    ★ 严格口径（与 Ellipse / Arc 完全一致，2026-11）：
        object_points = { p ∈ 前景点 : dist(p, 线段[p0,p1]) <= ε }
      即“真实落在拟合线段附近的前景像素”，ε = EC.REPROJECT_EPS_PX(1.5) 与另外两个形状共用。
      历史上的实现是“沿线段等距采样 → 用方形邻域 ink_covered 筛可见性”，那属于【重采样】：
      点密度由采样步长决定，端点在 ±1px 窗口下还会溢出 1~1.5px，量出的长度/开口不是原图上的
      真实墨迹。改为 ε 带像素后，点集与“图上看得见的那截笔画”是同一批像素。

    ★ 与 line_reprojected_points 的【同一把尺子】（两函数只差“沿主方向的取值范围”）：
        · 两者都用【到该直线的法向距离 d_perp】判带，不再一个用“到线段的距离”（含到端点的
          欧氏距离）、另一个用“到无限长直线的距离” —— 那会让端点附近的偏轴像素在 coverage
          里被算进带内、在 gap 里又被排除，同一候选的覆盖率与断口互相矛盾；
        · 本函数额外把沿主方向限制在 [-ε, length+ε]（端点的半像素足迹），因为线段是有端点的；
          line_reprojected_points 不限制，于是它投影出的跨度正好等于“这条线在原图上可见的
          真实端点”，两者在 [p0,p1] 区间内是【同一个点集】。

    参数：
      p0, p1  : 线段两端（原图坐标，已投影到拟合直线上）
      pts     : 探测区域内【全部前景点】（原图坐标 Mx2）
      eps_px  : ε（像素）；None 用 LINE_OBJECT_EPS_PX
      tol_px  : 旧名兼容（= eps_px，二选一）
      step_px : 已废弃（重采样口径的遗留参数，忽略；保留仅为向后兼容）
    返回 Nx2 数组（对象点集；空数组表示这条候选在图上几乎不可见）。
    """
    if eps_px is None:
        eps_px = LINE_OBJECT_EPS_PX if tol_px is None else float(tol_px)
    eps_px = float(eps_px)
    p0 = np.asarray(p0, float).reshape(2)
    p1 = np.asarray(p1, float).reshape(2)
    pts = np.asarray(pts, float).reshape(-1, 2)
    seg = p1 - p0
    length = float(np.hypot(seg[0], seg[1]))
    if length <= 1e-9 or len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    u = seg / length
    rel = pts - p0[None, :]
    t = rel[:, 0] * u[0] + rel[:, 1] * u[1]                  # 沿线段的投影（0~length）
    # 到【直线】的法向距离（与 line_reprojected_points / line_distance 同一把尺子）
    d_perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
    # 沿主方向只保留线段区间 ±ε（端点半像素足迹）；不再用“到端点的欧氏距离”，
    # 避免端点附近的偏轴像素被算进对象（coverage）却在 gap 的投影里消失。
    keep = (d_perp <= eps_px) & (t >= -eps_px) & (t <= length + eps_px)
    return pts[keep]


def line_reprojection_coverage(pts_all, x0, y0, x1, y1, tol_px=None):
    """
    检测对象的【覆盖率】(0~1)：线段映射回原图后，被 ε 带内真实前景点【覆盖的弧长占比】。

    ★ 这是 Object 口径的度量，取代“内点数 / 探测区前景点数”这种与 RANSAC
      记账（以及内点密度）相关的比值；判定只看原图像素。
    ★ 与 Gap 同一份结构（EC.path_gap_structure）：覆盖率 = 1 − 断口弧长/线段长度，
      因此不再“饱和到 1.0”的假象之外还有量化误差（半像素足迹吸收 √2 对角间距）。
      历史实现是“按 1px 等距采样 + ±1px 方形邻域”，两端本来就压在笔画上、窗口又向外
      溢出 1px，于是 MNIST 上 100% 的候选都量出 1.000（见 known_issues.md 第 1 条）；
      现在的口径在原图上真实存在断口时覆盖率会相应下降。

    参数：
      pts_all     : 探测区域内前景点（原图坐标 Nx2）
      x0,y0,x1,y1 : 拟合线段端点（原图坐标）
      tol_px      : ε（像素）；None 用 LINE_OBJECT_EPS_PX
    返回 0~1 的覆盖率；线段长度为 0 时返回 0.0。
    """
    eps = LINE_OBJECT_EPS_PX if tol_px is None else float(tol_px)
    p0 = np.array([x0, y0], float)
    p1 = np.array([x1, y1], float)
    seg = p1 - p0
    length = float(np.hypot(seg[0], seg[1]))
    if length <= 1e-9:
        return 0.0
    band = line_object_points(p0, p1, pts_all, eps_px=eps)
    if len(band) == 0:
        return 0.0
    u = seg / length
    s = (band - p0[None, :]) @ u
    st = EC.path_gap_structure(s, length)
    return float(st["coverage"])

def ransac_line(edge_points, roi_size=None, num_iter=None, inlier_thresh=None,
                min_inlier_ratio=None, top_k=None, angle_range=None):
    """
    angle_range: (lo, hi) 角度区间（度）；给定后只保留 PCA 角度落在该区间的候选线，
             即直线检测的 Angle 约束（由调用方传入）。
    """
    if num_iter is None: num_iter = RANSAC_NUM_ITER
    if inlier_thresh is None: inlier_thresh = RANSAC_INLIER_THRESH
    if min_inlier_ratio is None: min_inlier_ratio = RANSAC_MIN_INLIER_RATIO
    if top_k is None: top_k = TOP_K

    candidates = []
    n = len(edge_points)
    sample_size = 2
    # 最少内点数 = 探测区域总点数 × 比例（百分比判定）
    min_inliers = max(sample_size, int(round(n * min_inlier_ratio)))

    for _ in range(num_iter):
        if n < sample_size:
            break
        samp_idx = np.random.choice(n, sample_size, replace=False)
        samp = edge_points[samp_idx]
        res = fit_line(samp)
        if res is None:
            continue
        theta, rho = res
        if not np.isfinite(theta) or not np.isfinite(rho):
            continue

        dists = line_distance(edge_points, theta, rho)
        inlier_mask = dists < inlier_thresh
        inliers = edge_points[inlier_mask]
        cnt = len(inliers)
        if cnt < min_inliers:
            continue

        # 方向先验：角度区间（调用方传入的 Angle 约束）
        # ★ Detected Object 口径：走向角由【拟合出的直线自身】给出 —— 法向 (cosθ,sinθ)
        #   的垂线 (-sinθ, cosθ) 即直线方向，不再用 inlier 的 PCA 主方向（inlier 只是拟合证据）。
        if angle_range is not None:
            ang = line_orientation_deg(-np.sin(theta), np.cos(theta))
            if not angle_in_interval(ang, angle_range[0], angle_range[1]):
                continue

        candidates.append( (cnt, (theta, rho), inliers) )
    candidates.sort(key=lambda t:t[0], reverse=True)
    return candidates[:top_k]

# ===================== 方向角约定（重要） =====================
# Line.angle 采用【人类常识坐标】：以字符包围盒左下角为原点、X 轴向右为 0°，
# 逆时针计角（数学角 y 向上）。但直线是无向的（首尾等价），故取值规范到 [0, 180)：
#   · 任意角度（含 <0° 或 >180°）一律按 180° 取模自动归一，例如 -45° → 135°、
#     225° → 45°；θ 与 θ+180° 表示同一条直线；
#   · 这样 /（正斜线，约 45°）落在 [0,90)，\（反斜线，约 135°）落在 (90,180)，
#     二者【永不互相命中】，符合人看图像“正/反斜线”的直觉；同时对 PCA 主方向
#     的正负号翻转稳定（一条直线两个方向角规范后落到同一走向角）。
# 注意：图像坐标是 y 向下、原点左上，换算时需对 y 取负（y_up = -y_img）。
def normalize_line_angle(angle_deg):
    """把任意角度（度）自动归一化到直线走向角的值域 [0, 180)。"""
    return float(angle_deg) % 180.0


def line_orientation_deg(vx, vy):
    """
    由直线主方向 (vx,vy)（图像坐标，y 向下）求“走向角”：
        y 向上、逆时针 → 自动归一化到 [0, 180)（度）。
    /（正斜线）≈45°∈[0,90)；\\（反斜线）≈135°∈(90,180)。首尾符号无关。
    """
    return normalize_line_angle(np.degrees(np.arctan2(-vy, vx)))


def _inlier_angle_deg(inliers):
    """【仅诊断用，禁止用于 Object 判定】用 inlier 主方向(PCA)求走向角（度, [0,180))。

    ★ 这条线是 RANSAC 的拟合证据（inlier / consensus set），不是对象本身；
      Line 的走向角必须由拟合直线 (theta,rho) 自身给出（见 ransac_line /
      generate_line_candidates）。本函数仅为对照实验保留。
    """
    if len(inliers) < 3:
        return None
    p = np.asarray(inliers, float)
    cen = p - p.mean(0)
    vals, vecs = np.linalg.eig(cen.T @ cen)
    md = vecs[:, int(np.argmax(vals))]
    return line_orientation_deg(md[0], md[1])

# ===================== 角度区间判定（硬约束：Angle） =====================
def angle_in_interval(angle_deg, lo, hi):
    """
    判断直线【走向角】是否落在 JSON 的 angle 区间 [lo, hi] 内 —— 【硬约束，严格】。

    角度语义（人类常识坐标）：以左下角为原点、X 轴向右为 0°，逆时针计角；
    直线无首尾，走向角一律归一化到 [0, 180)（θ ≡ θ+180）。

    区间写法（全部按 180° 圆环解释，越界端点自动转换）：
      · 普通区间：[45, 135] 表示 45°→135°；
      · 跨 0°/180° 的区间用 lo > hi 表示：[135, 45] 表示 135°→180°→0°→45°，
        即水平方向（等价于旧写法 [-45, 45]）；
      · 整圈：[0, 180]（或任意跨度 >= 180° 的区间）→ 不限制方向，任意走向命中。

    返回值示例：
      · [135, 45]（horizontal）：0°、20°、160° 命中；90°（竖直）不命中；
      · [45, 135]（vertical）：90° 命中；0°（水平）不命中；
      · [0, 90]（forward_slash）：45° 命中；135°（反斜线）不命中。

    走向角语义速记：0°=水平、45°=正斜线 /、90°=竖直、135°=反斜线 \\、接近 180°=水平。
    """
    a = normalize_line_angle(angle_deg)
    raw_span = float(hi) - float(lo)
    # 跨度 >= 180°（含 any=[0,180] / [0,360]）→ 覆盖整个走向角圆环
    if raw_span >= 180.0 - 1e-9 or raw_span <= -180.0 + 1e-9:
        return True

    span = raw_span % 180.0
    lo_o = float(lo) % 180.0
    d = (a - lo_o) % 180.0
    return d <= span + 1e-9


# 预处理统一复用 ellipse_common.prepare_image（扶正 → 去 margin → 取前景点）
prepare_image = EC.prepare_image


def _line_segment_within_position_imcoord(xa, ya, xb, yb, crop_h, crop_w,
                                          position, n_samples=180):
    """
    判定直线【实线段】是否整段落在 position 区域内（Line 的 position 几何硬约束）。

    与 Ellipse/Arc 的“实段不得越界”语义一致：线段两端之间的实段必须全部落在 position 内。
    坐标系：Line 的 position 传递到本层时已是【图像坐标】——
      · dict 形态 {"x":(lo,hi),"y":(lo,hi)}（像素比例，y 已 1-v 翻转，x 不翻转）；
      · 单轴元组 (name, axis, lo, hi)（向后兼容，像素比例）。
    因此这里直接按像素比例判边界，【不再做任何坐标翻转】。

    做法：在线段两端之间均匀采样 n_samples 个点，逐点判是否全部在边界内
    （严格边界，无像素容差，与 EC.POSITION_TOL_PX=0 一致）。
    position 为 None、或未给出任何边界 → 直接 True（无区域约束）。
    """
    tol = EC.POSITION_TOL_PX
    x_lo = x_hi = y_lo = y_hi = None
    if position is None:
        return True
    if isinstance(position, dict):
        if "x" in position and isinstance(position["x"], (list, tuple)) and len(position["x"]) == 2:
            x_lo = float(position["x"][0]) * crop_w
            x_hi = float(position["x"][1]) * crop_w
        if "y" in position and isinstance(position["y"], (list, tuple)) and len(position["y"]) == 2:
            y_lo = float(position["y"][0]) * crop_h
            y_hi = float(position["y"][1]) * crop_h
    else:
        # 单轴元组 (pos_name, axis, lo, hi)
        _, ax_name, lo, hi = position
        if ax_name == "x":
            x_lo, x_hi = float(lo) * crop_w, float(hi) * crop_w
        else:
            y_lo, y_hi = float(lo) * crop_h, float(hi) * crop_h

    if x_lo is None and x_hi is None and y_lo is None and y_hi is None:
        return True   # 无区域约束

    ts = np.linspace(0.0, 1.0, max(2, n_samples))
    xs = xa + (xb - xa) * ts
    ys = ya + (yb - ya) * ts
    ok = np.ones(len(ts), dtype=bool)
    if x_lo is not None:
        ok &= (xs >= x_lo - tol)
    if x_hi is not None:
        ok &= (xs <= x_hi + tol)
    if y_lo is not None:
        ok &= (ys >= y_lo - tol)
    if y_hi is not None:
        ok &= (ys <= y_hi + tol)
    return bool(np.all(ok))


def generate_line_candidates(pts_all, crop_h, crop_w, position=None,
                             angle_ranges=None, top_k=None):
    """
    【阶段一 Detection —— 只做候选生成 + 几何配准，不做任何用户硬约束判定】

    职责（严格）：
      1) 用 position 掩码取出探测区域内前景点 pts_roi（区域裁剪属于“在哪里找线”，
         是候选生成的一部分，不是对“线形状”的硬约束）；
      2) RANSAC 生成直线候选池（有方向区间时对每个区间分别取，避免目标方向被挤掉）；
      3) 对每条候选做【几何配准】（Detected Object 口径）：直线对象就是拟合结果
         (theta,rho) 本身 —— 单位方向 (vx,vy)=(-sinθ,cosθ)、走向角 angle_deg 由它给出；
         把直线映射回原图的 ±band 点带投影到直线上，跨度两端 = 端点 endpoints / 真实长度
         length；沿线最大连续空档 gap_px 与覆盖率 coverage_ratio 同样在该点带上测量。
         全部不在 RANSAC inlier 上测量（inlier 只是拟合证据，不是对象）；
      4) 施加【Line Shape Hard Constraint —— 不能有断口 Gap】：gap_px 超限（1D 弧长空档）
         或 ε 点带墨迹不是【一段】8-连通笔画（2D 连通性）的候选，“不是一条连续直线”，
         属于形状不合格 → 在 Detection 阶段直接剔除，计入 n_rejected_by_gap
         （形状拒绝，诊断用，不进入阶段二）。

    重要：除“碎线过滤”（对象可见线段长度 < MIN_OBJECT_LENGTH_PX / 点带退化）与
          “形状不合格(Gap)”外，本阶段【不因用户 JSON 属性而丢弃】任何候选 ——
          Angle / Length / Position 全部留到阶段二 Filtering 判定。angle_range 仅用作 RANSAC 采样先验。

    返回 dict（前景点太少 → 返回 None）：
      {
        "candidates": [ {theta,rho,n_inlier,coverage_ratio,vx,vy,angle_deg,length,
                         visible_pixels,length_ratio,gap_px,endpoints,object_points,
                         n_object_points,inliers}, ... ],
                         # 已过 Gap 形状约束（未排序；Top-K 排序在 detect_lines_topk 做）；
                         # coverage_ratio 是【重投影到原图的直线段】的覆盖率（Object 口径）；
                         # object_points 是对象采样点（Object 度量的唯一口径），
                         # n_inlier / inliers 仅是 RANSAC 拟合证据（诊断用）。
        "pts_roi": pts_roi,        # 探测区域内前景点（用于重投影点带）
        "n_raw":   候选池大小,
        "n_rejected_by_gap":   因形状(Gap 断口/ε带非单连通)被剔除的候选数,
        "n_rejected_by_short": 因碎线（对象可见长度不足 / 点带退化）被剔除的候选数,
      }
    """
    cand_inlier_ratio = RANSAC_MIN_INLIER_RATIO
    k = TOP_K if top_k is None else int(top_k)
    pool = max(k, RANSAC_CANDIDATE_POOL)
    angle_ranges = angle_ranges or []

    # ---------- 1) 区域掩码（只决定“在哪里找”，不是形状约束） ----------
    if position is None:
        mask = np.ones(len(pts_all), dtype=bool)
    elif isinstance(position, dict):
        mask = np.ones(len(pts_all), dtype=bool)
        if "x" in position and isinstance(position["x"], (list, tuple)) and len(position["x"]) == 2:
            lo, hi = float(position["x"][0]), float(position["x"][1])
            mask &= (pts_all[:, 0] >= lo * crop_w) & (pts_all[:, 0] <= hi * crop_w)
        if "y" in position and isinstance(position["y"], (list, tuple)) and len(position["y"]) == 2:
            lo, hi = float(position["y"][0]), float(position["y"][1])
            mask &= (pts_all[:, 1] >= lo * crop_h) & (pts_all[:, 1] <= hi * crop_h)
    else:
        pos_name, ax, lo, hi = position
        coord = pts_all[:, 0] if ax == "x" else pts_all[:, 1]
        dim = crop_w if ax == "x" else crop_h
        mask = (coord >= lo * dim) & (coord <= hi * dim)

    pts_roi = pts_all[mask]
    if len(pts_roi) < MARGIN_DROP_MIN_PTS:
        return None

    roi_scale = float(max(crop_h, crop_w))

    # ---------- 2) RANSAC 取候选池 ----------
    raw_cands = []
    if angle_ranges:
        for iv in angle_ranges:
            cs = ransac_line(pts_roi, roi_size=roi_scale,
                             min_inlier_ratio=cand_inlier_ratio, top_k=pool,
                             angle_range=iv)
            raw_cands.extend(cs)
    else:
        raw_cands = ransac_line(pts_roi, roi_size=roi_scale,
                                min_inlier_ratio=cand_inlier_ratio, top_k=pool)

    # 去重（同一 (theta,rho) 只留一次）并按内点数降序
    seen = set()
    uniq = []
    for cnt, (theta, rho), inls in sorted(raw_cands, key=lambda t: t[0], reverse=True):
        key = (round(theta, 5), round(rho, 5))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((cnt, (theta, rho), inls))

    # ---------- 3) 几何配准 + 形状约束（Gap）：不满足“无断口”的候选在此剔除 ----------
    #   注意：Gap 是 Line 的【Shape Hard Constraint】——不能有断口。不满足就“不是一条连续直线”，
    #   属于 Detection 阶段该被筛掉的形状问题，而不是用户 JSON 指定的属性过滤。
    #   形状被拒不进入阶段二，单独计入 n_rejected_by_gap（诊断用）。
    candidates = []
    n_rej_gap = 0
    n_rej_short = 0
    for cnt, (theta, rho), inls in uniq:
        # ★★ Detected Object 口径（严格）★★
        #   一条直线的【对象】就是拟合出来的那条直线本身（x·cosθ + y·sinθ = ρ）：
        #     · 对象点集：把直线映射回原图，落在直线 ±ε 带内的真实前景像素（ε 与
        #       Ellipse / Arc 共用 EC.REPROJECT_EPS_PX）—— 不是 RANSAC inlier，也不是
        #       沿线段的等距重采样；
        #     · 方向：取直线自身法向 (cosθ, sinθ) 的垂线 (-sinθ, cosθ)，
        #       不再用 inlier 的 PCA 主方向（inlier 只是拟合证据）；
        #     · 可见范围：ε 点带投影到直线上的跨度两端 = 这条线在原图上真实可见的
        #       端点 / 长度，不再用 inlier 的投影极值。
        #   ★ 覆盖率 / Gap / object_points 全部在这同一批像素上测量（三者口径一致）。
        nx, ny = float(np.cos(theta)), float(np.sin(theta))     # 直线单位法向
        vx, vy = -ny, nx                                        # 直线单位方向（对象自身）
        angle_deg = line_orientation_deg(vx, vy)
        vdir = np.array([vx, vy])

        def _on_line(q):
            """把点投影到拟合直线上（去掉 ±band 的法向偏移，得到对象自身的端点）。"""
            d = q[0] * nx + q[1] * ny - rho
            return np.array([q[0] - d * nx, q[1] - d * ny])

        # ★ 映射回原图（Detected Object）：直线 ±ε 内的真实前景点 = 这条线的对象点集
        band_pts = line_reprojected_points(pts_roi, theta, rho)
        if len(band_pts) < 2:
            # 对象在原图上没有可见 ink（点带退化）→ 这条“线”在图上并不存在，直接丢弃。
            # 不再退回 inlier（inlier 只是拟合证据，不能用来代表对象是否可见）。
            n_rej_short += 1
            continue
        sproj = band_pts @ vdir
        p_lo = _on_line(band_pts[int(np.argmin(sproj))])
        p_hi = _on_line(band_pts[int(np.argmax(sproj))])
        length = float(np.hypot(p_hi[0] - p_lo[0], p_hi[1] - p_lo[1]))
        length_ratio = length / (roi_scale + 1e-9)

        # —— 碎线过滤（★对象口径，取代旧的内点个数门）——
        #   判据是“这条线在原图上真实可见的长度”，不是“RANSAC 收了多少内点像素”。
        if length < MIN_OBJECT_LENGTH_PX:
            n_rej_short += 1
            continue

        # Gap（断口）与覆盖率都在【映射回原图的 ε 点带】上测量，而不是在 RANSAC inlier 上测量。
        gap_px, span = line_max_gap(band_pts, vx, vy)
        # ★ 2D 连通性（Gap 的补丁）：弧长 gap 只做 1D 投影，几段互不相连的墨迹只要
        #   纵向投影重叠就量不出空档（点带横穿空白）。这里再把 ε 点带按 8-连通拆段，
        #   要求它构成【一段】连续笔画；否则同样属于“中间断开”，整条剔除。
        band_conn = line_band_components(band_pts, vx, vy, span=span)
        coverage = line_reprojection_coverage(
            pts_roi, p_lo[0], p_lo[1], p_hi[0], p_hi[1])
        # 对象点集（Object 级判定的唯一度量域）= 上面那批 ε 带内的前景像素本身，
        # 与 Gap / coverage 完全同一批点（不是在一条重采样曲线上另取点）。
        obj_pts = band_pts

        # ★ Line Shape Constraint（Detection 阶段）：直线中间【不能有任何断口 Gap】★
        #   gap_px > 0（阈值=0）→ 这条候选中间断开，不是连续直线 → 直接剔除，绝不进入下一步。
        #   · gap_px  = 沿主方向的弧长空档（1D）
        #   · band_conn["ok"] = ε 带墨迹是否为一段 8-连通笔画（2D，堵住投影重叠的盲区）
        gap_ok = (gap_px <= LINE_MAX_GAP_PX) and \
                 (gap_px <= LINE_MAX_GAP_RATIO * span + 1e-9) and \
                 band_conn["ok"]
        if not gap_ok:
            n_rej_gap += 1
            continue

        candidates.append({
            "theta": float(theta),
            "rho": float(rho),
            "n_inlier": int(cnt),            # 仅诊断（拟合证据，不参与任何 Object 判定）
            "coverage_ratio": float(coverage),
            "vx": float(vx),
            "vy": float(vy),
            "angle_deg": float(angle_deg),
            "length": float(length),
            "visible_pixels": float(length),   # 诊断字段，不参与排序
            "length_ratio": float(length_ratio),
            "gap_px": float(gap_px),
            "band_n_components": int(band_conn["n_components"]),  # 诊断：ε 带 8-连通段数
            "endpoints": (float(p_lo[0]), float(p_lo[1]), float(p_hi[0]), float(p_hi[1])),
            "object_points": obj_pts,        # 对象采样点（Detected Object 的度量域）
            "n_object_points": int(len(obj_pts)),
            "inliers": inls,                 # 仅诊断/兼容（禁止用于 Object 判定）
        })

    return {"candidates": candidates, "pts_roi": pts_roi, "n_raw": len(uniq),
            "n_rejected_by_gap": n_rej_gap, "n_rejected_by_short": n_rej_short}


def ShapeConstraintFilteringFunction(n_inlier, angle_deg, length_ratio,
                                     endpoints, inliers, theta, rho,
                                     vx, vy, length, gap_px,
                                     crop_h, crop_w,
                                     length_range=None, angle_ranges=None,
                                     position=None):
    """
    【阶段二 Filtering —— Shape Constraint Filtering Function（形状约束过滤函数）】

    对【单个】已经过阶段一几何配准的直线候选，逐条判定下面【3 条 Properties 硬约束】
    （均来自 JSON、与“线形状是否合格”无关的用户属性）是否同时满足；
    任一不满足 → 该候选被拒绝（passed=False），并给出 reject_reason。

    3 条硬约束（顺序即拒绝优先级）：
      ① Angle   ：走向角 ∈ angle_ranges 的并集（angle_in_interval 严格环形判定）；
      ② Length  ：length_ratio（真实线段长度 / 裁剪图较长边）∈ length_range；
      ③ Position：实线段整段落在 position 矩形内（_line_segment_within_position_imcoord）。

    说明：Line 的【形状约束 Gap（不能有断口）】已在阶段一 Detection 判定完毕，候选进入本
    函数时必然“无断口”；本函数只做 Properties 过滤，不再判定 Gap。“是不是一条直线”与
    “是不是用户想要的那条直线”在此彻底分开。

    返回 dict：
      {
        "passed": bool,
        "reject_reason": str|None,   # angle/length/position；全通过为 "ok"
        "constraints": {...每条约束的实测值与 range 明细...},
      }
    本函数为【纯函数】，不读取任何 JSON / 文件，也不生成候选。
    """
    angle_ranges = angle_ranges or []
    xa, ya, xb, yb = endpoints

    # —— ① Angle ——
    angle_ok = True
    if angle_ranges:
        angle_ok = any(angle_in_interval(angle_deg, lo, hi) for lo, hi in angle_ranges)

    # —— ② Length ——
    length_ok = True
    if length_range is not None:
        lo, hi = length_range
        length_ok = (lo <= length_ratio <= hi)

    # —— ③ Position（实线段整段落在 position 内） ——
    position_ok = _line_segment_within_position_imcoord(
        xa, ya, xb, yb, crop_h, crop_w, position)

    # —— 判定：任何一条不满足即拒绝（按优先级给出 reject_reason） ——
    if not angle_ok:
        reject_reason = "angle"
    elif not length_ok:
        reject_reason = "length"
    elif not position_ok:
        reject_reason = "position"
    else:
        reject_reason = "ok"

    return {
        "passed": bool(reject_reason == "ok"),
        "reject_reason": reject_reason,
        "constraints": {
            "angle":    {"value": round(float(angle_deg), 3),
                         "range": angle_ranges or None, "ok": bool(angle_ok)},
            "length":   {"value": round(float(length_ratio), 4),
                         "range": length_range, "ok": bool(length_ok)},
            "position": {"ok": bool(position_ok)},
        },
    }


def line_sort_key(candidate):
    """
    【Top-K 排序键（Object Coverage Ratio 口径）】—— 单独成函数，便于诊断脚本 monkey-patch 做 A/B。

    当前口径（2026-11 用户指定）：
      只按 coverage_ratio 降序；不再使用 visible_pixels / n_object_points。
      coverage_ratio 与 Visual Similarity 一样，都是“覆盖”语义的排序依据。
    RANSAC 内点数 / inliers 不参与排序（拟合证据，不是对象属性）。

    ★ 注意：coverage_ratio 现按【ε 带前景像素覆盖的弧长占比】测量（与 Gap 共用
      EC.path_gap_structure），有断口时会真实下降；但 Line 的 Gap 硬约束要求
      gap_px == 0 且 ε 带是单段 8-连通，因此进入 Top-K 的候选 coverage 恒为
      1.000（见 known_issues.md 待办 1），同分时退化为稳定排序。
    """
    return (-float(candidate["coverage_ratio"]),)


def detect_lines_topk(pts_all, crop_h, crop_w, position=None,
                      length_range=None, angle_ranges=None, top_k=None):
    """
    【对外入口】Line 检测，严格分两阶段执行：
      阶段一 Detection  —— generate_line_candidates()：RANSAC 生成候选池 + 以 Gap(不能有断口)
                          形状约束剔除“不是连续直线”的候选。
      阶段二 Filtering  —— ShapeConstraintFilteringFunction()：对每个候选逐条判定
                          Angle / Length / Position 三条 Properties 硬约束。
    两阶段之间通过候选列表传递：Detection 先产出【合格候选】，Filtering 再【统一过滤】。
    之后对通过者只按【coverage_ratio】降序排序并截断到前 K 条
    （visible_pixels 仅作诊断字段，不参与排序；不是 RANSAC 内点计数）。

    在 Position / Length / Angle 三个硬约束下做直线检测，返回【完全满足全部约束】的候选列表。
    本函数不读取任何 JSON / 文件；【只接收三个逻辑参数】：
      position     : dict {"x":[lo,hi],"y":[lo,hi]} / (pos_name,axis,lo,hi) / None —— Position
      length_range : (lo, hi) 或 None —— Length，相对裁剪图较长边的比例区间
      angle_ranges : [(lo, hi), ...]   —— Angle，角度区间（度，并集）
      top_k        : 最终返回条数上限 K；None 时用 settings.py 的 LINE_TOP_K（模块别名 TOP_K）
    其余参数（RANSAC 迭代/阈值、最小内点占比、候选池大小等）全部取自 settings.py（经本模块别名）。

    【约束分两类】
      · Shape Hard Constraint（Detection 阶段，非 Properties）：Line 不能有断口 Gap ——
        把直线映射回原图、取 ±ε 带内的真实前景点（不是 RANSAC inlier），按弧长覆盖结构
        （每像素 ±0.5px 足迹）测得的最长断口必须为 0（LINE_MAX_GAP_PX = LINE_MAX_GAP_RATIO = 0；
        与拟合直线共线的连续笔画 gap 恒为 0，任何 > 0 都是真实断开）
        即“不是连续直线”，在阶段一直接剔除（计入 n_rejected_by_gap）。
      · Properties 硬约束（Filtering 阶段，来自 JSON）——每个候选必须同时满足下面三条才返回：
        ① Angle ：候选走向角 ∈ angle_ranges 的并集（angle_in_interval 严格环形判定）；
        ② Length：候选真实线段长度 / 裁剪图较长边 ∈ length_range；
        ③ Position：候选【实线段】整段落在 position 矩形内（逐点采样判定）。
    流程（★关键：先在全量候选上过滤+排序，再截断 Top-K，避免截断后排序错乱）：
      1) Detection：RANSAC 取【候选池】（候选池 >= K，保证过滤后仍能凑够 K 条），
         并做几何配准（走向角/端点/长度/最大空档）；有方向区间时对每个区间分别取候选，
         避免目标方向被其它方向挤掉。
      2) Filtering：对候选池逐条判定 ①②③④，只保留【全部通过】的候选，并记录各约束拒绝计数。
      3) 全部通过者只按【覆盖率 coverage_ratio】降序，再截断到前 K 条 ——
           排序键是 Object 口径的覆盖率；visible_pixels / n_object_points 仅诊断，
           RANSAC 内点数不参与排序。

    返回 dict（而不是裸列表），让上层能区分“检测到”与“约束把候选全否了”：
      {
        "candidates": [ {theta,rho,n_inlier,coverage_ratio,angle_deg,length,length_ratio,
                         gap_px,endpoints,object_points,n_object_points,inliers,
                         "constraints": {"angle":{"value","range","ok"},
                                         "length":{"value","range","ok"},
                                         "position":{"ok"},
                                         "gap":{"value","max_px","max_ratio","ok"}},
                         "detected": True, "reason": "ok"}, ... ],
                         # 已按 coverage_ratio 降序、截断到 K；
                         # visible_pixels / n_object_points 仅诊断，不参与排序；
                         # object_points 是 ε 带内的前景像素（Detected Object，
                         # Object 度量的唯一口径），inliers / n_inlier 只是 RANSAC
                         # 拟合证据（诊断用）。
        "n_raw":     候选池大小,
        "n_rejected_by_angle": ...,
        "n_rejected_by_length": ...,
        "n_rejected_by_position": ...,
        "n_rejected_by_gap": ...,
        "n_rejected_by_short": ...,
        "n_passed":  通过全部约束的候选数,
        "detected":  bool(n_passed > 0),
      }
      兼容：为便于旧调用方，dict 同时提供 "topk" 键 == "candidates"。
    """
    def _empty_result(n_raw=0):
        return {"candidates": [], "topk": [], "n_raw": n_raw,
                "n_rejected_by_angle": 0, "n_rejected_by_length": 0,
                "n_rejected_by_position": 0, "n_rejected_by_gap": 0,
                "n_rejected_by_short": 0,
                "n_passed": 0, "detected": False}

    # ==========================================================
    # 阶段一 Detection：生成候选池（不做任何用户硬约束判定）
    # ==========================================================
    det = generate_line_candidates(
        pts_all, crop_h, crop_w, position=position,
        angle_ranges=angle_ranges, top_k=top_k)
    if det is None:
        return _empty_result()
    cands = det["candidates"]
    n_raw = det["n_raw"]
    # Line Shape Constraint（Gap 断口）拒绝数：由 Detection 阶段统计并透传（形状类拒绝）。
    n_rej_gap = det.get("n_rejected_by_gap", 0)
    if n_raw == 0:
        return _empty_result()

    # ==========================================================
    # 阶段二 Filtering：逐条判定 Properties 硬约束（Angle/Length/Position）
    # ==========================================================
    passed = []
    n_rej_angle = n_rej_length = n_rej_position = 0
    for c in cands:
        f = ShapeConstraintFilteringFunction(
            c["n_inlier"], c["angle_deg"], c["length_ratio"],
            c["endpoints"], c["inliers"], c["theta"], c["rho"],
            c["vx"], c["vy"], c["length"], c["gap_px"],
            crop_h, crop_w,
            length_range=length_range, angle_ranges=angle_ranges, position=position)
        if not f["passed"]:
            reason = f["reject_reason"]
            if reason == "angle":
                n_rej_angle += 1
            elif reason == "length":
                n_rej_length += 1
            elif reason == "position":
                n_rej_position += 1
            continue
        passed.append({
            "theta": c["theta"],
            "rho": c["rho"],
            "n_inlier": c["n_inlier"],          # 仅诊断（拟合证据）
            "coverage_ratio": float(c["coverage_ratio"]),
            "angle_deg": c["angle_deg"],
            "length": c["length"],
            "visible_pixels": c["visible_pixels"],
            "length_ratio": c["length_ratio"],
            "gap_px": c["gap_px"],
            "endpoints": c["endpoints"],
            "object_points": c["object_points"],   # 对象采样点（Object 度量的唯一口径）
            "n_object_points": c["n_object_points"],
            "inliers": c["inliers"],               # 仅诊断/兼容（禁止用于 Object 判定）
            "constraints": f["constraints"],
            "detected": True,
            "reason": "ok",
        })

    # ==========================================================
    # 排序 + 截断 Top-K
    # ==========================================================
    k = TOP_K if top_k is None else int(top_k)
    # 排序键：只按 coverage_ratio（对象自身覆盖率）降序；
    # 不再使用 visible_pixels / n_object_points。
    # RANSAC 内点数【不参与排序】（拟合证据，不是对象属性）。
    passed.sort(key=line_sort_key)
    candidates = passed[:k]

    return {
        "candidates": candidates,
        "topk": candidates,                 # 旧调用方兼容
        "n_raw": n_raw,
        "n_rejected_by_angle": n_rej_angle,
        "n_rejected_by_length": n_rej_length,
        "n_rejected_by_position": n_rej_position,
        "n_rejected_by_gap": n_rej_gap,
        "n_rejected_by_short": int(det.get("n_rejected_by_short", 0)),
        "n_passed": len(passed),
        "detected": len(passed) > 0,
    }


# ================================================================
# 【Fake line filtering】—— 三条 Line 围成一个闭合三角形时，它们其实是同一个椭圆
# ================================================================
# 名字：fake_line_filtering（Fake line filtering）。
# 判据（用户口径，更新版）：
#   同一组已检出的 Line 里，如果【三条线】两两相交、交点正好落在三条线段的端点上
#   （= 闭合）、把一块【离三条线都 >= 2ε 的空白】围在中间，并且【内部是平滑曲线、
#   没有锐角】（= 更像 arc / ellipse），那么这三条线不是"三条直线"，而是【同一个闭合环
#   （椭圆 / 弧）上的三条弦】。此时三条线全部剔除（Set 作废），不再进入 Similarity。
#   ★ 为什么真 4 不会被误杀：
#     ① 真 4 的三条线确实也两两相交，但交点在粗笔画内部 —— 笔画有厚度，三角内部
#        "离三条中心线都 >= 3px"的空白几乎不存在（实测 rin 最大 3.08px < 阈值 3.3px）；
#     ② 真 4 的三条是真正的直线，顶点是尖角（弦外没有墨迹）；而闭合环被拆成三条弦时，
#        环的墨迹会在弦【外侧】鼓出一段圆弧 → 顶点外侧有墨迹。新判据 ③ 正是据此区分
#        "三条直线（尖角）"与"椭圆的三条弦（平滑圆弧）"。
# 落点（严格）：【Set 级】。闭合三角形需要三个 Line object 同时在场；单个 Object 的
#   Top-K 里只有"同一个对象的候选"，谈不上闭合。所以实现留在本文件（纯几何，不读
#   JSON / 文件），由 image_recognition/multi_rule_detection.constraint_filtering
#   在 ⓪ Overlapped Objects Removal 之后、relations 之前调用。
# ★ 与 fake_arc_filtering 是两件完全不同的事，不共用函数 / 常量 / 口径：
#   后者是 Arc Detection 内部的"这条 Arc 已被某个 Detected Ellipse 吃掉"（单向包含率），
#   本函数是 Set 级的"这三条 Line 围出的其实是一个椭圆"（闭合三角形几何）。
# ================================================================
def _fake_line_segment(cand):
    """
    从一个 Line 候选里取出【线段端点 + 单位方向 + 长度】。

    优先用 endpoints（x0,y0,x1,y1）—— 端点本身就投影在拟合直线上，所以它同时给出
    "无限长直线"与"有限线段"两种几何；endpoints 缺失时退回用角度参数 theta/rho +
    length 还原同一条线段（兼容只带角度参数的旧候选 / 诊断脚本）。
    返回 (p0, u, length)；不可用 → None。
    """
    if not isinstance(cand, dict):
        return None
    ep = cand.get("endpoints")
    if ep is not None:
        try:
            x0, y0, x1, y1 = [float(v) for v in ep]
        except (TypeError, ValueError):
            return None
        p0 = np.array([x0, y0], float)
        p1 = np.array([x1, y1], float)
    else:
        theta, rho, length = (cand.get("theta"), cand.get("rho"), cand.get("length"))
        if theta is None or rho is None or length is None:
            return None
        theta, rho, length = float(theta), float(rho), float(length)
        n = np.array([np.cos(theta), np.sin(theta)], float)      # 法向
        u = np.array([-np.sin(theta), np.cos(theta)], float)     # 走向
        p0 = rho * n - 0.5 * length * u
        p1 = rho * n + 0.5 * length * u
    d = p1 - p0
    length = float(np.hypot(d[0], d[1]))
    if not np.isfinite(length) or length <= 1e-9:
        return None
    return p0, d / length, length


def _fake_line_intersection(p0, u0, p1, u1):
    """
    两条【无限长直线】的交点与夹角正弦（u0/u1 为单位方向）。平行 / 退化 → None。
    直线用点 + 单位方向表示：X = p0 + t·u0，且 (X - p1) × u1 = 0。
    """
    cr = float(u0[0] * u1[1] - u0[1] * u1[0])
    if abs(cr) <= 1e-9:
        return None
    d = p1 - p0
    t = float(d[0] * u1[1] - d[1] * u1[0]) / cr
    return p0 + t * u0, abs(cr)


def _fake_triangle_metrics(V):
    """
    三角形的面积 / 周长 / 内切圆半径 / 内心。退化（共线 / 顶点重合）→ rin=0。
    ★ 内切圆半径 rin 是本过滤的核心尺度：它正好是"离三条边都 >= rin 的点"的半径，
      也就等于"三角形内部能放下的最大空白圆的半径"（空白的半径 = rin - 边距）。
    """
    V = np.asarray(V, float).reshape(3, 2)
    a = float(np.hypot(*(V[1] - V[0])))        # 边 V0V1（对着顶点 V2）
    b = float(np.hypot(*(V[2] - V[1])))        # 边 V1V2（对着顶点 V0）
    c = float(np.hypot(*(V[0] - V[2])))        # 边 V2V0（对着顶点 V1）
    e1, e2 = V[1] - V[0], V[2] - V[0]
    area = 0.5 * abs(float(e1[0] * e2[1] - e1[1] * e2[0]))
    per = a + b + c
    rin = (2.0 * area / per) if per > 1e-9 else 0.0
    incenter = (a * V[2] + b * V[0] + c * V[1]) / per if per > 1e-9 else V.mean(axis=0)
    return {"area": area, "perimeter": per, "inradius": rin, "incenter": incenter}


def _fake_triangle_corner_gaps(segs, V):
    """
    6 个"顶点没被线段覆盖到"的长度（px）+ 三个顶点之间的边长。

    第 i 条线参与两个顶点：V[(i-1)%3]（它与前一条线的交点）与 V[i]（它与后一条线的
    交点）。这两个交点必须落在【该线段自己的区间 [0, length]】内（容差 = JOIN_TOL）：
    交点跑到线段的延长线上 = 三条线其实互不相接，只是三条无限长直线恰好相交（V 字形
    或"#"字形），不构成"三条线围出的封闭空间"。
    """
    gaps, sides = [], []
    for i in range(3):
        p0, u, length = segs[i]
        s_a = float((V[(i - 1) % 3] - p0) @ u)     # 顶点在该线段上的弧长坐标
        s_b = float((V[i] - p0) @ u)
        gaps.append(max(0.0, -min(s_a, s_b)))              # 低端没覆盖到的长度
        gaps.append(max(0.0, max(s_a, s_b) - length))      # 高端没覆盖到的长度
        sides.append(float(np.hypot(*(V[i] - V[(i - 1) % 3]))))
    return gaps, sides


def _fake_triangle_corner_bulge(pts, V, incenter, radius, out_px):
    """
    逐个顶点统计【弦外鼓出去】的墨迹点数 —— 判定"内部是不是平滑曲线（有没有锐角）"。

    闭合环（椭圆 / 弧）被拆成三条弦时，弦本身在顶点处是尖角，但环的墨迹在弦【外侧】
    鼓出一段圆弧（见回归测试的 corner_ink：弦上墨迹 + 顶点外侧圆弧）。三条真正的直线
    在顶点处只是两条线段相交的尖角，弦外几乎没有墨迹（最多半个笔宽）。
    因此：某顶点在「沿外角平分线、越过顶点 >= out_px、距离顶点 <= radius」的区域里有墨迹
    → 该顶点是平滑的（圆弧鼓出）；没有 → 该顶点是尖角（锐角）。

    参数：
      pts      : 前景像素点 (N,2)
      V        : 三角形三个顶点 (3,2)
      incenter : 内切圆圆心（从内心指向顶点的方向即"外侧" = 外角平分线方向）
      radius   : 每个顶点向外搜索的半径 (px)
      out_px   : 必须越过顶点沿外角平分线多远才算"鼓出" (px)
    返回 (counts, pts_per_vertex)：
      counts[k]         = 第 k 个顶点外侧"鼓出"的墨迹点数；
      pts_per_vertex[k] = 这些点的坐标 (ndarray，可能为空)。
    """
    V = np.asarray(V, float).reshape(3, 2)
    P = (np.asarray(pts, float).reshape(-1, 2) if pts is not None
         else np.zeros((0, 2), float))
    C = np.asarray(incenter, float).reshape(2)
    counts, pts_per_vertex = [], []
    for k in range(3):
        out = V[k] - C
        n = float(np.hypot(out[0], out[1]))
        if n <= 1e-9:                               # 顶点与内心重合 → 无方向可言
            counts.append(0)
            pts_per_vertex.append(P[:0])
            continue
        out = out / n
        rel = P - V[k]
        dist = np.hypot(rel[:, 0], rel[:, 1])
        proj = rel @ out                             # 沿外角平分线的有向距离
        chosen = P[(dist <= radius) & (proj >= out_px)]
        counts.append(int(len(chosen)))
        pts_per_vertex.append(chosen)
    return counts, pts_per_vertex


def closed_triangle_metrics(detected_lines, pts_all=None, join_tol_px=None,
                            min_join_angle_deg=None, min_area_px2=None,
                            inner_margin_px=None, min_clearance_px=None,
                            corner_radius_px=None, corner_out_px=None,
                            corner_min_points=None):
    """
    【Fake line filtering 的判据函数】三条 Line 是否围成一个"内部是平滑曲线（没有锐角）"
    的闭合三角形 —— 也就是"这三条线其实是同一个闭合环（椭圆 / 弧）的三条弦"。

    参数（都可覆盖；None → 取 detection_settings.py 里的标定值）：
      detected_lines     : 恰好 3 条 Line 候选（dict，含 endpoints 或 theta/rho + length）
      pts_all            : 前景像素点 (N,2)；None → 跳过 ③"内部是平滑曲线"（只做几何判定，
                           此时 smooth / corner_bulge / n_smooth_vertices 记为 None = 未知）
      join_tol_px        : ① 顶点到线段端点的最大未覆盖长度
      min_join_angle_deg : ① 相邻两线夹角下限（更小 = 细缝 / 近似共点，不成三角）
      min_area_px2       : ② 三角形面积下限
      inner_margin_px    : ② "内部空白"口径：离三条边都 >= 该值
      min_clearance_px   : ② 上述空白区还要再净空这么多（rin >= inner_margin + clearance）
      corner_radius_px   : ③ 每个顶点向外搜索"圆弧鼓出"墨迹的半径
      corner_out_px      : ③ 墨迹越过顶点沿外角平分线 >= 该值才算"鼓出"
      corner_min_points  : ③ 每个顶点至少这么多"鼓出"墨迹点才算"平滑（无锐角）"

    返回 dict（closed=True 才表示"是同一个椭圆"，调用方据此剔除这三条线）：
      {"closed", "reject_reason", "n_lines", "vertices", "sides", "gaps", "max_gap",
       "area", "perimeter", "inradius", "incenter", "join_angles_deg", "clearance",
       "hole_margin_px", "corner_radius_px", "corner_out_px",
       "corner_bulge", "n_smooth_vertices", "smooth"}
      reject_reason ∈ {"not-3-lines", "degenerate-line", "parallel-lines", "sliver-angle",
                       "small-area", "open-corner", "no-hole", "sharp-corner", "ok"}
      ★ closed=True 当且仅当 ①②③ 全部满足：闭合、内部真有空白、内部是平滑曲线（没有锐角）。
    """
    join_tol_px = (LINE_FAKE_CLOSED_JOIN_TOL_PX if join_tol_px is None else join_tol_px)
    min_join_angle_deg = (LINE_FAKE_CLOSED_MIN_JOIN_ANGLE_DEG
                          if min_join_angle_deg is None else min_join_angle_deg)
    min_area_px2 = (LINE_FAKE_CLOSED_MIN_AREA_PX2 if min_area_px2 is None else min_area_px2)
    inner_margin_px = (LINE_FAKE_CLOSED_INNER_MARGIN_PX
                       if inner_margin_px is None else inner_margin_px)
    min_clearance_px = (LINE_FAKE_CLOSED_MIN_CLEARANCE_PX
                        if min_clearance_px is None else min_clearance_px)
    corner_radius_px = (LINE_FAKE_CLOSED_CORNER_RADIUS_PX
                        if corner_radius_px is None else corner_radius_px)
    corner_out_px = (LINE_FAKE_CLOSED_CORNER_OUT_PX
                     if corner_out_px is None else corner_out_px)
    corner_min_points = (LINE_FAKE_CLOSED_CORNER_MIN_POINTS
                         if corner_min_points is None else corner_min_points)

    lines = list(detected_lines or [])
    out = {"closed": False, "reject_reason": "not-3-lines", "n_lines": len(lines),
           "vertices": None, "sides": None, "gaps": None, "max_gap": None,
           "area": None, "perimeter": None, "inradius": None, "incenter": None,
           "join_angles_deg": None, "clearance": None,
           "hole_margin_px": float(inner_margin_px),
           "corner_radius_px": float(corner_radius_px), "corner_out_px": float(corner_out_px),
           "corner_bulge": None, "n_smooth_vertices": None, "smooth": None}
    if len(lines) != 3:
        return out
    segs = [_fake_line_segment(c) for c in lines]
    if any(s is None for s in segs):
        out["reject_reason"] = "degenerate-line"
        return out

    # ① 三条线两两相交 → 三个顶点（任何一对平行 / 重合 → 不可能闭合）
    hits = [_fake_line_intersection(segs[0][0], segs[0][1], segs[1][0], segs[1][1]),
            _fake_line_intersection(segs[1][0], segs[1][1], segs[2][0], segs[2][1]),
            _fake_line_intersection(segs[2][0], segs[2][1], segs[0][0], segs[0][1])]
    if any(h is None for h in hits):
        out["reject_reason"] = "parallel-lines"
        return out
    V = np.array([h[0] for h in hits], float)
    join_angles = [float(np.degrees(np.arcsin(min(1.0, h[1])))) for h in hits]
    gaps, sides = _fake_triangle_corner_gaps(segs, V)
    m = _fake_triangle_metrics(V)
    if pts_all is None:                    # 没给前景点 → ③ 无法判定（记为未知，而不是 False）
        corner_bulge, n_smooth, smooth = None, None, None
    else:
        corner_bulge, _ = _fake_triangle_corner_bulge(
            pts_all, V, m["incenter"], corner_radius_px, corner_out_px)
        n_smooth = int(sum(1 for c in corner_bulge if c >= corner_min_points))
        smooth = (n_smooth == 3)           # 三个顶点都平滑 = 内部没有锐角
    out.update({"vertices": V.round(3).tolist(),
                "sides": [round(s, 3) for s in sides],
                "gaps": [round(g, 3) for g in gaps],
                "max_gap": float(max(gaps)),
                "area": float(m["area"]), "perimeter": float(m["perimeter"]),
                "inradius": float(m["inradius"]),
                "incenter": np.asarray(m["incenter"], float).round(3).tolist(),
                "join_angles_deg": [round(a, 2) for a in join_angles],
                "clearance": float(m["inradius"] - inner_margin_px),
                "corner_bulge": corner_bulge,
                "n_smooth_vertices": n_smooth, "smooth": smooth})

    if min(join_angles) < min_join_angle_deg:
        out["reject_reason"] = "sliver-angle"
        return out
    if m["area"] < min_area_px2:
        out["reject_reason"] = "small-area"
        return out
    if max(gaps) > join_tol_px:
        out["reject_reason"] = "open-corner"
        return out
    if (m["inradius"] - inner_margin_px) < min_clearance_px:
        out["reject_reason"] = "no-hole"
        return out
    # ③ 内部是平滑曲线（没有锐角）：三个顶点外侧都鼓出圆弧才算"椭圆的三条弦"。
    #    只要有一个顶点是尖角（外侧没鼓出）→ 它就是真正的三条直线 → 保留（不剔除）。
    if pts_all is not None and not smooth:
        out["reject_reason"] = "sharp-corner"
        return out
    out["closed"] = True
    out["reject_reason"] = "ok"
    return out


def _fake_line_label(cand):
    """诊断用：一条 Line 候选的可读标识（优先 name / description / order）。"""
    for key in ("name", "object description", "object_description", "object_name", "order"):
        v = cand.get(key) if isinstance(cand, dict) else None
        if v not in (None, ""):
            return str(v)
    return "Line"


def _fake_line_filtering_info(reason, **kw):
    """Fake line filtering 的诊断信息骨架（各分支只补自己的字段）。"""
    info = {"applied": False, "reason": reason,
            "enabled": bool(FAKE_LINE_FILTERING_ENABLED),
            "join_tol_px": float(LINE_FAKE_CLOSED_JOIN_TOL_PX),
            "min_join_angle_deg": float(LINE_FAKE_CLOSED_MIN_JOIN_ANGLE_DEG),
            "min_area_px2": float(LINE_FAKE_CLOSED_MIN_AREA_PX2),
            "inner_margin_px": float(LINE_FAKE_CLOSED_INNER_MARGIN_PX),
            "min_clearance_px": float(LINE_FAKE_CLOSED_MIN_CLEARANCE_PX),
            "corner_radius_px": float(LINE_FAKE_CLOSED_CORNER_RADIUS_PX),
            "corner_out_px": float(LINE_FAKE_CLOSED_CORNER_OUT_PX),
            "corner_min_points": int(LINE_FAKE_CLOSED_CORNER_MIN_POINTS),
            "n_lines": 0, "n_usable": 0, "n_triples": 0, "n_rejected": 0, "rejected": [],
            "dropped_indices": []}

    info.update(kw)
    return info


def fake_line_filtering(detected_lines, pts_all=None, enabled=None, **metric_kw):
    """
    【Fake line filtering】剔除"三条 Line 其实围出了同一个椭圆"的那三条线。

    语义（严格）：输入是【同一个 Detected Object Set 里的 Line 对象】；函数判断其中是否
    存在三条线围成的"内部是平滑曲线（没有锐角）"的闭合三角形（closed_triangle_metrics
    的 closed=True）：
      · 命中 → 剔除【参与闭合三角形的那三条线】（Set 里只有这三条时即返回空列表，
        因为这三条线都是同一个环的弦，整组作废）；
      · 未命中 → 返回 (原样列表, info)：一条都不动（保持输入顺序与对象身份）。

    参数：
      detected_lines : Line 候选列表（dict：endpoints 或 theta/rho + length）
      pts_all        : 前景像素点 (N,2)；None → 只做几何判定（③"内部是平滑曲线"不检查）
      enabled        : None → 取模块开关 FAKE_LINE_FILTERING_ENABLED（上层 / 测试可覆盖）
      **metric_kw    : 透传给 closed_triangle_metrics 的阈值覆盖（单测用）

    返回 (kept, info)，info 字段：
      {"applied", "reason", "enabled", <全部生效阈值>,
       "n_lines", "n_usable", "n_triples", "n_rejected",
       "rejected": [{"indices", "labels", <closed_triangle_metrics 的全部实测值>}],
       "dropped_indices": [被剔除的候选在输入列表里的下标]}
      reason ∈ {"disabled", "not-enough-lines", "kept", "closed-triangle"}
    """
    lines = list(detected_lines or [])
    info = _fake_line_filtering_info("disabled", n_lines=len(lines))
    if enabled is None:
        enabled = FAKE_LINE_FILTERING_ENABLED
    info["enabled"] = bool(enabled)
    if not enabled:
        return lines, info
    if len(lines) < 3:
        info["reason"] = "not-enough-lines"
        return lines, info

    # 只有拿到线段几何的候选才参与组合（缺字段的候选原样留在 kept 里）
    usable = [(i, c) for i, c in enumerate(lines) if _fake_line_segment(c) is not None]
    info["n_usable"] = len(usable)
    if len(usable) < 3:
        info["reason"] = "not-enough-lines"
        return lines, info

    n_triples, rejected = 0, []
    for a in range(len(usable) - 2):
        for b in range(a + 1, len(usable) - 1):
            for c in range(b + 1, len(usable)):
                trip = [usable[a][1], usable[b][1], usable[c][1]]
                m = closed_triangle_metrics(trip, pts_all, **metric_kw)
                n_triples += 1
                if not m["closed"]:
                    continue
                rec = {"indices": [usable[a][0], usable[b][0], usable[c][0]],
                       "labels": [_fake_line_label(x) for x in trip]}
                rec.update({k: v for k, v in m.items() if k != "closed"})
                rejected.append(rec)
    info["n_triples"] = n_triples
    info["n_rejected"] = len(rejected)
    info["rejected"] = rejected
    if rejected:
        # 参与闭合三角形的那三条线剔除：它们是同一个闭合环（椭圆）的三条弦。
        # Set 里通常只有这三条 → 返回空列表，该 Set 整体作废（由调用方判定 applied）。
        drop = {i for r in rejected for i in r["indices"]}
        info["applied"] = True
        info["reason"] = "closed-triangle"
        info["dropped_indices"] = sorted(drop)
        return [c for i, c in enumerate(lines) if i not in drop], info
    info["reason"] = "kept"
    return lines, info


# ===================== 说明 =====================
# 本文件是【纯检测库】，不含任何 __main__ 演示、也绝不读取 JSON / 文件。
# 调用方只需传入 Position / Length / Angle 三个参数，其余参数本库自定：
#   · 预处理：  prep = prepare_image(img)
#   · 检测：    topk = detect_lines_topk(prep["pts_all"], prep["crop_h"], prep["crop_w"],
#                                        position=..., length_range=..., angle_ranges=...)
# 由主程序（如 image_recognition/multi_rule_detection.py）负责读取 Digit JSON 并组装这三个参数。
