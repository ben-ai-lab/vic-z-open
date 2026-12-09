# visualise_digit.py
# 单张 / 少量 MNIST Image 的 Digit Recognition 可视化驱动 —— 【不是独立程序】，
# 识别算法始终在 image_recognition/vic_main.py + multi_rule_detection.py 里。
#
# 本文件做三件事：
#   1) 在下面【调试参数】区集中配置调试条件（读哪张图、用哪个 Digit JSON）；
#   2) 按这些参数从 MNIST Test 集取出 Image，随后逐 JSON 调用 Digit Recognition
#      （DR.multi_rule_detection_function；Digit JSON / basic_props 仍由 vic_main 的
#       读取层读入后【作为数据】传下去）；
#   3) 在本文件内完成【可视化】—— vic_main.py / multi_rule_detection.py 均不含绘图代码：
#        · 每个样本画【两行】Detected Object Set（Set 本体直接取 detection 函数的
#          输出 result["per_definition"][i]["detected_object_sets"]，CM 只提供指标）：
#            第一行 = Visual Similarity 概率最大的那个 Set；
#            第二行 = Concept Matching 概率 P(Set)（= matching_probability）最大的那个 Set。
#
# ★ 输出【只有图】：写到 SAVE_DIR（默认 tmp/，文件名 VIC_digit*.png），
#   不写 VIC_classification_results.json，也不写任何其它文件。正因如此，本脚本【不调用】
#   vic_main.main()——main 的职责是跑全量 + 把结果写盘，而这里只需要一次纯识别。
#
# 用法（以【仓库根目录】为工作目录）：
#   python model_analysis/visualise_digit.py
#   python model_analysis/visualise_digit.py knowledge_base/complex_concepts_combined/digit_4_combined.json
#   python model_analysis/visualise_digit.py a.json b.json ...   # 多个 JSON 各自独立跑一遍
# 指定某一张 / 某几张 MNIST Test 图片（结果 JSON 里的 "id"）：设置下面的 IMAGE_ID（单个 int
#   或 int 列表），即可跳过 LABEL / N_SAMPLE 抽样，只把这些 Image 走完整的识别 + 可视化流程。
# ================================================================
# ==================  调试参数（→ VICConfig）  ===================
# ================================================================
# DEBUG：
#   True  → 用下面这些调试参数（少量样本、指定图片 …）；
#   False → 用 vic_main.VICConfig 的默认值（label=None / n_sample=-1 → 全量 Test 集），
#           下面的参数全部忽略。
#           ★ 本脚本只画图、不写盘；跑全量等于一次画 10000 列，一般没有意义。
DEBUG = True

# 输入的 JSON 文件路径（单个字符串，或路径列表；命令行传参时以命令行为准）。
#   相对路径按项目根解析；严格的：不存在会直接报错。
#INPUT_JSON = "knowledge_base/complex_concepts_standard/digit_4_standard.json"
INPUT_JSON = "knowledge_base/complex_concepts_standard/digit_5_standard.json"

# 从 MNIST Test 集中抽取的数字标签：None = 所有标签；0~9 = 只测该标签。
LABEL = 5

# 指定要提取并可视化的 MNIST Test 样本 ID（下标）：None = 不指定（仍按上面的 LABEL / N_SAMPLE 抽样）；
#   int = 只提取这一张；list / tuple = 提取这几张（按给定顺序，重复的只跑一次）。
#   ★ 指定 ID 后跳过 LABEL / N_SAMPLE / SEED 的抽样逻辑（LABEL 不再做筛选；子图标题里的 y= 仍是
#     该图片在 MNIST 里的真实标签），不会因为 LABEL 与图片真实标签不同而取不到图。
#   例：IMAGE_ID = 855 → 只把 MNIST Test 第 855 号图片走一遍完整的识别 + 可视化流程。
IMAGE_ID = None






# 每个 JSON 抽取多少张 MNIST 样本：-1 = 全部；>0 = 随机抽取该数量。
N_SAMPLE = 5

# 随机种子：固定整数 → RANSAC 采样流可复现（同一张图每次画出【完全相同】的 Set / 开口角度）；
#   None → 每次运行随机（同一张图的拟合结果会变，不利于对比调试）。
#   注意：IMAGE_ID 已指定时，这里不参与抽样（用哪张图由 IMAGE_ID 决定），只决定 RANSAC 的随机序列。
SEED = None

# 是否在终端打印运行日志（每个 JSON / 每个样本的 probability、保存路径等）。
VERBOSE = False

# 是否可视化（每个 JSON 一张 "2 行 × N 列" 的图：每列一个样本）。
#   第一行 = 该样本【Visual Similarity 概率最大】的 Detected Object Set；
#   第二行 = 该样本【Concept Matching 概率 P(Set) 最大】的 Detected Object Set。
VISUALIZE = True

# 每张图最多画多少列（样本）；样本数超过它时自动分页（文件名后缀 _p2/_p3 …），
#   避免一张图宽到屏幕放不下（放不下就看不全）。6 列 × 2 行 ≈ 13.8 × 5.4 英寸，
#   在普通笔记本屏幕上能完整看清；想一次看更多样本可以调大（图会变宽、字相对变小）。
MAX_COLS = 8

# 是否弹窗（plt.show）。默认 False：不弹窗，图只存盘（无头环境/批处理直接跑）。
SHOW = False

# 存图目录：非 None 时把可视化图保存到该目录，文件名 VIC_digit*.png
#   （单 JSON / 单页 = VIC_digit.png；多 JSON 或多页才加 _<JSON名> / _p2 后缀区分）。
#   相对路径按项目根解析。★ 本脚本唯一的输出就是这些 PNG（目录不存在会自动创建）。
#   None → 不存图。
SAVE_DIR = "tmp"
# ================================================================

import os
import sys

import numpy as np

# 直接运行本文件（python model_analysis/visualise_digit.py）时，脚本目录是 model_analysis/，
# 不在 sys.path 上的【仓库根目录】需要补进去，才能 import image_recognition 包。
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from image_recognition import vic_main as VM          # noqa: E402
from image_recognition import multi_rule_detection as DR  # noqa: E402
from geometric_shape_detection import ellipse_common as EC  # noqa: E402


def build_config(json_input=None):
    """
    把本文件的调试参数组装成 vic_main.VICConfig —— 只用到「读哪张图」的那几个字段
    （label / n_sample / ids / seed）；VICConfig 在这里只是一个参数容器，本脚本不调用 main()。
      json_input : 命令行传入的 JSON（单个/列表）；None 时用本文件的 INPUT_JSON。
    """
    input_json = INPUT_JSON if json_input is None else json_input
    if not DEBUG:
        # 非调试：用 VICConfig 的默认值（label=None / n_sample=-1 → 全量 Test 集）。
        return VM.VICConfig(input_json=input_json)
    return VM.VICConfig(input_json=input_json,
                        label=LABEL,
                        n_sample=N_SAMPLE,
                        ids=IMAGE_ID,
                        seed=SEED,
                        verbose=VERBOSE)


def _select_image_ids(cfg, y_test):
    """
    按配置选出要可视化的 MNIST Test 下标 —— 与 vic_main.main() 里「用哪张图」的规则逐字一致：
      · cfg.ids 指定 → 直接按给定顺序取这些 id（重复的只取一次，跳过抽样）；
      · 否则按 (label, n_sample, seed) 抽样：label 决定候选池 → seed 决定抽哪几张。
    """
    if cfg.ids is not None:
        raw_ids = (cfg.ids if isinstance(cfg.ids, (list, tuple, np.ndarray))
                   else [cfg.ids])
        idx_list = np.asarray(
            list(dict.fromkeys(int(i) for i in raw_ids)), dtype=int)
        if len(idx_list) == 0:
            raise ValueError("ids 不能为空（应为 None / 单个 id / 非空 id 列表）")
        out_of_range = idx_list[(idx_list < 0) | (idx_list >= len(y_test))]
        if len(out_of_range) > 0:
            raise IndexError(
                f"ids 超出 MNIST Test 下标范围 [0, {len(y_test) - 1}]: "
                f"{out_of_range.tolist()}")
        return idx_list

    rng = np.random.default_rng(cfg.seed)
    pool = (np.arange(len(y_test)) if cfg.label is None
            else np.where(y_test == cfg.label)[0])
    if cfg.n_sample is None or cfg.n_sample == -1:
        return rng.permutation(pool)
    if cfg.n_sample > 0:
        return rng.choice(pool, size=min(cfg.n_sample, len(pool)),
                          replace=False)
    raise ValueError(f"n_sample 非法: {cfg.n_sample}"
                     f"（应设为 None / -1 / 正整数）")


def _collect_details(cfg):
    """
    逐 JSON × 逐 Image 调用 Digit Recognition，收集可视化所需的【完整】识别结果。

    ★ 本函数【不写任何文件】：
      · 不调用 vic_main.main()——main 的职责是跑全量 + 把结果覆盖写进
        tmp/VIC_classification_results.json，本脚本只画图，不能碰那个文件；
      · 直接调用 DR.multi_rule_detection_function（Digit Recognition 本体）；
        Digit JSON / basic_props 仍由 vic_main 的读取层读入，每个 JSON 只读一次；
      · 派生种子与 vic_main 的串行分支完全相同（_task_seed）：同一 SEED 下，
        这里画出来的数值就是生产口径的数值。

    返回 [{"id", "label", "json_name", "result"} ...]（result = multi-rule 的完整返回）。
    """
    _, (x_test, y_test) = VM.load_mnist(cfg.mnist_npz)
    json_input = cfg.input_json
    json_input_list = (list(json_input) if isinstance(json_input, (list, tuple))
                       else [json_input])
    json_paths = [VM.resolve_json_path(p) for p in json_input_list]
    idx_list = _select_image_ids(cfg, y_test)
    basic_props = VM.load_basic_props()      # 只读一次，向下传递（DR 不读文件）

    details = []
    for json_path in json_paths:
        json_name = os.path.basename(json_path)
        json_stem = os.path.splitext(json_name)[0]
        digit_node = VM.load_digit_node(json_path)   # 每个 JSON 只读一次
        for idx in idx_list:
            idx = int(idx)
            # 与 vic_main 串行分支同一套派生种子 → 同 SEED 下可复现且与生产一致。
            if cfg.seed is not None:
                np.random.seed(VM._task_seed(cfg.seed, idx, json_stem))
            result = DR.multi_rule_detection_function(
                x_test[idx], digit_node=digit_node, basic_props=basic_props)
            if cfg.verbose:
                print(f"[visualise_digit] {json_stem} idx={idx} "
                      f"y={int(y_test[idx])} "
                      f"matching_probability="
                      f"{float(result.get('matching_probability', 0.0) or 0.0):.3f} "
                      f"visual_similarity="
                      f"{float(result.get('visual_similarity_probability', 0.0) or 0.0):.3f} "
                      f"hit_def={result.get('def_index', -1)}", flush=True)
            details.append({"id": idx, "label": int(y_test[idx]),
                            "json_name": json_name, "result": result})
    return details


def run(config=None):
    """
    读取 Image → 逐 JSON 做 Digit Recognition → 可视化。

    ★ 唯一的输出是图：SAVE_DIR（默认 tmp/）下的 VIC_digit*.png，
      不写 VIC_classification_results.json，也不写任何其它文件。
    返回收集到的明细 [{"id", "label", "json_name", "result"} ...]。
    """
    cfg = build_config() if config is None else config
    details = _collect_details(cfg)
    if VISUALIZE and details:
        _plot_details(details, show=SHOW, save_dir=SAVE_DIR, max_cols=MAX_COLS)
    return details


# ================================================================
# ==================  可视化（仅本文件）  ==========================
# ================================================================
# 画什么：每个样本画【两行】，行内每列 = 一个样本；两行用的是【同一批候选 Set】
#        （每条 single rule 的 detection 输出 detected_object_sets，跨该 multi-rule
#          的所有 single rule），只是挑选指标不同：
#          · 第一行：Visual Similarity 概率最大的那个 Set
#                    （= match["terms"]["visual"]，即 visual_similarity_measurement 的
#                      覆盖率概率；Digit Recognition 的 visual_similarity_probability 就是
#                      它跨定义/跨 Set 的最大值）；
#          · 第二行：Concept Matching 概率 P(Set) 最大的那个 Set
#                    （= match["matching_probability"] = α·Visual + (1-α)·Rule Similarity，
#                      α = match["alpha"]；Rule Similarity = match["rule_similarity"]
#                      = 各 Object 的 Super Gaussian 相似度求和 / Object 个数）。
#                    与分类用的 matching_probability = max over rule / max over set 严格同源。
#        两行常常不是同一个 Set，正好对比“只看覆盖率”与“按概念匹配”选出的对象集差异。
#        —— 这些 detected_object_sets 已经过 Constraint Filtering；inMiddle 要求 obj_1 的
#           矩形区域落入 obj_2 的矩形区域（x / y 任一轴整段包含即通过，不是只比中心），
#           所以可视化里不会出现“中心在区域内、但两端伸出”的 Set。
#        —— 【术语】Detected Object = 该 Set 内【一个】object 的 object_points 所代表的对象；
#           Detected Object Set = 这些 Detected Object 组成的组合（数量 = 该 rule 的 objects
#           数量）。本图每一格画的是【一个 Set】，不是单个 Detected Object。
#   · 背景        ：扶正后的原图
#   · 彩色点/轮廓 ：该 Set 内每个 object 的 object_points（对象采样点）+ 对象本体
#                   （Line 画端点连线；Ellipse / Arc 画【Detected Object】——
#                    object_points 按椭圆极角连成的实弧，断口处不连线，并用虚线弦 +
#                    半透明扇形 + 角度标注标出【开口】）
#                   —— object_points 是 Object 级判定的【唯一度量域】（位置 / 重叠 /
#                      Visual 相似度 / Constraint Filtering / CM 全部用它），可视化必须
#                      用同一套点；inliers 只是 RANSAC 拟合证据（稀疏、受内点阈值影响），
#                      画它会让“看起来被覆盖的 ink”多于真正的对象覆盖（标题里的覆盖数与
#                      同一行的 Visual / vis 分项对不上），因此不再用于画点/算覆盖。
#                   —— 【不要】再画解析椭圆的整圈轮廓：那是拟合几何，不是对象；画整圈会把
#                      开口糊掉，与 opening_deg 的口径（由 object_points 量出）矛盾。
#                   —— object_points 为空（= 该 object 未检出）的 object 整条都不画，
#                      保证“没检测到的 object 不会出现在图里”。
#   · 灰色点      ：原图前景点中【未被该 Set 覆盖】的部分（与 visual 分项同一套点集，
#                   因此标题里的 covered/total 与 Visual / vis 分项严格一致）
#   · 标题        ：第一行突出 Visual、第二行突出 P(Set)，并附分项 / rule / rank / 覆盖数
_SUB_COLORS = ["red", "lime", "blue", "orange", "purple",
               "brown", "cyan", "magenta"]

# 两行分别按哪个字段挑 Set（值 = 候选 dict 里的字段名）。
_PICK_KEY = {"visual": "visual_similarity", "matching": "matching_probability"}
# 子图标题里的行标签（第一行 visual / 第二行 matching）。
_ROW_TAG = {"visual": "[max Visual]", "matching": "[max P(Set)]"}

# Detected Object 的绘制参数（Ellipse / Arc）：
#   _GAP_SPLIT_DEG 相邻对象采样点的极角差超过它 = 对象在这里真的断开（画成两段实弧；
#                  否则整圈首尾相连）。720 点采样 → 闭合环的采样间隔 ≈ 0.5°，3° 足以区分
#                  “采样缝隙”与“真断口”；
#   _GAP_SHOW_DEG  最大空档超过它才画开口标记（虚线弦 + 扇形 + 角度标注），避免闭合环
#                  被画上无意义的标记。
_GAP_SPLIT_DEG = 3.0
_GAP_SHOW_DEG = 8.0

# 版式常量（单位：英寸；按英寸精确排版，避免 GridSpec 的 hspace 在两行之间留出大片空白）：
#   _CELL_IN    每个子图的边长（图像 1:1 铺满这个正方形）；2.2 英寸时 6 列一页 ≈ 13.8 英寸宽、
#               5.4 英寸高，普通屏幕能整幅看清；三行 6pt 标题最宽约 2.0 英寸，正好放得下；
#   _TITLE_H_IN 每个子图【上方】留出的标题带宽（6pt × 3 行 × 行距 1.05 ≈ 0.27 英寸 + pad），
#               —— 两行图像之间的缝隙就等于这个带宽，不再额外加空隙；
#   _COL_GAP_IN 相邻两列之间的缝隙（很窄，仅避免标题互相压到）；
#   _HEAD_IN    顶部 suptitle 的带宽（9pt 文字 ≈ 0.15 英寸 + 它下面还要留出第一行子图的
#               标题带 0.30 英寸，否则 suptitle 会压到第一行子图的标题上）；_MARGIN_IN 左右外边距。
_CELL_IN = 2.2
_TITLE_H_IN = 0.30
_COL_GAP_IN = 0.08
_HEAD_IN = 0.55
_MARGIN_IN = 0.05


def _detected_sets_by_rule(result):
    """
    直接取【每条 single rule 探测出的 Detected Object Sets】：
      result["per_definition"][i]["detected_object_sets"]
        —— 这是 multi_rule_detection_function 原样带回的
           single_rule_detection_function 返回值（已通过 Rejection / Constraint Filtering），
           不是本文件自己拼出来的 Set。

    返回 dict：{rule_index: {rank: Detected Object Set}}。
    """
    by_rule = {}
    for d in (result.get("per_definition") or []):
        i = d.get("def_index")
        by_rule[i] = {s.get("rank", -1): s
                      for s in (d.get("detected_object_sets") or [])}
    return by_rule


def _all_concept_sets(result):
    """
    列出【所有】Detected Object Set 及其两个指标（CM 只提供指标，不提供 Set）：

      · Set 本体：result["per_definition"][i]["detected_object_sets"]
                  —— 直接来自 detection 函数的返回（test_vic 不自己构造 Set）；
      · P(Set)  ：CM 的 match["matching_probability"]
                  （= α·Visual + (1-α)·Rule Similarity，α 见 match["alpha"]）；
      · Visual  ：CM 的 match["terms"]["visual"]
                  （= visual_similarity_measurement 的 probability）；
      · Rule    ：CM 的 match["rule_similarity"]
                  （= 各 Object 相似度求和 / Object 个数；Arc/Line 用 Super Gaussian，
                    Ellipse 等硬约束型配对成功记 1.0）。

    第 j 个 Set 只与产生它的第 i 条 single rule 配对（CM 的层级约定，不交叉）。

    返回 list（没有任何 Set 时 = []），每项：
      {"rule_index", "single_rule", "rank", "object_set", "match", "terms",
       "matching_probability", "visual_similarity", "rule_similarity", "alpha"}
    """
    cm = result.get("concept_matching") or {}
    dos_by_rule = _detected_sets_by_rule(result)
    out = []
    for rule in (cm.get("single_rules") or []):
        rule_index = rule.get("rule_index", -1)
        for bound in (rule.get("sets") or []):
            match = bound.get("match") or {}
            terms = match.get("terms") or {}
            rank = bound.get("rank", -1)
            # ★ Set 本体必须用 detection 函数的输出；找不到就跳过，
            #   绝不从 CM 的配对结构里重新拼一个 Set。
            object_set = dos_by_rule.get(rule_index, {}).get(rank)
            if object_set is None:
                continue
            out.append({
                "rule_index": rule_index,
                "single_rule": rule.get("single_rule", ""),
                "rank": rank,
                "object_set": object_set,
                "match": match,
                "terms": terms,
                "matching_probability": float(
                    match.get("matching_probability", 0.0) or 0.0),
                "visual_similarity": float(terms.get("visual") or 0.0),
                "rule_similarity": match.get("rule_similarity"),
                "alpha": match.get("alpha"),
            })
    return out


def _pick_concept_set(result, mode="matching"):
    """
    取出该指标最大的 Detected Object Set。
      mode="visual"   → 按 Visual Similarity 概率取最大（第一行）；
      mode="matching" → 按 Concept Matching 概率 P(Set) 取最大（第二行）。
    找不到任何 Set → None。
    """
    cands = _all_concept_sets(result)
    if not cands:
        return None
    return max(cands, key=lambda c: c[_PICK_KEY[mode]])


def _covered_mask(image_pts, object_pts, eps):
    """原图前景点是否被对象点集覆盖（eps 半径内存在对象点 = 覆盖）。"""
    image_pts = np.asarray(image_pts, dtype=float).reshape(-1, 2)
    object_pts = np.asarray(object_pts, dtype=float).reshape(-1, 2)
    if len(image_pts) == 0:
        return np.zeros(0, dtype=bool)
    if len(object_pts) == 0:
        return np.zeros(len(image_pts), dtype=bool)
    d2 = ((image_pts[:, None, :] - object_pts[None, :, :]) ** 2).sum(-1)
    return np.sqrt(d2.min(axis=1)) <= eps


def _detected_object_segments(obj_pts, params, split_deg=None):
    """
    把 Ellipse / Arc 的【Detected Object】拆成若干段实弧（原图坐标）。

    对象本体 = 拟合椭圆映射回原图后、被真实笔画覆盖的那批【对象采样点 object_points】
    （不是整条解析椭圆，也不是 RANSAC inlier）。这里把它们按椭圆重投影后的
    【几何极角】排序（与 opening 的口径相同，见 EC.ellipse_reprojection_angles），
    再在“相邻采样点极角差 > split_deg”处切开 —— 断口就是原图上看得见的开口，
    因此画出来的必须是【一段一段的实弧】，而不是一条闭合的解析椭圆。

    参数：
      obj_pts   : 对象采样点 Nx2（per_sub["object_points"]，原图坐标）
      params    : 拟合椭圆代数参数 (A,B,C,D,E,F)
      split_deg : 切段阈值（度）；None 用 _GAP_SPLIT_DEG
    返回 (segments, opening_deg, gap_ends)：
      segments  : list of Nx2（按极角排列的实弧段；闭合环只有一段且首尾闭合）
      opening_deg : 最大空档的极角跨度（度）= 该对象的开口大小；无法判定时 None
      gap_ends  : (P1, P2) 开口两端在原图上的位置；闭合/无法判定时 None
    """
    pts = np.asarray(obj_pts, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return [], None, None
    split = _GAP_SPLIT_DEG if split_deg is None else float(split_deg)
    axis = EC.ellipse_get_axis(params)
    if axis is None or len(pts) < 3:
        # 退化：没有椭圆参数就只能按给定顺序连线（不做极角排序）
        return [pts], None, None
    cx, cy, a, b, theta = axis
    _t, ang = EC.ellipse_reprojection_angles(pts, cx, cy, a, b, theta)

    order = np.argsort(ang)
    pts_s, ang_s = pts[order], ang[order]
    # 以最大空档为接缝展开成一个单调递增的角度序列（第二块整体 +2π）
    diffs = np.diff(np.append(ang_s, ang_s[0] + 2.0 * np.pi))
    k = int(np.argmax(diffs))                        # 最大空档：ang_s[k] → ang_s[k+1]
    opening_deg = float(np.degrees(diffs[k]))
    ang_r = np.concatenate([ang_s[k + 1:], ang_s[:k + 1] + 2.0 * np.pi])
    pts_r = np.concatenate([pts_s[k + 1:], pts_s[:k + 1]])

    segments, start = [], 0
    for i in range(1, len(pts_r)):
        if np.degrees(ang_r[i] - ang_r[i - 1]) > split:
            segments.append(pts_r[start:i])
            start = i
    segments.append(pts_r[start:])
    segments = [s for s in segments if len(s) > 0]

    if opening_deg <= split:
        # 闭合环：把首尾接回去（画成一整圈，不显示开口）
        if len(segments) == 1:
            segments[0] = np.vstack([segments[0], segments[0][:1]])
        return segments, opening_deg, None
    # 有开口：开口两端 = 展开序列的首尾
    return segments, opening_deg, (pts_r[-1], pts_r[0])


def _draw_detected_object(ax, obj_pts, params, color="red", offset=(0, 0),
                             lw=1.8, annotate=True):
    """
    在 ax 上画【Detected Object】：object_points 按椭圆极角连成的实弧 + 开口标记。

    · 实弧：逐段 plot（断口处不连线）—— 图上看到的“缺口”就是算法量到的开口；
    · 开口：虚线弦 + 半透明扇形（圆心—开口两端）+ 开口角标注（度）；
      闭合环（开口 ≤ _GAP_SPLIT_DEG）不画开口标记。
    返回 opening_deg（无法判定时 None）。
    """
    segments, opening_deg, gap_ends = _detected_object_segments(obj_pts, params)
    ox, oy = offset
    for seg in segments:
        ax.plot(seg[:, 0] + ox, seg[:, 1] + oy, c=color, lw=lw, alpha=1.0,
                zorder=5, solid_capstyle="round")
    if gap_ends is None or opening_deg is None or opening_deg < _GAP_SHOW_DEG:
        return opening_deg

    axis = EC.ellipse_get_axis(params)
    if axis is None:
        return opening_deg
    cx, cy = axis[0], axis[1]
    (x1, y1), (x2, y2) = gap_ends
    ax.plot([x1 + ox, x2 + ox], [y1 + oy, y2 + oy], c=color, lw=0.8,
            ls=(0, (2, 1.5)), zorder=5)
    ax.fill([cx + ox, x1 + ox, x2 + ox], [cy + oy, y1 + oy, y2 + oy],
            color=color, alpha=0.15, lw=0, zorder=1)
    if annotate:
        ax.text(0.5 * (x1 + x2) + ox, 0.5 * (y1 + y2) + oy,
                f"{opening_deg:.0f}\u00b0", color=color, fontsize=4.5,
                ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none",
                          alpha=0.55))
    return opening_deg


def _fmt_term(value):
    """分项为 None（该 Set 没有这类对象）时显示 —。"""
    return "—" if value is None else f"{float(value):.3f}"


def _fmt_openings(openings, max_show=2):
    """
    把该 Set 内各 Ellipse / Arc 对象的开口角拼成标题里的短串。

    开口大小就是 Constraint Filtering 用的 ellipse_opening_size / arc_opening_size
    （同一个口径：object_points 在椭圆重投影角上的最大空档），所以标题里显示的
    数值 = 判定时真正量到的值，与图中标注的度数一致。
      · 没有 Ellipse / Arc 对象 → "—"；
      · 一个 → "43°"；两个以上按 "/" 连接，超过 max_show 用 "…" 省略。
    """
    if not openings:
        return "—"
    shown = [f"{o:.0f}\u00b0" for o in openings[:max_show]]
    return "/".join(shown) + ("\u2026" if len(openings) > max_show else "")


def _draw_concept_row(ax, result, mode="matching", title="", annotate_open=True):
    """
    在给定 ax 上画该样本的一个 Detected Object Set。
      result       : run_digit_recognition 的完整返回（含 prep / per_definition /
                     concept_matching；Set 本体取自 per_definition）
      mode         : "visual"   → 画【Visual Similarity 概率最大】的 Set（第一行）；
                     "matching" → 画【Concept Matching 概率 P(Set) 最大】的 Set（第二行）。
      title        : 子图标题前缀（如 "idx=123 y=4"）
      annotate_open: 是否在图上标注开口角（度）。False 时只画几何（纯可视化，无文字）。
    返回 ax。
    """
    tag = _ROW_TAG.get(mode, _ROW_TAG["matching"])
    prep = result.get("prep")
    if prep is None:
        ax.set_title(f"{title} {tag}\npreprocess failed", fontsize=6, pad=2)
        ax.axis("off")
        return ax

    img_v = prep["img"]
    x0, y0 = prep["x0"], prep["y0"]
    H_img, W_img = img_v.shape
    ax.imshow(img_v, cmap="gray")

    best = _pick_concept_set(result, mode=mode)
    if best is None:
        cm = result.get("concept_matching") or {}
        n_rule = int(cm.get("n_single_rules") or 0)
        ax.set_title(f"{title} {tag}\nno Detected Object Set\n"
                     f"rules={n_rule}", fontsize=6, pad=2)
        ax.set_xlim(-0.5, W_img - 0.5)
        ax.set_ylim(H_img - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    det_set = best["object_set"]
    object_all = []
    openings = []          # 该 Set 内所有 Ellipse / Arc 对象的开口角（度）
    for k, p in enumerate(det_set.get("per_sub") or []):
        # ★ 画的是 object_points（对象采样点），不是 inliers：
        #   object_points 是 Object 级判定的唯一度量域（位置 / 重叠 / Visual 相似度 /
        #   Constraint Filtering / CM 全部用它），覆盖数与 visual 分项必须同源；
        #   inliers 只是 RANSAC 拟合证据，用它画点会让 ink 显得比对象实际覆盖更多。
        obj_pts = np.asarray(p.get("object_points", np.zeros((0, 2))),
                             dtype=float).reshape(-1, 2)
        if len(obj_pts) == 0:
            # 未检出（object_points 为空）→ 该 object 的点与对象本体都不画。
            continue
        color = _SUB_COLORS[k % len(_SUB_COLORS)]
        ax.scatter(obj_pts[:, 0] + x0, obj_pts[:, 1] + y0, s=10, c=color,
                   alpha=1.0, zorder=4)
        # 对象本体：Line 画端点连线；Ellipse / Arc 画【Detected Object】
        #   —— object_points 按椭圆极角连成的实弧（断口处不连），并标出开口角。
        #   注意：不再画解析椭圆的整圈轮廓 —— 那会把开口“糊”掉，让人误以为
        #   算法看到的是完整椭圆（开口大小用的就是这里的 object_points）。
        if p.get("endpoints") is not None:
            xa, ya, xb, yb = p["endpoints"]
            ax.plot([xa + x0, xb + x0], [ya + y0, yb + y0],
                    c=color, lw=2.2, alpha=1.0, zorder=5)
        elif p.get("ellipse_params") is not None:
            opening = _draw_detected_object(
                ax, obj_pts, p["ellipse_params"], color=color,
                offset=(x0, y0), lw=1.8, annotate=annotate_open)
            if opening is not None:
                openings.append(opening)
        object_all.append(obj_pts)

    # 未被该 Set 覆盖的原图前景点（灰色）—— 与 visual 分项同一套点集（object_points）。
    image_pts = np.asarray(prep["pts_all"], dtype=float).reshape(-1, 2)
    if object_all:
        object_pts = np.vstack(object_all)
    else:
        object_pts = np.asarray(det_set.get("points", np.zeros((0, 2))),
                                dtype=float).reshape(-1, 2)
    covered_n = 0
    if len(object_pts) > 0 and len(image_pts) > 0:
        covered = _covered_mask(image_pts, object_pts, eps=DR.SIM_COVER_EPS)
        covered_n = int(covered.sum())
        uncov = image_pts[~covered]
        if len(uncov) > 0:
            ax.scatter(uncov[:, 0] + x0, uncov[:, 1] + y0, s=2, c="gray",
                       alpha=0.5, zorder=2)

    match = best["match"] or {}
    terms = match.get("terms") or {}
    # 标题分三行（每格只有 _CELL_IN=2.2 英寸宽，太长会压到相邻子图）：
    #   idx / 标签 / 本行按哪个指标挑
    #   本行“排序用的那个指标” + rule + rank + open=（该 Set 各 Ellipse/Arc 的开口角，
    #   —— 与 Constraint Filtering 量的 ellipse_opening_size / arc_opening_size 同口径，
    #      见 _draw_detected_object；没有这类对象时显示 —）
    #   另一个指标 + 覆盖率（vis=visual；— 表示该 Set 里没有这类对象）
    open_txt = _fmt_openings(openings)
    if mode == "visual":
        line2 = (f"Visual={best['visual_similarity']:.3f}  "
                 f"rule={best['rule_index']}  rank={best['rank']}  "
                 f"open={open_txt}")
        line3 = f"P(Set)={best['matching_probability']:.3f}  ({covered_n}/{len(image_pts)})"
    else:
        line2 = (f"P(Set)={best['matching_probability']:.3f}  "
                 f"rule={best['rule_index']}  rank={best['rank']}  "
                 f"open={open_txt}")
        line3 = (f"vis={_fmt_term(terms.get('visual'))}  "
                 f"rule={_fmt_term(best.get('rule_similarity'))}  "
                 f"arc={_fmt_term(terms.get('arc'))}  "
                 f"line={_fmt_term(terms.get('line'))}  "
                 f"({covered_n}/{len(image_pts)})")
    # 标题带宽只有 _TITLE_H_IN（0.32 英寸）：6pt、行距 1.05、pad 1.5 → 三行刚好放得下，
    # 因此两行图像之间的缝隙就是这块标题带，不再有多余空白。
    ax.set_title(f"{title} {tag}\n{line2}\n{line3}",
                 fontsize=6, pad=1.5, linespacing=1.05)
    ax.set_xlim(-0.5, W_img - 0.5)
    ax.set_ylim(H_img - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _plot_details(details, show=True, save_dir=None, max_cols=None):
    """
    按 JSON 分组，每个 JSON 画一张 "2 行 × N 列" 图（每列一个样本）：
      第一行 = 该样本 Visual Similarity 概率最大的 Detected Object Set；
      第二行 = 该样本 Concept Matching 概率 P(Set) 最大的 Detected Object Set。
    版式：每个子图 = 边长 _CELL_IN 的正方形（图像 1:1 铺满），其上方只留 _TITLE_H_IN
          的窄带给三行标题；因此两行图像之间的缝隙 = 标题带宽，不再额外留空隙。
    列数超过 max_cols 时自动分页（文件名后缀 _p2/_p3 …），避免图宽到无法渲染。
    需要绘图时才 import matplotlib（无头 / 不画图时不受影响）。
    """
    import matplotlib.pyplot as plt

    cap = int(max_cols or MAX_COLS or 12)
    groups = {}
    for d in details:
        groups.setdefault(d["json_name"], []).append(d)

    for json_name, items in groups.items():
        # 分页：每页最多 cap 个样本
        pages = [items[i:i + cap] for i in range(0, len(items), cap)]
        for page_i, page in enumerate(pages):
            n_cols = len(page)
            # 图尺寸按英寸算死：列宽 = 图像边长 + 列缝；行高 = 图像边长 + 标题带。
            fig_w = (2 * _MARGIN_IN + n_cols * _CELL_IN
                     + (n_cols - 1) * _COL_GAP_IN)
            fig_h = _HEAD_IN + 2 * (_CELL_IN + _TITLE_H_IN)
            fig = plt.figure(figsize=(fig_w, fig_h), dpi=110)
            for col, d in enumerate(page):
                sub_title = f"idx={d['id']} y={d['label']}"
                left = (_MARGIN_IN + col * (_CELL_IN + _COL_GAP_IN)) / fig_w
                # row 0（上）= max Visual；row 1（下）= max P(Set)
                for row, mode in enumerate(("visual", "matching")):
                    bottom = (fig_h - _HEAD_IN
                              - row * (_CELL_IN + _TITLE_H_IN)
                              - _CELL_IN) / fig_h
                    ax = fig.add_axes([left, bottom,
                                       _CELL_IN / fig_w, _CELL_IN / fig_h])
                    _draw_concept_row(ax, d["result"], mode=mode,
                                      title=sub_title)
            page_tag = f"  [page {page_i + 1}/{len(pages)}]" if len(pages) > 1 else ""
            # suptitle 放在顶部标题带里（y 以整幅图为基准），不再占两行之间的空间。
            fig.suptitle(f"{json_name}{page_tag}  (Detected Object Sets)"
                         f"   row 1 = max Visual Similarity"
                         f"   |   row 2 = max Matching Probability P(Set)",
                         fontsize=9, y=1.0 - 0.06 / fig_h, va="top")
            if save_dir is not None:
                out_dir = (save_dir if os.path.isabs(save_dir)
                           else os.path.join(_REPO_ROOT, save_dir))
                os.makedirs(out_dir, exist_ok=True)
                # 文件名固定为 VIC_digit.png（VIC_ 前缀用于与其他程序的输出相区别）。
                # 只有【同一次运行会产生多张图】时（多个 JSON 或分页）才加后缀区分，
                # 否则后者会覆盖前者；单 JSON / 单页（最常见的调试用法）→ 就是 VIC_digit.png。
                tag = ""
                if len(groups) > 1 or len(pages) > 1:
                    tag = f"_{os.path.splitext(json_name)[0]}"
                    if len(pages) > 1:
                        tag += f"_p{page_i + 1}"
                out_png = os.path.join(out_dir, f"VIC_digit{tag}.png")
                fig.savefig(out_png, bbox_inches="tight")
                print(f"[visualize] saved {out_png}")
            if show:
                plt.show()
            else:
                # 非交互时关闭当前图，避免多个 JSON / 多页时图越积越多
                plt.close(fig)


if __name__ == "__main__":
    # 命令行给了 JSON 就用命令行（覆盖 INPUT_JSON），否则用本文件的 INPUT_JSON。
    _cli_json = sys.argv[1:] if len(sys.argv) > 1 else None
    run(build_config(_cli_json))
