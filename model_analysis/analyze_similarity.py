# analyze_similarity.py
# VIC 分类结果的准确率 + 相似度（Visual / Rule）分析脚本【只读 Classification Results JSON】。
#
# 做四件事：
#   1) 总体准确率 / 每个 Label 的准确率 / 错误率 —— 【全部直接由结果 JSON 计算并展示】
#      （逐条比较 classification.class 的数字 与 label；不重跑分类、不临时改判）；
#   2) 分类【正确】样本：每个 Label 随机抽 8 张【单行】出图（1 行 × 8 列）；每格是【示意性】的
#      Detected Object Set（Visualize Digit 风格，取最大 P(Set) 的对象集）；
#      正确样本一定画出检测到的对象集（示意“确实匹配上了”）；单行足矣，无需重复两行；
#   3) 分类【错误】样本：每个真实 Label 抽 8 张出图，明确对比两行：
#      上行 = 真实类（正确）的 Detected Object Set，下行 = 预测类（错误）的 Detected Object Set；
#      上下顺序与报告表格“对 / 错”的左右顺序一致，便于对照；
#   4) 汇总 Visual / Rule 相似度统计。
#
# ★ 图的每格“画的是第几条规则”（该类 JSON 的 single rule 下标，0 起）不在图里写字，
#   而是作为报告的 `规则` 行（错误样本为 `规则（对 / 错）`）与相似度一起写进文字表格。
# ★ 同一份数据同时产出中文 / 英文两份报告（结构完全一致，文案集中在 REPORT_TEXT，
#   build_markdown(..., lang="cn"|"en") 只负责填数）。
#
# 说明：
#   · 相似度口径直接取自结果文件（vic_main 写出的 predictions 字段）：
#       total_similarity  = α·Visual + (1-α)·Rule（α = CM_ALPHA = 0.8）
#       visual_similarity = 形状 / 像素层面的视觉相似度
#       rule_similarity   = 规则（约束项）相似度；真类未被检出时可能为 null（记作 "-"）
#   · 准确率 / 错误率【只从结果 JSON 来】，不重跑分类、不临时改判。
#   · 结果 JSON 没有保存检测几何（只存三项相似度），因此图是【示意性】的算法检测图：
#     对被抽到的图片按对应 Digit JSON 重跑 recognition，并挑选与 JSON 记录分数最接近的
#     RANSAC 结果绘图（复用 visualise_digit._draw_concept_row，Visualize Digit 风格）。
#     ★ 正确样本保证画出 Detected Object Set（不会出现“正确却没检出”），单行展示；
#       错误样本 上行=真实类(正确) / 下行=预测类(错误)，与报告表格“对 / 错”顺序对齐。
#   · 图内文字用中文（运行时自动挑选系统里的中文字体，如 PingFang / Hiragino / STHeiti）。
#
# 输出（默认，以仓库根目录为工作目录；两套知识库各一个实验目录，互不覆盖）：
#   · <OUT_DIR>/VIC_similarity_report_CN.md                    中文 Markdown 报告
#   · <OUT_DIR>/VIC_similarity_report_EN.md                    英文 Markdown 报告（同一份数据）
#   · <OUT_DIR>/images/VIC_similarity_correct_digit_{0..9}.png 每个 Label 正确样本的算法检测图
#   · <OUT_DIR>/images/VIC_similarity_errors_digit_{0..9}.png  每个 Label 错误样本的算法检测图
#   · <OUT_DIR>/images/VIC_similarity_stats.png                Visual / Rule 相似度统计图
#   · tmp/VIC_similarity_analysis.json                         机器可读摘要（中间产物）
#   OUT_DIR 默认 docs/experiments_combined（combined 知识库的那次实验）；
#   standard 知识库的产物在 docs/experiments_standard/。
#
# 用法（以仓库根目录为工作目录）：
#   python model_analysis/analyze_similarity.py
#   python model_analysis/analyze_similarity.py <ResultsJSON> [mnist.npz] [out_dir] [compareJSON]
#   例：python model_analysis/analyze_similarity.py \
#         tmp/VIC_classification_results.json large_files/mnist.npz docs/experiments_combined
#   compareJSON（可选，默认 tmp/VIC_classification_results.standard.json）存在时，
#   报告末尾会多出一节“与对照知识库实验的比较”（逐 Label 准确率 + 错因构成对比）。
# ================================================================

import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Total（ts）= α·vs + (1−α)·rs 里的 α：直接取实现里的超参，避免报告与代码不一致。
try:
    from image_recognition.concept_matching import CM_ALPHA as ALPHA
except Exception:  # pragma: no cover - 只读脚本，导入失败时退回默认值
    ALPHA = 0.8


def _setup_cjk_font():
    """挑选系统里可用的中文字体，让图内文字正常显示中文。"""
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ("PingFang HK", "PingFang SC", "Hiragino Sans GB",
                 "Heiti SC", "STHeiti", "Songti SC", "Arial Unicode MS",
                 "Heiti TC", "Kai", "Kaiti SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


CJK_FONT = _setup_cjk_font()

# 项目根目录（相对路径按它解析）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ================================================================
# ==================  可手动修改的参数  =========================
# ================================================================
INPUT_JSON = "tmp/VIC_classification_results.json"   # 只读
MNIST_NPZ = "large_files/mnist.npz"                  # 按 id 取原图
# 可选对照组：同一分析流程、同一份 MNIST，只换知识库（默认取 standard 那次的结果）。
# 存在时会在报告末尾追加“与对照知识库实验的比较”一节；不存在则跳过。
COMPARE_JSON = "tmp/VIC_classification_results.standard.json"
# 输出目录：Markdown 报告 + images/ 子目录（standard / combined 各一个实验目录，互不覆盖；
# 命令行第 3 个参数可覆盖）。
OUT_DIR = "docs/experiments_combined"
OUT_IMG_DIR = OUT_DIR + "/images"
OUT_STATS_PNG = OUT_IMG_DIR + "/VIC_similarity_stats.png"       # Visual / Rule 相似度统计
OUT_MD = OUT_DIR + "/VIC_similarity_report_CN.md"               # 中文 Markdown 报告
OUT_EN_MD = OUT_DIR + "/VIC_similarity_report_EN.md"            # 英文 Markdown 报告（同一份数据）
OUT_JSON = "tmp/VIC_similarity_analysis.json"        # 机器可读摘要（中间产物，留在 tmp）


def configure_outputs(out_dir):
    """把报告 / 图片输出重定向到某个实验目录（<out_dir>/ + <out_dir>/images/）。"""
    global OUT_DIR, OUT_IMG_DIR, OUT_STATS_PNG, OUT_MD, OUT_EN_MD
    OUT_DIR = out_dir
    OUT_IMG_DIR = OUT_DIR + "/images"
    OUT_STATS_PNG = OUT_IMG_DIR + "/VIC_similarity_stats.png"
    OUT_MD = OUT_DIR + "/VIC_similarity_report_CN.md"
    OUT_EN_MD = OUT_DIR + "/VIC_similarity_report_EN.md"


def correct_png(L):
    """某个 Label 的正确样本单行图（1 行 × N_SAMPLES）。"""
    return f"{OUT_IMG_DIR}/VIC_similarity_correct_digit_{L}.png"


def error_png(L):
    """某个 Label 的错误样本对照图（2 行 × N_SAMPLES：上=真实类/对，下=预测类/错）。"""
    return f"{OUT_IMG_DIR}/VIC_similarity_errors_digit_{L}.png"

N_LABELS = 10          # MNIST 数字类别数
N_SAMPLES = 8          # 每个 Label 抽多少张（= 每行图片数）
SEED = 20261204        # 抽样随机种子（固定 → 结果可复现）
SAVE_DPI = 130


# ================================================================
# ==================  工具函数  =================================
# ================================================================
def _resolve(path):
    """相对路径按项目根解析；绝对路径直接返回。"""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(_ROOT, path))


def digit_of(cls):
    """"digit_7_standard" / "digit_7_combined" / "7" -> 7；找不到数字 -> None。"""
    m = re.search(r"\d+", str(cls or ""))
    return int(m.group()) if m else None


def _num(value, default=0.0):
    """转 float；None / 非数值 / NaN 时返回 default。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _opt_num(value):
    """转 float；None / 非数值 / NaN 时返回 None（用于 rule_similarity 可能为 null）。"""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _fmt_opt(value, nd=2):
    """把可能为 None 的相似度格式化成定长字符串（None -> "-"）。"""
    return "-" if value is None else f"{float(value):.{nd}f}"


def load_records(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Classification Results JSON 应为 list: {path}")
    return data


def load_mnist_images(npz_path):
    """读取 MNIST Test 图像（本脚本只需要 x_test，按 id 取原图）。"""
    path = _resolve(npz_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"MNIST 文件不存在: {path}")
    data = np.load(path)
    try:
        return data["x_test"]
    finally:
        data.close()


# ================================================================
# ==================  规整每条记录  =============================
# ================================================================
def build_rows(records):
    """把每条记录规整成作图 / 统计需要的标量行。"""
    rows = []
    for rec in records:
        if rec.get("label") is None:
            continue
        label = int(rec["label"])
        pred = digit_of((rec.get("classification") or {}).get("class"))

        preds = {}
        cls_by_digit = {}
        for p in rec.get("predictions") or []:
            dg = digit_of(p.get("class"))
            if dg is None:
                continue
            cls_by_digit[dg] = p.get("class")
            preds[dg] = {
                "total": _num(p.get("total_similarity")),
                "visual": _num(p.get("visual_similarity")),
                "rule": _opt_num(p.get("rule_similarity")),
            }

        pp = preds.get(pred)
        tp = preds.get(label)
        # “第二名”：排除预测类后 total 最高的类别（正确样本里用于对比获胜机制）。
        others = [(dg, v) for dg, v in preds.items() if dg != pred]
        others.sort(key=lambda kv: (-kv[1]["total"], kv[0]))
        runner = others[0] if others else (None, None)

        # 错分原因（机器判据，仅错误样本有意义）：
        #   own-rule-no-detection: 真实类未被检出（真实类 Visual≈0）
        #   rule-term-flip:        真实类视觉更高，但被 Rule 项反超
        #   visual-also-wrong:     视觉层面错误类的相似度就已经更高
        correct = (pred == label)
        if correct or pred is None:
            cause = None
        else:
            tv = _num((tp or {}).get("visual"))
            pv = _num((pp or {}).get("visual"))
            if tp is None or tv <= 0.0:
                cause = "own-rule-no-detection"
            elif tv > pv:
                cause = "rule-term-flip"
            else:
                cause = "visual-also-wrong"

        rows.append({
            "id": rec.get("id"),
            "label": label,
            "pred": pred,
            "pred_class": cls_by_digit.get(pred),
            "pred_prob": _num((rec.get("classification") or {}).get("probability")),
            "correct": correct,
            "cause": cause,
            "pred_total": _num((pp or {}).get("total")),
            "pred_visual": _num((pp or {}).get("visual")),
            "pred_rule": _opt_num((pp or {}).get("rule")),
            "true_total": _num((tp or {}).get("total")),
            "true_visual": _num((tp or {}).get("visual")),
            "true_rule": _opt_num((tp or {}).get("rule")),
            "runner_digit": runner[0],
            "runner_total": _num((runner[1] or {}).get("total")),
            "runner_visual": _num((runner[1] or {}).get("visual")),
            "runner_rule": _opt_num((runner[1] or {}).get("rule")),
        })
    return rows


# ================================================================
# ==================  准确率统计  ===============================
# ================================================================
def analyze_accuracy(rows):
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    per_label = {}
    for L in range(N_LABELS):
        rs = [r for r in rows if r["label"] == L]
        c = sum(1 for r in rs if r["correct"])
        per_label[L] = {
            "total": len(rs),
            "correct": c,
            "error": len(rs) - c,
            "accuracy": (c / len(rs)) if rs else 0.0,
        }
    return {
        "total": n,
        "correct": correct,
        "error": n - correct,
        "accuracy": (correct / n) if n else 0.0,
        "per_label": per_label,
    }


def _cause_counts(rows):
    """错因分布（只统计错误样本；口径见 CAUSE_CN）。"""
    cnt = {"own-rule-no-detection": 0, "rule-term-flip": 0, "visual-also-wrong": 0}
    for r in rows:
        if not r["correct"] and r.get("cause") in cnt:
            cnt[r["cause"]] += 1
    return cnt


def _acc_by_label(rows):
    """每个 Label 的 (正确数, 总数)。"""
    out = {}
    for L in range(N_LABELS):
        rs = [r for r in rows if r["label"] == L]
        out[L] = (sum(1 for r in rs if r["correct"]), len(rs))
    return out


# ================================================================
# ==================  相似度统计  ===============================
# ================================================================
def _stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
    }


def similarity_stats(rows):
    correct = [r for r in rows if r["correct"]]
    error = [r for r in rows if not r["correct"]]
    out = {
        "correct_pred_visual": _stat([r["pred_visual"] for r in correct]),
        "error_pred_visual": _stat([r["pred_visual"] for r in error]),
        "correct_pred_rule": _stat([r["pred_rule"] for r in correct]),
        "error_pred_rule": _stat([r["pred_rule"] for r in error]),
        "per_label": {},
    }
    # Rule 项饱和比例：预测类 rule >= 0.99 的占比（规则几乎满分 = 区分度低）。
    rules_all = [r["pred_rule"] for r in rows if r["pred_rule"] is not None]
    out["pred_rule_saturated_frac"] = (
        float(np.mean([v >= 0.99 for v in rules_all])) if rules_all else 0.0)
    for L in range(N_LABELS):
        rs = [r for r in rows if r["label"] == L]
        out["per_label"][L] = {
            "true_visual": _stat([r["true_visual"] for r in rs]),
            "true_rule": _stat([r["true_rule"] for r in rs]),
            "pred_visual": _stat([r["pred_visual"] for r in rs]),
            "pred_rule": _stat([r["pred_rule"] for r in rs]),
        }
    return out


# ================================================================
# ==================  抽样  =====================================
# ================================================================
def sample_groups(rows, want_correct):
    """每个 Label 随机抽 N_SAMPLES 张（按 (label, correct) 分组）。"""
    rng = np.random.default_rng(SEED)
    groups = {}
    for L in range(N_LABELS):
        cand = [r for r in rows if r["label"] == L and r["correct"] == want_correct]
        if want_correct:
            # 排除“全 0 并列、碰巧等于真类”的伪正确样本：它们本就没有检出，
            # 放进“正确样本检测图”会自相矛盾（这类样本在 JSON 里 probability = 0）。
            cand = [r for r in cand if r.get("pred_prob", 0.0) > 0.0]
        if len(cand) > N_SAMPLES:
            idx = np.sort(rng.choice(len(cand), size=N_SAMPLES, replace=False))
            picks = [cand[int(k)] for k in idx]
        else:
            picks = list(cand)
        groups[L] = picks
    return groups


# ================================================================
# ======================  错因分类（错误样本）  ==================
# ================================================================
CAUSE_CN = {
    "own-rule-no-detection": ("真实类未检出", "V≈0，规则无形状集"),
    "rule-term-flip":        ("规则项翻盘", "真类视觉更高却被反超"),
    "visual-also-wrong":     ("视觉已判错", "错误类视觉更高"),
}


def _variant_of(cls_name):
    """从类别名（如 digit_7_standard）取知识库变体后缀（standard / combined）。"""
    parts = (cls_name or "").split("_")
    return parts[-1] if len(parts) >= 3 else "standard"


def _class_to_json(cls_name):
    """类别名 -> Digit JSON 相对路径（在 complex_concepts_<变体>/ 下找，退回到其它变体）。"""
    for variant in (_variant_of(cls_name), "standard", "combined"):
        rel = f"knowledge_base/complex_concepts_{variant}/{cls_name}.json"
        if os.path.isfile(_resolve(rel)):
            return rel
    raise FileNotFoundError(f"找不到类别 {cls_name} 对应的 Digit JSON")


def _true_class_name(r):
    """真实类别的 JSON 类别名（与预测类同一知识库变体，只换数字）。"""
    return f"digit_{r['label']}_{_variant_of(r.get('pred_class'))}"


_SEEDS_BASE = 8       # 常规先试多少个 RANSAC 种子
_SEEDS_MAX = 320      # “JSON 记录该类别有检出、但基础种子没复现”时最多再试到多少个


def _seed_candidates(idx, cls_name, n):
    """按 (图片 id, 类别) 派生 n 个确定性的 RANSAC 种子（同一输入可复现）。"""
    m = re.search(r"\d+", cls_name or "")
    c = int(m.group()) if m else 0
    base = (int(SEED) * 1_000_003 + int(idx) * 1013 + c * 7919) & 0xFFFFFFFF
    for k in range(int(n)):
        yield (base + k * 2654435761) & 0xFFFFFFFF


def _run_detection(idx, cls_name, seed, x_test, node_cache, run_cache, basic_props):
    """
    对单张图按指定类别 JSON 跑一次识别（带缓存）。
    返回 (result, matchP, set_visual, has_set)：
      matchP    = result['matching_probability']（= 最大 P(Set)，与 JSON total_similarity 同源）；
      set_visual= 被选中 Set 的 Visual 项；
      has_set   = 是否至少有一个 Detected Object Set。
    """
    if not cls_name:
        return None, 0.0, 0.0, False
    key = (int(idx), cls_name, int(seed))
    if key in run_cache:
        return run_cache[key]
    import image_recognition.vic_main as VM
    from image_recognition import multi_rule_detection as DR
    from model_analysis import visualise_digit as VD
    json_rel = _class_to_json(cls_name)
    if json_rel not in node_cache:
        node_cache[json_rel] = VM.load_digit_node(_resolve(json_rel))
    np.random.seed(int(seed))
    res = DR.multi_rule_detection_function(
        x_test[int(idx)], digit_node=node_cache[json_rel],
        basic_props=basic_props)
    mp = float(res.get("matching_probability", 0.0) or 0.0)
    pick = VD._pick_concept_set(res, mode="matching")
    vis = float(pick["visual_similarity"]) if pick is not None else 0.0
    out = (res, mp, vis, pick is not None)
    run_cache[key] = out
    return out


def _best_run(idx, cls_name, target_total, target_visual, x_test,
              node_cache, run_cache, basic_props):
    """
    为【示意性】检测图挑选一次 RANSAC 结果：

      · target_total > 0（JSON 记录该类别确实匹配上了 / 期望能画出对象集）：
        先试 _SEEDS_BASE 个种子；若一个 Set 都没有，继续加种子直到出现 Set
        （最多 _SEEDS_MAX）——保证“正确样本 / 被匹配的类别”一定能画出 Detected Object Set；
        在有 Set 的结果里，选 (matchP, visual) 最接近 JSON 记录分数的那个（示意数值也一致）。
      · target_total ≈ 0（JSON 记录该类别未检出）：
        只试 _SEEDS_BASE 个，取 matchP 最小（通常没有 Set）的那次 —— 用来示意“未检出”。

    返回该次的完整 result（可能没有 Set；调用方 _draw_concept_row 会显示 no Detected Object Set）。
    """
    tgt_t = float(target_total or 0.0)
    tgt_v = float(target_visual or 0.0)
    want_detection = tgt_t > 1e-9
    max_n = _SEEDS_MAX if want_detection else _SEEDS_BASE

    best_good = None      # (dist, res)
    best_any = None       # (mp, res)
    for k, seed in enumerate(_seed_candidates(idx, cls_name, max_n)):
        res, mp, vis, has_set = _run_detection(
            idx, cls_name, seed, x_test, node_cache, run_cache, basic_props)
        if res is None:
            break
        if has_set:
            dist = abs(mp - tgt_t) + abs(vis - tgt_v)
            if best_good is None or dist < best_good[0]:
                best_good = (dist, res)
        else:
            if best_any is None or mp < best_any[0]:
                best_any = (mp, res)
        # 基础种子试完后：已有可选 Set（或本就不期望检出）就停；否则继续加种子复现检出。
        if (k + 1) >= _SEEDS_BASE and (best_good is not None or not want_detection):
            break

    if best_good is not None:
        return best_good[1]
    if best_any is not None:
        return best_any[1]
    res, _, _, _ = _run_detection(
        idx, cls_name, next(_seed_candidates(idx, cls_name, 1)),
        x_test, node_cache, run_cache, basic_props)
    return res


# ================================================================
# ==================  作图：正确 / 错误样本网格  =================
# ================================================================
def _save_fig(fig, path):
    os.makedirs(os.path.dirname(_resolve(path)), exist_ok=True)
    fig.savefig(_resolve(path), dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[similarity] 图已保存: {_resolve(path)}")


def _rule_index(res):
    """
    该次检测里**被画出来的那个 Set** 属于哪条 single rule（= JSON 里 multi-rule / definition
    的下标，0 起）。

    取法与绘图完全一致：`_pick_concept_set(res, mode="matching")`（P(Set) 最大的 Set），
    所以这个编号就是“图片该格里实际画的是第几条规则”。没有 Detected Object Set 时返回 None
    （报告表格里记作 `-`）。
    """
    from model_analysis import visualise_digit as VD
    pick = VD._pick_concept_set(res, mode="matching") if res is not None else None
    if pick is None:
        return None
    try:
        return int(pick.get("rule_index"))
    except (TypeError, ValueError):
        return None


def _render_detection_grid(groups, x_test, summary, rows, is_error,
                           rules=None, labels=None):
    """
    每个 Label 一张图。**PNG 里只有“可视化效果”本身**（Detected Object Set：椭圆 / 弧 /
    线对象、对象采样点；复用 model_analysis/visualise_digit.py 的 `_draw_concept_row`），
    **不叠加任何文字**（无标题、无行标签、无相似度数字）——图片与文字彻底分开，
    所有检测指标、该格画的是哪条规则、以及 Total / Visual / Rule 相似度都改到 Markdown
    报告里以文字表格呈现。

    行数：
      · 正确样本：仅【1 行】= 最大 P(Set) 的 Set（预测 = 真实，必定能画出对象集）。
      · 错误样本：2 行 —— 上 = 真实类（正确）；下 = 预测类（错误）。
        （上下顺序与报告表格“对 / 错”的左右顺序对齐：先把正确类放上面做基准。）
    用 JSON 记录的 (total, visual) 作为目标，挑最接近的 RANSAC 结果（示意数值对齐 JSON）。

    参数：
      rules  : 可选 dict；给了就顺手把“该格画的是哪条规则”写进去，键与值见下，
               供 build_markdown 在表格里输出 `规则` 行（图里不写任何文字）：
                 · 正确样本：rules[(label, idx)] = {"rule": int | None}
                 · 错误样本：rules[(label, idx)] = {"true_rule": int | None,
                                                   "pred_rule": int | None}
      labels : 可选可迭代对象；只画这些 Label（并行出图时每个进程画一部分），
               None = 全部 N_LABELS 个 Label。
    返回 {label: 图片路径}。
    """
    import image_recognition.vic_main as VM
    from model_analysis import visualise_digit as VD

    basic_props = VM.load_basic_props()
    node_cache, run_cache = {}, {}
    by_id = {int(r["id"]): r for r in rows if r.get("id") is not None}

    cell, gap, margin = 2.0, 0.06, 0.05   # 每格边长 / 格间距 / 四周边距（英寸）

    out = {}
    label_list = list(range(N_LABELS)) if labels is None else [int(x) for x in labels]

    for L in label_list:
        picks = groups.get(L) or []
        if not picks:
            continue
        n = len(picks)
        n_rows = 2 if is_error else 1
        fig_w = 2 * margin + n * cell + (n - 1) * gap
        fig_h = 2 * margin + n_rows * cell + (n_rows - 1) * gap
        fig = plt.figure(figsize=(fig_w, fig_h))

        for col, r in enumerate(picks):
            idx = int(r["id"])
            row = by_id.get(idx, r)
            if is_error:
                pred_cls = r.get("pred_class")
                true_cls = _true_class_name(r)
                pred_res = _best_run(idx, pred_cls, row.get("pred_total", 0.0),
                                     row.get("pred_visual", 0.0), x_test,
                                     node_cache, run_cache, basic_props)
                true_res = _best_run(idx, true_cls, row.get("true_total", 0.0),
                                     row.get("true_visual", 0.0), x_test,
                                     node_cache, run_cache, basic_props)
                specs = [true_res, pred_res]   # 上 = 真实类（正确）；下 = 预测类（错误）
            else:
                cls = r.get("pred_class")
                res = _best_run(idx, cls, row.get("pred_total", 0.0),
                                row.get("pred_visual", 0.0), x_test,
                                node_cache, run_cache, basic_props)
                specs = [res]
            # 该格“画的是第几条规则”（图里不写文字，编号交给报告表格的 `规则` 行）
            if rules is not None:
                if is_error:
                    rules[(L, idx)] = {
                        "true_rule": _rule_index(specs[0]),
                        "pred_rule": _rule_index(specs[1]),
                    }
                else:
                    rules[(L, idx)] = {"rule": _rule_index(specs[0])}
            left = (margin + col * (cell + gap)) / fig_w
            for row_i, res in enumerate(specs):
                top_y = fig_h - margin - row_i * (cell + gap)
                bottom = (top_y - cell) / fig_h
                ax = fig.add_axes([left, bottom, cell / fig_w, cell / fig_h])
                if res is None:
                    ax.axis("off")
                else:
                    # 只画可视化本身；把 _draw_concept_row 默认画在图上的标题清掉，
                    # 保证 PNG 里**没有任何文字**（相似度改在 Markdown 报告里以文字表格呈现）。
                    VD._draw_concept_row(ax, res, mode="matching",
                                         annotate_open=False)
                    ax.set_title("")

        path = error_png(L) if is_error else correct_png(L)
        _save_fig(fig, path)
        out[L] = path
    return out


# ================================================================
# ==================  作图：Visual / Rule 相似度统计  ===========
# ================================================================
def plot_similarity_stats(rows, sim_stats, path):
    correct = [r for r in rows if r["correct"]]
    error = [r for r in rows if not r["correct"]]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    bins = np.linspace(0.0, 1.0, 21)

    # A) 预测类 Visual 相似度分布（正确 vs 错误）
    ax = axes[0, 0]
    vc = [r["pred_visual"] for r in correct]
    ve = [r["pred_visual"] for r in error]
    ax.hist(vc, bins=bins, alpha=0.60, density=True, color="#2e7d32",
            label=f"correct (n={len(vc)})")
    ax.hist(ve, bins=bins, alpha=0.50, density=True, color="#c62828",
            label=f"error (n={len(ve)})")
    ax.set_title("Predicted-class Visual similarity distribution")
    ax.set_xlabel("visual similarity")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    # B) 预测类 Rule 相似度分布（正确 vs 错误；rule 为 null 的样本剔除）
    ax = axes[0, 1]
    rc = [r["pred_rule"] for r in correct if r["pred_rule"] is not None]
    re_ = [r["pred_rule"] for r in error if r["pred_rule"] is not None]
    ax.hist(rc, bins=bins, alpha=0.60, density=True, color="#2e7d32",
            label=f"correct (n={len(rc)})")
    ax.hist(re_, bins=bins, alpha=0.50, density=True, color="#c62828",
            label=f"error (n={len(re_)})")
    ax.set_title("Predicted-class Rule similarity distribution")
    ax.set_xlabel("rule similarity")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    labels = list(range(N_LABELS))
    x = np.arange(N_LABELS)
    w = 0.38

    def _means(key):
        return [sim_stats["per_label"][L][key].get("mean", 0.0) for L in labels]

    # C) 每个 Label 的 Visual 相似度：真实类 vs 预测类 均值
    ax = axes[1, 0]
    ax.bar(x - w / 2, _means("true_visual"), w, color="#1565c0", label="true class")
    ax.bar(x + w / 2, _means("pred_visual"), w, color="#ef6c00", label="predicted class")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("true label")
    ax.set_ylabel("mean visual similarity")
    ax.set_title("Per-label mean Visual similarity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 1.0)

    # D) 每个 Label 的 Rule 相似度：真实类 vs 预测类 均值
    ax = axes[1, 1]
    ax.bar(x - w / 2, _means("true_rule"), w, color="#1565c0", label="true class")
    ax.bar(x + w / 2, _means("pred_rule"), w, color="#ef6c00", label="predicted class")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("true label")
    ax.set_ylabel("mean rule similarity")
    ax.set_title("Per-label mean Rule similarity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 1.0)

    fig.suptitle("VIC visual / rule similarity analysis (correct vs error)", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    _save_fig(fig, path)


# ================================================================
# ==================  终端报告  =================================
# ================================================================
def _stat_line(name, d):
    if not d or d.get("n", 0) == 0:
        return f"  {name:<22} n=0"
    return (f"  {name:<22} n={d['n']:<5d} mean={d['mean']:.3f} "
            f"median={d['median']:.3f} p10={d['p10']:.3f} p90={d['p90']:.3f}")


def print_report(summary, sim_stats):
    print("=" * 66)
    print("VIC 分类结果：准确率 + Visual / Rule 相似度分析")
    print("=" * 66)
    print(f"样本总数      : {summary['total']}")
    print(f"分类正确      : {summary['correct']}")
    print(f"分类错误      : {summary['error']}")
    print(f"总体准确率    : {summary['accuracy'] * 100:.2f}%")
    print("-" * 66)
    print("每个 Label 的准确率：")
    for L in range(N_LABELS):
        info = summary["per_label"][L]
        print(f"  digit {L}: {info['accuracy'] * 100:6.2f}%  "
              f"({info['correct']:4d}/{info['total']:4d})  错误 {info['error']:4d}")
    print("-" * 66)
    print("Visual / Rule Similarity 汇总（预测类）：")
    print(_stat_line("correct · visual", sim_stats["correct_pred_visual"]))
    print(_stat_line("error   · visual", sim_stats["error_pred_visual"]))
    print(_stat_line("correct · rule", sim_stats["correct_pred_rule"]))
    print(_stat_line("error   · rule", sim_stats["error_pred_rule"]))
    print("=" * 66)


# ================================================================
# ==========  报告文案（中文 / 英文，共用同一套结构）  =============
# ================================================================
# 报告里所有“静态文字”都集中在这里：表格列名、小节标题、解释段落。含 {xxx} 占位符的
# 字符串由 build_markdown() 用 .format(...) 填数据；其余原样输出。
# 新增语言 = 往 REPORT_TEXT 里加一个 key（键必须与 "cn" 完全一致，值可少可多）。

CAUSE_TEXT = {
    "cn": CAUSE_CN,
    "en": {
        "own-rule-no-detection": ("true class not detected", "V≈0, no shape set"),
        "rule-term-flip":        ("rule flip", "true-class visual higher but overtaken"),
        "visual-also-wrong":     ("visual already wrong", "wrong-class visual higher"),
    },
}

REPORT_TEXT = {"cn": {}, "en": {}}

# ---------------------------------------------------------------- 中文
REPORT_TEXT["cn"].update({
    # ---- 表格列名（每张图的文字表格）----
    "table.metric": "指标",
    "table.col": "格 {i}",
    "table.idx": "idx",
    "table.class": "类别",
    "table.rule": "规则",
    "table.total": "Total",
    "table.visual": "Visual",
    "table.rule_sim": "Rule",
    "table.true_pred": "真实类(对) / 预测类(错)",
    "table.rule_pair": "规则（对 / 错）",
    "table.total_pair": "Total（对 / 错）",
    "table.visual_pair": "Visual（对 / 错）",
    "table.rule_sim_pair": "Rule（对 / 错）",
    "table.empty_correct": "（本类无正确样本抽样）",
    "table.empty_error": "（本类无错分样本抽样）",

    # ---- 错因文字 ----
    "cause.sep": "；",
    "cause.none": "（该类暂无错分样本）",

    # ---- §4 正确样本：每 Label 的标题 / 图注 ----
    "sec4.h3": "### digit {L}（准确率 {acc}%）",
    "sec4.alt": "![digit {L} 正确样本](images/{fname})",
    "sec4.caption": (
        "上图各格（单行 = 最大 P(Set) 的检测结果）对应样本的相似度（数值直读 JSON）。\n"
        "**表格列 = 图片里的格（格 1 … 格 N，从左到右），行 = 指标**；\n"
        "`规则` 行 = 该格实际画出的 Detected Object Set 所属 single rule 的编号\n"
        "（= 该类 JSON 里 multi-rule 的下标，**从 0 起**；`-` = 该次检测没有 Set）；\n"
        "Similarity 三行 `Total / Visual / Rule` 均直读 JSON（不是重算），\n"
        "满足 `Total = α·Visual + (1−α)·Rule`（α = {alpha}），`Rule` 为 `null` 时记作 `-`："
    ),
    "sec4.mean_visual": "- 正确样本平均视觉相似度：{v}",
    "sec4.mean_rule": "- 正确样本平均规则相似度：{v}",

    # ---- §5 错误样本：每 Label 的标题 / 图注 ----
    "sec5.h3": "### 真实 digit {L}（准确率 {acc}%）",
    "sec5.alt": "![digit {L} 错误样本](images/{fname})",
    "sec5.caption": (
        "上图各格（上=真实类/正确、下=预测类/错误）对应样本的相似度（数值直读 JSON）。\n"
        "**表格列 = 图片里的格（格 1 … 格 N，从左到右），行 = 指标**；"
        "每格写成 **`真实类（对） / 预测类（错）`** 的形式（斜杠分隔，左=对、右=错），"
        "`规则（对 / 错）` 行 = 该格上排（真实类）/ 下排（预测类）实际画出的 Set "
        "各自所属 single rule 的编号（= 对应 JSON 里 multi-rule 的下标，**从 0 起**；"
        "`-` = 没有 Set）；"
        "`Total / Visual / Rule` 三行同理（均直读 JSON，"
        "满足 `Total = α·Visual + (1−α)·Rule`，α = {alpha}；"
        "`Rule` 为 `null` 时该侧记作 `-`）："
    ),
    "sec5.cause_line": "- 本类抽样错因分布：{causes}",

    # ---- §3 / §7 表头与 §3 读法 ----
    "acc.head": "| Label | 正确 | 总数 | 错误 | 准确率 |",
    "sim.head": ("| Label | 准确率 | Visual(真实类) | Visual(预测类) | "
                 "Rule(真实类) | Rule(预测类) |"),
    "sim_overview.head": ("| 组别 | Visual 均值 | Visual 中位数 | "
                          "Rule 均值 | Rule 中位数 |\n|:---:|---:|---:|---:|---:|"),
    "sim_overview.row": "| {name} ({n}) | {vmean} | {vmed} | {rmean} | {rmed} |",
    "group.correct": "正确",
    "group.error": "错误",

    # ---- §9 对照实验 ----
    "sec9.title": "## 9. 与对照知识库实验的比较",
    "sec9.note": (
        "> 对照数据：`{c_path}`（知识库变体 `{c_variant}`）。同一份 MNIST 测试集、"
        "同一套分析口径，\n"
        "> **唯一差别是知识库定义**，因此差值可直接读作“这套知识库带来的收益 / 代价”。\n"
        "{cross_note}"
    ),
    "sec9.h31": "### 9.1 逐 Label 准确率",
    "sec9.acc_head": "| Label | 本实验准确率 | 对照实验准确率 | 差值（百分点） |\n"
                     "|:---:|---:|---:|---:|",
    "sec9.acc_total": "| **合计** | **{a1}%（{c1}/{t1}）** | **{a2}%（{c2}/{t2}）** "
                      "| **{d}** |",
    "sec9.h32": "### 9.2 错分原因构成（占各自错误总数的比例）",
    "sec9.cause_head": "| 错因 | 本实验 | 对照实验 |\n|:---:|---:|---:|",
    "sec9.cause_row": "| {name} | {n1}（{p1}%） | {n2}（{p2}%） |",
    "sec9.scope": (
        "> 口径：真实类未检出 = 真实类 Visual≈0（规则没产出形状集）；"
        "规则项翻盘 = 真实类视觉更高\n"
        "> 但被 Rule 项反超；视觉已判错 = 错误类视觉本来就更高。"
    ),
    "sec9.h33": "### 9.3 解读",
    "sec9.b1": (
        "- 提升最大的是 **digit {gain_L}（{gain_d} 个百分点）**，下降最大的是\n"
        "  **digit {loss_L}（{loss_d} 个百分点）**。由于知识库是唯一变量，这两项分别对应\n"
        "  “新增定义救回了多少本类样本”与“新增定义抢走了多少别类样本”。"
    ),
    "sec9.b2": (
        "- 与对照实验相比，错分里 **真实类未检出** 的占比由\n"
        "  {p_own_cmp}% 变为 {p_own}%，\n"
        "  **视觉已判错** 由 {p_vis_cmp}% 变为\n"
        "  {p_vis}%、**规则项翻盘** 由\n"
        "  {p_flip_cmp}% 变为 {p_flip}%——\n"
        "  瓶颈正从“规则检不出”转向“检出了但竞争不过别的类”。"
    ),
    "sec9.b3": (
        "- 准确率仍低于 75% 的类别：{low_list}，\n"
        "  这是下一轮知识库 / 检测改进的重点。"
    ),
    "low75.item": "digit {L}（{acc}%）",
    "low75.sep": "、",
    "low75.none": "无",

    # ---- “伪正确”样本注记 ----
    "sec4.pseudo_some": (
        "> 注：全 0 并列、碰巧等于真类的 {n} 个“伪正确”样本"
        "（JSON `probability = 0`）已从本图抽样中剔除，\n"
        "> 它们不是真正被检出，若放进“正确样本检测图”会自相矛盾。"
    ),
    "sec4.pseudo_none": ("> 注：本次运行没有全 0 并列的“伪正确”样本"
                         "（即不存在 `probability = 0` 却被判对的情况）。"),

    # ---- 报告正文（§1–§8；§9 由 compare_section 插入）----
    "doc": """# VIC 分类结果分析：准确率 + Visual / Rule 相似度

> 数据来源：`{results}`（MNIST 测试集，共 {n_total} 张；知识库变体：`{variant}`）
> 分析脚本：`model_analysis/analyze_similarity.py`
> 图片目录：`{img_dir}/`

## 1. 总体准确率（直读结果 JSON）

> 以下**所有准确率 / 错误率全部由 `{results}` 直读计算**：
> 逐条比较 `classification.class` 的数字与 `label`，不重跑分类、不临时改判。

- 样本总数：**{n_total}**
- 分类正确：**{n_correct}**
- 分类错误：**{n_error}**
- **总体准确率：{acc}%**

## 2. 每个 Label 的准确率

{acc_table}

## 3. Visual / Rule Similarity 总览（预测类）

口径说明：**`Total = α·Visual + (1−α)·Rule`**（α = {alpha}）。当真实类未被检出时 `Rule` 为
`null`，统计时将其剔除（因此 Rule 的样本数可能略少于 Visual）。

{sim_overview_table}

**解读**

- 正确样本的预测类 **Visual 均值（{cv_mean}）明显高于错误样本（{ev_mean}）**，
  说明视觉相似度是区分正确 / 错误的主要信号。
- Rule 相似度整体偏高（正确 {cr_mean} / 错误 {er_mean}），
  且 **{sat}% 的预测类 Rule ≥ 0.99（接近满分 / 饱和）**，规则项的区分度较低。

## 4. 正确分类样本：算法检测可视化（每个 Label 一张）

> 说明：结果 JSON 只保存了三项相似度、**没有保存检测几何**，所以这里的图是**示意性**的
> Detected Object Set（用当前算法重跑，并挑选与 JSON 记录分数最接近的 RANSAC 结果），
> 用于直观展示“正确样本确实被检出了”，**准确率仍以 JSON 为准**。
> 表格里的 `规则` 编号也取自这次示意性重跑（= 该格画出的 Set 所属 single rule）。

每个 Label 单独出图（**单行 × {n_samples} 列**）。**图片（PNG）里只有可视化效果本身**（Detected Object Set ——
椭圆 / 弧 / 线对象、对象采样点），**没有任何文字**（无标题、无行标签、无相似度数字、无规则编号）；
每格的规则编号与相似度数值全部以**文字表格**写在对应图片的下方本报告里，与图片严格分开：
`规则` = 该格画出的 Set 属于该类 JSON 的第几条 single rule（0 起）；`Total / Visual / Rule Similarity`
直读 JSON（不是重算）。
**正确样本的每一格都保证画出对象集，不会出现“正确却没检出”。**

- **单行（绿）**：该（预测 = 真实）类 **最大 P(Set)**（= 分类所用相似度）的 Detected Object Set。
  正确样本只需一行即可说明“确实检出了并匹配上”，重复第二行是多余的。

{pseudo_note}

{correct_section}

## 5. 错误分类样本：算法检测可视化（每个真实 Label 一张）

每个真实 Label 单独出图，**明确对比“正确行 vs 错误行”**（图片里只有可视化，不含任何文字）：

- **上排 · 真实类（正确）**：真实数字对应类别的 Detected Object Set（做基准，先看“本该匹配上的形状”）；
- **下排 · 预测类（错误）**：算法判成的那个类别的 Detected Object Set（算法据此判成该类）。
  上排若为空（未检出）、或形状明显残缺 / 开口异常，即说明**真实类没有被检出或匹配上**——
  这正是错分最直接的证据。

**图片里没有任何文字**：每个 PNG 只放可视化效果。各样本的 `规则编号` 与
`Total / Visual / Rule Similarity` 全部写在**图片下方本报告的文字表格**里、与图片严格分开：
**表格的列 = 图片里的格（格 1 … 格 N，从左到右），行 = 指标**；与第 4 节结构一致
（`idx / 类别 / 规则 / Total / Visual / Rule`），
但每格写成 **`对 / 错`**（真实类（正确） / 预测类（错误），斜杠分隔、左=对、右=错）并排对比，
`规则` 行同理写成 `对 / 错` 两侧 single rule 的编号（= 两套 JSON 里 multi-rule 的下标，
**从 0 起**，`-` = 该侧没有 Detected Object Set），
`Total / Visual / Rule` 三行均直读 JSON（不是重算），满足
`Total = α·Visual + (1−α)·Rule`（α = {alpha}）。

> 真实类未被检出时 `Rule = null`，表格里该侧记作 `-`（如 `- / 1.000`）。
>
> 注：`规则（对 / 错）` 的编号取自**本报告的示意性重跑**（= 图里那一格真正画出的 Set 所属
> single rule），而 `Total / Visual / Rule` 三行直读 JSON。重跑的检出情况可能与 JSON 那次略有出入，
> 因此个别格会出现“`规则` 有编号但 `Rule` 列是 `-`”（JSON 那次该侧未检出 Set）——
> 这是两套口径的正常差异，相似度仍以 `Total / Visual / Rule` 三列为准。

> 同样说明：图是**示意性**的（JSON 无检测几何，用当前算法重跑并尽量对齐 JSON 分数），
> 用于展示“上排（正确类）/ 下排（错误类）”的差别，**准确率 / 错误率仍以 JSON 为准**。

下方每类附抽样**错因分布**（机器判据，基于 JSON 记录的真实类 / 预测类相似度）：

- 真实类未检出（V≈0）：该数字的形状规则没有被成功检出，真实类根本进不了候选；
- 规则项翻盘：真实类视觉相似度其实更高，但被规则（Rule）项反超；
- 视觉已判错：错误类的视觉相似度本来就更高。

{error_section}

## 6. Visual / Rule 相似度分布与每 Label 均值

![相似度统计](images/VIC_similarity_stats.png)

- 左上：预测类 Visual 相似度分布（正确 vs 错误）—— 错误样本明显左移（偏低）。
- 右上：预测类 Rule 相似度分布 —— 大量集中在 1.0 附近，规则项饱和。
- 下排：每个 Label 的 Visual / Rule 均值（真实类 vs 预测类）。

## 7. 每个 Label 的相似度均值（真实类 vs 预测类）

{sim_table}

> 注意：若某 Label 的真实类在多数图片上**未被检出**，其真实类 Visual≈0、
> 而真实类 Rule 仅在少数被检出的样本上统计（n 很小），此时 Rule 均值参考意义有限。

## 8. 结论

- 总体准确率 {acc}%；表现最好的是 **digit {best}（{best_acc}%）**，
  最差的是 **digit {worst}（{worst_acc}%）**。
- 错分的主要原因体现在 **Visual Similarity 偏低**（错误样本 {ev_mean} vs
  正确样本 {cv_mean}），即形状 / 像素层面的视觉匹配先失分。
- 错分样本里 **真实类未检出（真实类 Visual≈0）占 {own_share}%**
  （{n_own} / {n_error}），其余为**视觉已判错**
  （{n_visual_wrong} 个）与**规则项翻盘**（{n_rule_flip} 个）——
  即“真实类规则没产出被接受的形状集合”仍是最大的单一失分来源。
- **Rule Similarity 区分度弱**：无论正确还是错误都接近 1.0（饱和度 {sat}%），
  对最终分类贡献有限，甚至可能让错误类“搭便车”。
- 对 digit {worst} 这类准确率最低的类别，应重点检查其**真实类规则的检出率**
  （真实类 Visual≈0 表示规则从未产出被接受的形状集合），而非仅调相似度权重。
{compare_section}""",
})

# ---------------------------------------------------------------- English
REPORT_TEXT["en"].update({
    "report_file": "VIC_similarity_report_EN.md",

    # ---- table columns ----
    "table.metric": "Metric",
    "table.col": "Cell {i}",
    "table.idx": "idx",
    "table.class": "Class",
    "table.rule": "Rule no.",
    "table.total": "Total",
    "table.visual": "Visual",
    "table.rule_sim": "Rule",
    "table.true_pred": "True class (correct) / Predicted (wrong)",
    "table.rule_pair": "Rule no. (correct / wrong)",
    "table.total_pair": "Total (correct / wrong)",
    "table.visual_pair": "Visual (correct / wrong)",
    "table.rule_sim_pair": "Rule (correct / wrong)",
    "table.empty_correct": "(no correct sample was sampled for this class)",
    "table.empty_error": "(no misclassified sample was sampled for this class)",

    # ---- error causes ----
    "cause.sep": "; ",
    "cause.none": "(no misclassified samples in this class)",

    # ---- §4 correct samples: heading / caption per label ----
    "sec4.h3": "### digit {L} (accuracy {acc}%)",
    "sec4.alt": "![digit {L} correct samples](images/{fname})",
    "sec4.caption": (
        "Cells above (single row = the detection with the largest P(Set)) and the "
        "similarity of each sample (values read straight from the JSON).\n"
        "**Table columns = the cells of the image (cell 1 … cell N, left to right), "
        "rows = metrics**;\n"
        "the `Rule no.` row = index of the single rule (in that class's JSON) that the "
        "Detected Object Set actually drawn in the cell belongs to\n"
        "(**0-based**; `-` = no Set was detected in that run);\n"
        "the three `Total / Visual / Rule` rows are read straight from the JSON "
        "(not recomputed) and satisfy\n"
        "`Total = α·Visual + (1−α)·Rule` (α = {alpha}); a `null` `Rule` is shown as `-`:"
    ),
    "sec4.mean_visual": "- Mean visual similarity of the correct samples: {v}",
    "sec4.mean_rule": "- Mean rule similarity of the correct samples: {v}",

    # ---- §5 error samples: heading / caption per label ----
    "sec5.h3": "### true digit {L} (accuracy {acc}%)",
    "sec5.alt": "![digit {L} misclassified samples](images/{fname})",
    "sec5.caption": (
        "Cells above (top = true class / correct, bottom = predicted class / wrong) and "
        "the similarity of each sample (values read straight from the JSON).\n"
        "**Table columns = the cells of the image (cell 1 … cell N, left to right), "
        "rows = metrics**; every cell is written as "
        "**`true class (correct) / predicted class (wrong)`** "
        "(slash-separated: left = correct, right = wrong),\n"
        "the `Rule no. (correct / wrong)` row = index of the single rule that the Set "
        "drawn in the top (true class) / bottom (predicted class) row belongs to\n"
        "(= the `multi-rule` index of the corresponding JSON, **0-based**; "
        "`-` = no Set);\n"
        "the `Total / Visual / Rule` rows follow the same pattern (all read straight "
        "from the JSON and satisfying\n"
        "`Total = α·Visual + (1−α)·Rule`, α = {alpha}; a `null` `Rule` is shown as `-` "
        "on that side):"
    ),
    "sec5.cause_line": "- Sampled error causes for this class: {causes}",

    # ---- §3 / §7 table headers ----
    "acc.head": "| Label | Correct | Total | Errors | Accuracy |",
    "sim.head": ("| Label | Accuracy | Visual (true class) | Visual (predicted) | "
                 "Rule (true class) | Rule (predicted) |"),
    "sim_overview.head": ("| Group | Visual mean | Visual median | "
                          "Rule mean | Rule median |\n|:---:|---:|---:|---:|---:|"),
    "sim_overview.row": "| {name} ({n}) | {vmean} | {vmed} | {rmean} | {rmed} |",
    "group.correct": "Correct",
    "group.error": "Errors",
})

# 中文报告交叉引用用中文文件名，英文报告用英文文件名
REPORT_TEXT["cn"]["report_file"] = "VIC_similarity_report_CN.md"
REPORT_TEXT["cn"]["sec9.cross"] = "> 对照实验的完整报告：`{cross}`\n"
REPORT_TEXT["cn"]["sec9.acc_row"] = ("| {L} | {a1}%（{c1}/{t1}） "
                                     "| {a2}%（{c2}/{t2}） | {d} |")

REPORT_TEXT["en"].update({
    # ---- §9 reference experiment ----
    "sec9.title": "## 9. Comparison with the reference knowledge base",
    "sec9.note": (
        "> Reference data: `{c_path}` (knowledge-base variant `{c_variant}`). Same MNIST "
        "test set, same analysis pipeline;\n"
        "> **the knowledge base is the only variable**, so the deltas read directly as "
        "the gain / cost of that knowledge base.\n"
        "{cross_note}"
    ),
    "sec9.cross": "> Full report of the reference experiment: `{cross}`\n",
    "sec9.acc_row": "| {L} | {a1}% ({c1}/{t1}) | {a2}% ({c2}/{t2}) | {d} |",
    "sec9.h31": "### 9.1 Accuracy per label",
    "sec9.acc_head": "| Label | This experiment | Reference experiment | Delta (pp) |\n"
                     "|:---:|---:|---:|---:|",
    "sec9.acc_total": "| **All** | **{a1}% ({c1}/{t1})** | **{a2}% ({c2}/{t2})** "
                      "| **{d}** |",
    "sec9.h32": "### 9.2 Composition of the error causes (share of each experiment's errors)",
    "sec9.cause_head": "| Cause | This experiment | Reference experiment |\n"
                       "|:---:|---:|---:|",
    "sec9.cause_row": "| {name} | {n1} ({p1}%) | {n2} ({p2}%) |",
    "sec9.scope": (
        "> Definitions: true class not detected = true-class Visual≈0 (the rules produced "
        "no shape set); rule flip = the true class has the higher visual score\n"
        "> but is overtaken by the Rule term; visual already wrong = the wrong class "
        "simply has the higher visual score."
    ),
    "sec9.h33": "### 9.3 Reading",
    "sec9.b1": (
        "- The largest gain is **digit {gain_L} ({gain_d} percentage points)** and the "
        "largest loss is\n"
        "  **digit {loss_L} ({loss_d} percentage points)**. Since the knowledge base is "
        "the only variable, these two correspond to\n"
        "  “how many samples of this class the new definitions rescued” and “how many "
        "samples of other classes the new definitions stole”."
    ),
    "sec9.b2": (
        "- Compared with the reference experiment, the share of **true class not "
        "detected** among errors moves\n"
        "  from {p_own_cmp}% to {p_own}%, **visual already wrong** from {p_vis_cmp}% to\n"
        "  {p_vis}% and **rule flip** from {p_flip_cmp}% to {p_flip}% —\n"
        "  the bottleneck is shifting from “the rule cannot detect it” to “detected, but "
        "out-competed by another class”."
    ),
    "sec9.b3": (
        "- Classes still below 75% accuracy: {low_list},\n"
        "  which is the focus of the next round of knowledge-base / detection work."
    ),
    "low75.item": "digit {L} ({acc}%)",
    "low75.sep": ", ",
    "low75.none": "none",

    # ---- “pseudo-correct” samples note ----
    "sec4.pseudo_some": (
        "> Note: the {n} “pseudo-correct” samples (all-zero tie, the argmax merely happens "
        "to equal the true class;\n"
        "> JSON `probability = 0`) are excluded from this figure — they are not really "
        "detected, and putting them into\n"
        "> a “correct samples” figure would be self-contradictory."
    ),
    "sec4.pseudo_none": ("> Note: this run has no all-zero-tie “pseudo-correct” samples "
                         "(i.e. nothing was scored correct with `probability = 0`)."),
})

# ---- report body (§1–§8; §9 is injected via compare_section) ----
REPORT_TEXT["en"]["doc"] = """# VIC classification analysis: accuracy + Visual / Rule similarity

> Data: `{results}` (MNIST test set, {n_total} images; knowledge-base variant: `{variant}`)
> Analysis script: `model_analysis/analyze_similarity.py`
> Image directory: `{img_dir}/`

## 1. Overall accuracy (read straight from the results JSON)

> **Every accuracy / error rate below is computed straight from `{results}`**:
> the digit in `classification.class` is compared with `label` record by record — the
> classifier is not re-run and no verdict is changed on the fly.

- Samples: **{n_total}**
- Correct: **{n_correct}**
- Errors: **{n_error}**
- **Overall accuracy: {acc}%**

## 2. Accuracy per label

{acc_table}

## 3. Visual / Rule similarity overview (predicted class)

Definition: **`Total = α·Visual + (1−α)·Rule`** (α = {alpha}). When the true class is not
detected, `Rule` is `null` and the sample is dropped from that statistic (so the Rule
sample count can be slightly smaller than the Visual one).

{sim_overview_table}

**Reading**

- The predicted-class **Visual mean of the correct samples ({cv_mean}) is clearly higher
  than that of the errors ({ev_mean})**, i.e. visual similarity is the main correct/error
  signal.
- Rule similarity is high overall (correct {cr_mean} / errors {er_mean}) and **{sat}% of
  the predicted-class Rule values are ≥ 0.99 (saturated)**, so the rule term
  discriminates poorly.

## 4. Correctly classified samples: detection visualisation (one figure per label)

> Note: the results JSON stores only the three similarity scores and **no detection
> geometry**, so these figures are **indicative** Detected Object Sets (re-run with the
> current algorithm, picking the RANSAC result closest to the score recorded in the JSON)
> to show that “the correct samples really are detected”; **all accuracy numbers still
> come from the JSON**.
> The `Rule no.` numbers in the tables also come from this indicative re-run
> (= the single rule the Set drawn in that cell belongs to).

One figure per label (**1 row × {n_samples} columns**). **The PNG contains nothing but the
visualisation itself** (Detected Object Set: ellipse / arc / line objects and their sample
points) and **no text at all** (no title, no row label, no similarity value, no rule
number); the rule number and the similarity scores of every cell are written below the
figure as a **text table** in this report, strictly separate from the image:
`Rule no.` = the index of the single rule of that class's JSON the Set drawn in the cell
belongs to (0-based); `Total / Visual / Rule Similarity` are read straight from the JSON
(not recomputed).
**Every cell of a correct sample is guaranteed to contain a drawn object set — no
“correct but nothing detected” surprises.**

- **Single row (green)**: the Detected Object Set of the **largest P(Set)** of that
  (predicted = true) class (= the similarity used for the decision). A second row would be
  redundant for a correct sample.

{pseudo_note}

{correct_section}
"""

REPORT_TEXT["en"]["doc"] += """
## 5. Misclassified samples: detection visualisation (one figure per true label)

One figure per true label, **explicitly contrasting the “correct row vs wrong row”** (the
image holds the visualisation only, no text at all):

- **Top row · true class (correct)**: the Detected Object Set of the true digit's class
  (the reference — what “should have matched”);
- **Bottom row · predicted class (wrong)**: the Detected Object Set of the class the
  algorithm chose (that is why it decided so).
  If the top row is empty (nothing detected) or the shape is clearly broken / has an
  abnormal gap, **the true class was not detected or not matched** — the most direct
  evidence of the error.

**The PNG contains no text at all**: every PNG holds the visualisation only. The
`rule numbers` and the `Total / Visual / Rule Similarity` of every sample are written in
the **text table below the figure** in this report, strictly separate from the image:
**table columns = the cells of the image (cell 1 … cell N, left to right), rows =
metrics**; the layout is identical to §4 (`idx / Class / Rule no. / Total / Visual /
Rule`), but every cell is written as **`correct / wrong`** (true class (correct) /
predicted class (wrong), slash-separated, left = correct, right = wrong) for a side-by-side
comparison, and the `Rule no.` row likewise shows the single-rule number on both sides
(= the `multi-rule` index in the two JSONs, **0-based**; `-` = no Detected Object Set on
that side); the three `Total / Visual / Rule` rows are read straight from the JSON (not
recomputed) and satisfy `Total = α·Visual + (1−α)·Rule` (α = {alpha}).

> When the true class is not detected, `Rule = null` and that side is shown as `-`
> (e.g. `- / 1.000`).
>
> Note: the `Rule no. (correct / wrong)` numbers come from the **indicative re-run of this
> report** (= the single rule the Set actually drawn in that cell belongs to), while the
> three `Total / Visual / Rule` rows are read straight from the JSON. The re-run may detect
> slightly differently from the JSON run, so a cell may show “a number in `Rule no.` but
> `-` in the `Rule` column” (no Set detected on that side in the JSON run) — a normal
> difference between the two measurement bases; the similarity scores in
> `Total / Visual / Rule` remain authoritative.

> Same caveat: the figures are **indicative** (the JSON has no detection geometry, so the
> current algorithm is re-run and aligned to the JSON scores as far as possible) and show
> the difference between “top row (correct class) / bottom row (wrong class)”;
> **accuracy / error rates still come from the JSON**.

Each class below also lists its sampled **error-cause distribution** (machine criterion
based on the true-class / predicted-class similarities recorded in the JSON):

- true class not detected (V≈0): the shape rules of that digit were not detected at all,
  so the true class never entered the candidate list;
- rule flip: the true class actually has the higher visual similarity but is overtaken by
  the Rule term;
- visual already wrong: the wrong class simply has the higher visual similarity.

{error_section}

## 6. Visual / Rule similarity distributions and per-label means

![similarity statistics](images/VIC_similarity_stats.png)

- Top left: predicted-class Visual similarity distribution (correct vs wrong) — the errors
  are clearly shifted left (lower).
- Top right: predicted-class Rule similarity distribution — heavily concentrated near 1.0,
  the rule term is saturated.
- Bottom row: per-label Visual / Rule means (true class vs predicted class).

## 7. Similarity means per label (true class vs predicted class)

{sim_table}

> Note: if the true class of a label is **not detected** on most images, its true-class
> Visual≈0 and the true-class Rule is computed on the few detected samples only (small n),
> so its mean is of limited value.

## 8. Conclusions

- Overall accuracy {acc}%; the best class is **digit {best} ({best_acc}%)** and the worst
  is **digit {worst} ({worst_acc}%)**.
- The errors are mainly driven by **low Visual Similarity** (errors {ev_mean} vs correct
  samples {cv_mean}), i.e. the shape / pixel-level visual match already loses points.
- **{own_share}% of the errors are “true class not detected” (true-class Visual≈0)**
  ({n_own} / {n_error}); the rest are **visual already wrong** ({n_visual_wrong}) and
  **rule flip** ({n_rule_flip}) — i.e. “the true class's rules produced no accepted shape
  set” is still the single largest source of loss.
- **Rule Similarity discriminates poorly**: it is close to 1.0 for both correct and wrong
  samples (saturation {sat}%), so it contributes little to the final decision and can even
  let a wrong class “free-ride”.
- For the weakest classes such as digit {worst}, check the **detection rate of the true
  class's rules** (true-class Visual≈0 means the rules never produced an accepted shape
  set) instead of only tuning the similarity weights.
{compare_section}"""

# ================================================================
# ==================  生成 Markdown 报告  =======================
# ================================================================
def _mean_or_dash(d):
    return f"{d['mean']:.3f}" if d and d.get("n", 0) > 0 else "-"


def build_markdown(summary, sim_stats, rows, correct_groups, error_groups, md_path,
                   results_path=None, compare=None, rules=None, lang="cn"):
    """生成 Markdown 报告（lang="cn" → VIC_similarity_report_CN.md，lang="en" → _EN.md）。

    PNG 里只有可视化、没有任何文字；所有检测指标、该格画的是哪条规则、以及该样本的
    Total / Visual / Rule 相似度都以**文字表格**形式写在本报告里，紧跟在对应图片下方。
    报告里所有静态文字来自 REPORT_TEXT[lang]（两种语言共用同一套结构 / 同一份数据）。

    compare：可选的对照组 {"path": 结果 JSON 路径, "rows": 规整后的行}，
    给出时在报告末尾追加 §9“与对照知识库实验的比较”（同一份 MNIST，只换知识库）。
    rules  ：可选 {(label, idx): {...}}，由 _render_detection_grid(rules=...) 收集，
    用来在表格里输出 `规则` / `规则（对 / 错）` 行（该格画的是第几条 single rule）。
    """
    S = REPORT_TEXT[lang]           # 该语言的静态文案
    CT = CAUSE_TEXT[lang]           # 该语言的错因名称
    acc = summary["accuracy"] * 100
    per = summary["per_label"]
    rule_map = rules or {}          # {(label, idx): {"rule": …}} 或 {"true_rule"/"pred_rule"}
    ranked = sorted(range(N_LABELS), key=lambda L: per[L]["accuracy"])
    best, worst = ranked[-1], ranked[0]

    # 数据来源 / 知识库变体（从 predictions 的类名后缀推断：digit_5_combined -> combined）
    results_disp = (results_path or INPUT_JSON).replace(os.sep, "/")
    variants = sorted({_variant_of(r.get("pred_class")) for r in rows
                       if r.get("pred_class")})
    variant_disp = " / ".join(variants) if variants else "unknown"

    # 错因构成（用于结论：错分里“真实类未检出”占多少）
    causes = _cause_counts(rows)
    n_err = max(1, summary["error"])
    own_share = causes["own-rule-no-detection"] / n_err * 100

    # “伪正确”：全 0 并列、只是 argmax 恰好落到真类的样本（JSON probability = 0）
    n_pseudo = sum(1 for r in rows if r["correct"] and r.get("pred_prob", 0.0) <= 0.0)
    if n_pseudo:
        pseudo_note = S["sec4.pseudo_some"].format(n=n_pseudo)
    else:
        pseudo_note = S["sec4.pseudo_none"]

    cv = sim_stats["correct_pred_visual"]
    ev = sim_stats["error_pred_visual"]
    cr = sim_stats["correct_pred_rule"]
    er = sim_stats["error_pred_rule"]
    sat = sim_stats.get("pred_rule_saturated_frac", 0.0) * 100

    # 每个 Label 的错因统计（用于错误样本小节说明）
    def cause_line(L):
        cnt = {}
        for r in (error_groups.get(L) or []):
            cnt[r.get("cause")] = cnt.get(r.get("cause"), 0) + 1
        if not cnt:
            return S["cause.none"]
        order = ("own-rule-no-detection", "rule-term-flip", "visual-also-wrong")
        return S["cause.sep"].join(f"{CT[k][0]}×{cnt[k]}" for k in order if cnt.get(k))

    # 第 4 / 5 节：每个 Label 一张图（算法检测结果）+ 正确样本平均相似度 / 抽样错因
    def _correct_mean(L, key):
        """该 Label 中【正确样本】在 key 上的均值（只统计非 None）。"""
        vals = [r[key] for r in rows
                if r["label"] == L and r["correct"] and r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def _fmt_num(v):
        return "-" if v is None else f"{v:.3f}"

    def _fmt_rule(v):
        """规则编号（JSON 里 multi-rule / definition 的下标，0 起）；没有 Set 时记作 `-`。"""
        return "-" if v is None else str(int(v))

    # 每张图“下方”的文字表格：把该图里各格样本的相似度 + 该格画的是第几条规则写出来
    # （PNG 里没有任何文字，全部以这里的文字表格呈现，与图片严格分开）。
    #
    # 排版：**列 = 图片里的格（格 1 … 格 N，从左到右）**，**行 = 指标**；
    # `idx / 类别 / 规则 / Total / Visual / Rule`：`规则` 行 = 该格实际画出的 Detected
    # Object Set 属于该类 JSON 的第几条 single rule（0 起，`-` = 没有 Set）；
    # 错误样本把“真实类（对） / 预测类（错）”并排写进同一格（斜杠分隔，左=对、右=错），
    # 因此行数与正确样本表一致（idx / 类别 / 规则 / Total / Visual / Rule），便于对比。

    def _metric_table(picks, is_error, rule_map=None):
        if not picks:
            return S["table.empty_error"] if is_error else S["table.empty_correct"]
        n = len(picks)
        head = (f"| {S['table.metric']} | "
                + " | ".join(S["table.col"].format(i=i) for i in range(1, n + 1)) + " |")
        sep = "|:---:|" + "---:|" * n

        def row(name, fmt):
            return f"| {name} | " + " | ".join(fmt(r) for r in picks) + " |"

        # 该格画的是哪条规则（由 _render_detection_grid 收集；没跑图时整行记 `-`）
        rule_map = rule_map or {}

        def rule_of(r, key):
            return (rule_map.get((r["label"], int(r["id"]))) or {}).get(key)

        lines = [head, sep, row(S["table.idx"], lambda r: str(int(r["id"])))]
        if is_error:
            # 错误样本：每行把“真实类（对） / 预测类（错）”并排写在一格里，
            # 6 行（预测 3 行 + 真实 3 行）压成 3 行，与正确样本表结构一致，便于逐格对比。
            def pair(t, p):
                return f"{_fmt_num(t)} / {_fmt_num(p)}"

            lines += [
                row(S["table.true_pred"],
                    lambda r: f"{r['label']} / {r['pred']}"),
                row(S["table.rule_pair"],
                    lambda r: f"{_fmt_rule(rule_of(r, 'true_rule'))} / "
                              f"{_fmt_rule(rule_of(r, 'pred_rule'))}"),
                row(S["table.total_pair"],
                    lambda r: pair(r.get("true_total"), r.get("pred_total"))),
                row(S["table.visual_pair"],
                    lambda r: pair(r.get("true_visual"), r.get("pred_visual"))),
                row(S["table.rule_sim_pair"],
                    lambda r: pair(r.get("true_rule"), r.get("pred_rule"))),
            ]
        else:
            lines += [
                row(S["table.class"], lambda r: str(r["label"])),
                row(S["table.rule"], lambda r: _fmt_rule(rule_of(r, "rule"))),
                row(S["table.total"], lambda r: _fmt_num(r.get("pred_total"))),
                row(S["table.visual"], lambda r: _fmt_num(r.get("pred_visual"))),
                row(S["table.rule_sim"], lambda r: _fmt_num(r.get("pred_rule"))),
            ]
        return "\n".join(lines)

    _correct_blocks, _error_blocks = [], []
    for L in range(N_LABELS):
        acc_L = f"{per[L]['accuracy'] * 100:.2f}"
        _correct_blocks.append("\n\n".join([
            S["sec4.h3"].format(L=L, acc=acc_L),
            S["sec4.alt"].format(L=L, fname=os.path.basename(correct_png(L))),
            S["sec4.caption"].format(alpha=f"{ALPHA:g}"),
            _metric_table(correct_groups.get(L) or [], is_error=False, rule_map=rule_map),
            S["sec4.mean_visual"].format(v=_fmt_num(_correct_mean(L, "pred_visual"))) + "\n" +
            S["sec4.mean_rule"].format(v=_fmt_num(_correct_mean(L, "pred_rule"))),
        ]) + "\n")
        _error_blocks.append("\n\n".join([
            S["sec5.h3"].format(L=L, acc=acc_L),
            S["sec5.alt"].format(L=L, fname=os.path.basename(error_png(L))),
            S["sec5.caption"].format(alpha=f"{ALPHA:g}"),
            _metric_table(error_groups.get(L) or [], is_error=True, rule_map=rule_map),
            S["sec5.cause_line"].format(causes=cause_line(L)),
        ]) + "\n")
    correct_section = "\n".join(_correct_blocks)
    error_section = "\n".join(_error_blocks)

    def acc_table():
        lines = [S["acc.head"], "|:---:|---:|---:|---:|---:|"]
        for L in range(N_LABELS):
            p = per[L]
            lines.append(f"| {L} | {p['correct']} | {p['total']} | "
                         f"{p['error']} | {p['accuracy'] * 100:.2f}% |")
        return "\n".join(lines)

    def sim_table():
        lines = [S["sim.head"], "|:---:|---:|---:|---:|---:|---:|"]
        for L in range(N_LABELS):
            pl = sim_stats["per_label"][L]
            lines.append(
                f"| {L} | {per[L]['accuracy'] * 100:.2f}% | "
                f"{_mean_or_dash(pl['true_visual'])} | "
                f"{_mean_or_dash(pl['pred_visual'])} | "
                f"{_mean_or_dash(pl['true_rule'])} | "
                f"{_mean_or_dash(pl['pred_rule'])} |")
        return "\n".join(lines)

    def sim_overview_table():
        lines = [S["sim_overview.head"]]
        for name, v, r in ((S["group.correct"], cv, cr), (S["group.error"], ev, er)):
            lines.append(S["sim_overview.row"].format(
                name=name, n=v["n"],
                vmean=f"{v.get('mean', 0):.3f}", vmed=f"{v.get('median', 0):.3f}",
                rmean=f"{r.get('mean', 0):.3f}", rmed=f"{r.get('median', 0):.3f}"))
        return "\n".join(lines)

    # ---- §9 对照实验（可选）：同一份 MNIST、只换知识库 ----
    compare_section = ""
    if compare and compare.get("rows"):
        c_rows = compare["rows"]
        c_path = (compare.get("path") or "").replace(os.sep, "/")
        c_variant = (" / ".join(sorted({_variant_of(r.get("pred_class"))
                                        for r in c_rows if r.get("pred_class")}))
                     or "unknown")
        c_acc = (sum(1 for r in c_rows if r["correct"]) / max(1, len(c_rows))) * 100
        c_causes = _cause_counts(c_rows)
        a_now, a_cmp = _acc_by_label(rows), _acc_by_label(c_rows)

        rows_md = [S["sec9.acc_head"]]
        for L in range(N_LABELS):
            c1, t1 = a_now[L]
            c2, t2 = a_cmp[L]
            x1 = (c1 / t1 * 100) if t1 else 0.0
            x2 = (c2 / t2 * 100) if t2 else 0.0
            rows_md.append(S["sec9.acc_row"].format(
                L=L, a1=f"{x1:.2f}", c1=c1, t1=t1, a2=f"{x2:.2f}", c2=c2, t2=t2,
                d=f"{x1 - x2:+.2f}"))
        rows_md.append(S["sec9.acc_total"].format(
            a1=f"{acc:.2f}", c1=summary["correct"], t1=summary["total"],
            a2=f"{c_acc:.2f}", c2=sum(1 for r in c_rows if r["correct"]),
            t2=len(c_rows), d=f"{acc - c_acc:+.2f}"))

        c_err = max(1, sum(1 for r in c_rows if not r["correct"]))
        cause_md = [S["sec9.cause_head"]]
        for key in ("own-rule-no-detection", "rule-term-flip", "visual-also-wrong"):
            cause_md.append(S["sec9.cause_row"].format(
                name=CT[key][0], n1=causes[key],
                p1=f"{causes[key] / n_err * 100:.1f}",
                n2=c_causes[key], p2=f"{c_causes[key] / c_err * 100:.1f}"))

        # 差值最大的提升 / 下降 Label（用于 §9.3 解读）
        deltas = []
        for L in range(N_LABELS):
            c1, t1 = a_now[L]
            c2, t2 = a_cmp[L]
            deltas.append((L, (c1 / t1 * 100 if t1 else 0.0) - (c2 / t2 * 100 if t2 else 0.0)))
        gain_L, gain_d = max(deltas, key=lambda kv: kv[1])
        loss_L, loss_d = min(deltas, key=lambda kv: kv[1])
        over_L = [L for L in range(N_LABELS) if per[L]["accuracy"] < 0.75]
        low_list = (S["low75.sep"].join(
            S["low75.item"].format(L=L, acc=f"{per[L]['accuracy'] * 100:.2f}")
            for L in over_L) or S["low75.none"])

        # 若对照实验的报告恰好也在 docs/experiments_<变体>/ 下，直接给出交叉引用
        # （中文报告引用中文报告，英文报告引用英文报告）
        cross = f"docs/experiments_{c_variant}/{S['report_file']}"
        cross_note = (S["sec9.cross"].format(cross=cross)
                      if os.path.isfile(_resolve(cross)) else "")

        compare_section = (
            "\n" + S["sec9.title"] + "\n\n"
            + S["sec9.note"].format(c_path=c_path, c_variant=c_variant,
                                    cross_note=cross_note) + "\n"
            + S["sec9.h31"] + "\n\n"
            + "\n".join(rows_md) + "\n\n"
            + S["sec9.h32"] + "\n\n"
            + "\n".join(cause_md) + "\n\n"
            + S["sec9.scope"] + "\n\n"
            + S["sec9.h33"] + "\n\n"
            + S["sec9.b1"].format(gain_L=gain_L, gain_d=f"{gain_d:+.2f}",
                                  loss_L=loss_L, loss_d=f"{loss_d:+.2f}") + "\n"
            + S["sec9.b2"].format(
                p_own_cmp=f"{c_causes['own-rule-no-detection'] / c_err * 100:.1f}",
                p_own=f"{own_share:.1f}",
                p_vis_cmp=f"{c_causes['visual-also-wrong'] / c_err * 100:.1f}",
                p_vis=f"{causes['visual-also-wrong'] / n_err * 100:.1f}",
                p_flip_cmp=f"{c_causes['rule-term-flip'] / c_err * 100:.1f}",
                p_flip=f"{causes['rule-term-flip'] / n_err * 100:.1f}") + "\n"
            + S["sec9.b3"].format(low_list=low_list) + "\n"
        )

    md = S["doc"].format(
        results=results_disp,
        n_total=summary["total"],
        n_correct=summary["correct"],
        n_error=summary["error"],
        acc=f"{acc:.2f}",
        variant=variant_disp,
        img_dir=OUT_IMG_DIR,
        acc_table=acc_table(),
        sim_table=sim_table(),
        sim_overview_table=sim_overview_table(),
        alpha=f"{ALPHA:g}",
        n_samples=N_SAMPLES,
        cv_mean=f"{cv.get('mean', 0):.3f}",
        ev_mean=f"{ev.get('mean', 0):.3f}",
        cr_mean=f"{cr.get('mean', 0):.3f}",
        er_mean=f"{er.get('mean', 0):.3f}",
        sat=f"{sat:.1f}",
        pseudo_note=pseudo_note,
        correct_section=correct_section,
        error_section=error_section,
        best=best,
        best_acc=f"{per[best]['accuracy'] * 100:.2f}",
        worst=worst,
        worst_acc=f"{per[worst]['accuracy'] * 100:.2f}",
        own_share=f"{own_share:.1f}",
        n_own=causes["own-rule-no-detection"],
        n_visual_wrong=causes["visual-also-wrong"],
        n_rule_flip=causes["rule-term-flip"],
        compare_section=compare_section,
    )

    os.makedirs(os.path.dirname(_resolve(md_path)), exist_ok=True)
    with open(_resolve(md_path), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[similarity] 报告已保存: {_resolve(md_path)}")


# ================================================================
# ==================  主流程  ===================================
# ================================================================
def main(argv):
    results_path = argv[1] if len(argv) > 1 else INPUT_JSON
    npz_path = argv[2] if len(argv) > 2 else MNIST_NPZ
    out_dir = argv[3] if len(argv) > 3 else OUT_DIR
    compare_path = argv[4] if len(argv) > 4 else COMPARE_JSON
    configure_outputs(out_dir)

    records = load_records(_resolve(results_path))
    x_test = load_mnist_images(npz_path)
    rows = build_rows(records)

    summary = analyze_accuracy(rows)
    sim_stats = similarity_stats(rows)

    correct_groups = sample_groups(rows, want_correct=True)
    error_groups = sample_groups(rows, want_correct=False)

    print_report(summary, sim_stats)

    # 可选对照组（另一套知识库的同一份结果）：用于报告 §9 的横向比较
    compare = None
    if compare_path and os.path.isfile(_resolve(compare_path)):
        compare = {"path": compare_path,
                   "rows": build_rows(load_records(_resolve(compare_path)))}
    elif compare_path:
        print(f"[similarity] 跳过对照实验（文件不存在）: {compare_path}")


    # 每个 Label 一张“算法检测结果”可视化图（Detected Object Sets，Visualize Digit 风格）
    # 出图时顺手收集“每格画的是第几条规则”，供报告的 `规则` 行使用
    rules = {}
    correct_pngs = _render_detection_grid(correct_groups, x_test, summary, rows,
                                          is_error=False, rules=rules)
    error_pngs = _render_detection_grid(error_groups, x_test, summary, rows,
                                        is_error=True, rules=rules)
    plot_similarity_stats(rows, sim_stats, OUT_STATS_PNG)
    # 中 / 英两份报告用同一份数据、同一套结构（文案见 REPORT_TEXT）
    build_markdown(summary, sim_stats, rows, correct_groups, error_groups, OUT_MD,
                   results_path=results_path, compare=compare, rules=rules, lang="cn")
    build_markdown(summary, sim_stats, rows, correct_groups, error_groups, OUT_EN_MD,
                   results_path=results_path, compare=compare, rules=rules, lang="en")

    # 机器可读摘要（准确率 + 相似度统计 + 抽样 id，便于复现与二次分析）
    out = {
        "input_json": _resolve(results_path),
        "summary": summary,
        "similarity": sim_stats,
        "samples": {
            "correct": {str(L): [int(r["id"]) for r in g]
                        for L, g in correct_groups.items()},
            "error": {str(L): [int(r["id"]) for r in g]
                      for L, g in error_groups.items()},
        },
        # 每格画的是第几条 single rule（0 起；null = 该次检测没有 Detected Object Set）
        # 与报告表格的 `规则` / `规则（对 / 错）` 行同源，便于复现。
        "rules": {
            "correct": {str(L): [rules.get((L, int(r["id"])), {}).get("rule")
                                 for r in g]
                        for L, g in correct_groups.items()},
            "error": {str(L): [[rules.get((L, int(r["id"])), {}).get("true_rule"),
                                rules.get((L, int(r["id"])), {}).get("pred_rule")]
                               for r in g]
                      for L, g in error_groups.items()},
        },
        "outputs": {
            "correct_pngs": [_resolve(correct_pngs[L]) if L in correct_pngs else None
                             for L in range(N_LABELS)],
            "error_pngs": [_resolve(error_pngs[L]) if L in error_pngs else None
                           for L in range(N_LABELS)],
            "stats_png": _resolve(OUT_STATS_PNG),
            "markdown": _resolve(OUT_MD),
            "markdown_en": _resolve(OUT_EN_MD),
        },
    }
    os.makedirs(os.path.dirname(_resolve(OUT_JSON)), exist_ok=True)
    with open(_resolve(OUT_JSON), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[similarity] 摘要已保存: {_resolve(OUT_JSON)}")


if __name__ == "__main__":
    main(sys.argv)
