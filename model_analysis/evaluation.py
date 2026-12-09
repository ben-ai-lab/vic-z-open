# evaluation.py
# 评估 + 反思脚本【可单独运行，有 __main__】：
#   1) 读取 Classification Results JSON（VIC 主程序 image_recognition/vic_main.py 的最终输出，
#      默认 tmp/VIC_classification_results.json，主程序每次运行【覆盖】写出）；
#      ★ 本脚本对它是【只读】的：只 open(..., "r") 读进内存，绝不写回 / 修改这个文件
#        （这个文件的唯一写入方是 VicMain）；
#   2) Classification 评估：只输出【Classification 准确率】（不再生成 per-record 的
#      Classification JSON，也不再写汇总 TXT）；
#   3) Reflection（原 reflection.py 的功能，已合并进本脚本）：找出分类错误的样本，
#      按 id 从 MNIST Test 取原图画成网格图【存盘】（不弹窗、不显示），
#      同时把错误明细存成 JSON —— 便于回看“错误分类的结果都是哪一些图片”。
#      ★ 输入与输出都在 tmp/ 目录下（与 VicMain 的最终结果放在一起），
#        但输入 / 输出是不同文件：Classification Results JSON 只读，
#        写盘只写 VIC_reflection_errors.json / VIC_reflection_errors.png。
#   4) 错分分析（VIC Reasoning）：统计【每一个真实 Label】的图片被错分到
#      其他类别的【数量 / 概率】，连同 Classification 准确率一起写到
#      tmp/VIC_evaluation.json（准确率放在 JSON 最上面）。
#      · 概率口径：probability            = 错分到该类别的数量 / 该 Label 的图片总数
#                  probability_in_errors = 错分到该类别的数量 / 该 Label 的错分总数
#      · 排序：per_label 按 error_rate 从高到低；每个 Label 的 misclassified_to
#        按 probability 从高到低 —— 最差的 Label / 最常见的错分目标排最前面，方便查错
#
# 输入（Classification Results JSON）：
#   [
#     {
#       "id": 855,                                # MNIST Test 样本下标
#       "label": 3,                               # 该图片的真实标签
#       "classification": {"class": "digit_3_standard", "probability": 0.9859},
#       "predictions": [
#         {"class": "digit_3_standard",
#          "total_similarity": 0.9859,   # 总的 Similarity = α·Visual + (1-α)·Rule
#          "visual_similarity": 0.9859,  # Visual Similarity
#          "rule_similarity": 0.4207},   # Rule Similarity（所有 Object 都计入）
#         ...
#       ]
#     },
#     ...
#   ]
#
# 处理：对每条记录
#   1) 取 id / label；
#   2) 从 predictions 里取【total_similarity 最大】的那一项 → (类别字符串, total_similarity)；
#      （兼容旧字段名 similarity / matching_probability，以及 ["digit_3_standard", 0.98] 写法）
#   3) 把类别字符串简化成中间的数字（"digit_3_standard" -> 3）→ prediction；
#   4) prediction == label → 正确；prediction != label → 分类错误；
#   5) 错误只【随机抽 MAX_ERROR_SAMPLES 条】（默认 10）存图 / 存明细 —— 看一眼即可，
#      不把全部错误都取出来。
#
# 输出（全部覆盖写盘；文件名统一加 VIC_ 前缀，便于与其他程序的输出相区别）：
#   · 命令行：Classification 准确率（一行）+ 错误总数 / 抽样数
#   · tmp/VIC_reflection_errors.json：随机抽出的错误记录（id / label / prediction / total_similarity）
#   · tmp/VIC_reflection_errors.png ：错误样本网格图（默认 2 × 5 = 10 张一页；
#                                  超过一页自动分页 _p2 / _p3 …），只存盘不弹窗
#   · tmp/VIC_evaluation.json        ：Classification 准确率（最上面）+ 每个真实 Label 的
#                                  错分统计（错分到哪个类别 / 数量 / 概率），均按 error rate 从高到低排序
#     ★ reflection 输出要求 tmp/ 已存在（不自动创建）；
#       VIC_evaluation.json 写盘时若该目录缺失会自动创建
#
# 用法（以【仓库根目录】为工作目录）：
#   python model_analysis/evaluation.py
#   python model_analysis/evaluation.py <VIC_classification_results.json> [mnist.npz]
# ================================================================

import os
import re
import sys
import json
import math

# 项目根目录（相对路径按它解析）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_HERE)

# ================================================================
# ==================  可手动修改的参数  =========================
# ================================================================
# 输入：Classification Results JSON（vic_main.main(config) 的最终输出，VicMain 写到 tmp/ 下）
INPUT_JSON = "tmp/VIC_classification_results.json"
# MNIST 数据文件（反思时按 id 取原图）
MNIST_NPZ = "large_files/mnist.npz"
# 输出：随机抽出的错误记录（id / label / prediction / total_similarity）
ERRORS_JSON = "tmp/VIC_reflection_errors.json"
# 输出：错误样本网格图（10 张一页；多页时自动加 _p2 / _p3 … 后缀）
ERRORS_PNG = "tmp/VIC_reflection_errors.png"
# 输出：VIC Reasoning —— Classification 准确率（最上面）+ 每个真实 Label 的错分统计
#       （错分到哪个类别 / 数量 / 概率）；该目录不存在时自动创建。
EVALUATION_JSON = "tmp/VIC_evaluation.json"
# 每页网格：行 × 列（2 × 5 = 每页 10 张，正好对应下面的随机抽样数）
PAGE_ROWS = 2
PAGE_COLS = 5
# 随机抽多少张错误样本存图/存明细：只看一眼即可，不把全部错误都取出来
MAX_ERROR_SAMPLES = 10
# 随机种子：None = 每次随机不同；整数 = 每次抽到同一批（方便复现）
SAMPLE_SEED = 22


def _resolve(path):
    """相对路径按项目根解析；绝对路径直接返回。"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(_ROOT_DIR, path))


def simplify_class_to_digit(class_str):
    """
    把预测类别字符串简化成中间的数字：
      "digit_3_standard" -> 3
      "digit_7_combined" -> 7
      "digit_3"          -> 3
      "3"                -> 3
    找到字符串中第一段连续数字，转成 int；找不到返回 None。
    """
    if class_str is None:
        return None
    m = re.search(r"\d+", str(class_str))
    if m is None:
        return None
    return int(m.group())


def load_classification_results(path):
    """只读加载 Classification Results JSON（list）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Classification Results JSON 应为列表，实际为 {type(data).__name__}: {path}")
    return data


# prediction 子项里“总的 Similarity”可能用到的键名（新格式 total_similarity；
# 兼容旧格式 similarity / matching_probability / probability）。
_TOTAL_SIMILARITY_KEYS = ("total_similarity", "similarity", "matching_probability", "probability")


def _prediction_parts(item):
    """
    从一条 prediction 里取出 (类别字符串, 总的 Similarity)，兼容两种写法：
      · dict（Classification Results JSON，由 vic_main.py 写出）：
          {"class": "digit_3_standard", "total_similarity": 0.9859,
           "visual_similarity": 0.9859, "rule_similarity": 0.4207}
        —— 取 "total_similarity"（= α·Visual + (1-α)·Rule）；
      · list / tuple（旧版 Reasoning Results JSON）：["digit_3_standard", 0.9859]
    取不到时返回 (None, None)。
    """
    if isinstance(item, dict):
        cls = item.get("class", item.get("name"))
        total = None
        for key in _TOTAL_SIMILARITY_KEYS:
            if item.get(key) is not None:
                total = item.get(key)
                break
        return cls, total
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return item[0], item[1]
    return None, None


def best_prediction(predictions):
    """
    从 predictions（每条 = 一个类别的三项相似度）里取【total_similarity 最大】的那一项。
    返回 (class_str, total_similarity)；predictions 为空时返回 (None, 0.0)。
    """
    best_cls = None
    best_total = 0.0
    for item in predictions or []:
        cls, raw_total = _prediction_parts(item)
        try:
            total = float(raw_total)
        except (TypeError, ValueError):
            continue
        if best_cls is None or total > best_total:
            best_cls, best_total = cls, total
    return best_cls, best_total


def build_classification(records):
    """
    把 Classification Results 记录转换成“分类结果”列表（只在内存里用，不写盘）：
      {"id", "label", "prediction", "total_similarity"}
      · prediction       = 类别字符串简化后的数字（如 3）；
      · total_similarity = 该记录 predictions 里最大的 total_similarity。
    """
    out = []
    for rec in records:
        best_cls, best_total = best_prediction(rec.get("predictions"))
        out.append({
            "id": rec.get("id"),
            "label": rec.get("label"),
            "prediction": simplify_class_to_digit(best_cls),
            "total_similarity": best_total,
        })
    return out


def classification_accuracy(records):
    """
    Classification 准确率 = prediction == label 的记录数 / 记录总数。
    返回 (n_total, n_correct, accuracy)；没有记录时 accuracy = 0.0。
    """
    n_total = len(records)
    n_correct = sum(1 for r in records if r["prediction"] == r["label"])
    acc = (n_correct / n_total) if n_total else 0.0
    return n_total, n_correct, acc


def find_errors(records):
    """筛选出 prediction != label 的记录（分类错误），保持输入顺序。"""
    return [r for r in records if r["prediction"] != r["label"]]


def _target_class_key(target):
    """错分目标类别的排序键：数字类别按数值升序，\"unknown\"（无预测）排最后。"""
    if target == "unknown":
        return (1, 0)
    return (0, int(target))


def label_misclassification_stats(records):
    """
    统计【每一个真实 Label】的图片被错分到其他类别的【数量 / 概率】。

    返回 list（便于在 JSON 里稳定表达顺序），**按 error_rate 从高到低排序**
    （同 error_rate 时 error_count 多者优先，再按 label 升序），方便先查最差的 Label：
      [
        {
          "label":              真实 Label（int）,
          "total":              该 Label 的图片总数,
          "correct":            分类正确的数量,
          "error_count":        错分总数,
          "error_rate":         错分总数 / 该 Label 图片总数,
          "misclassified_to": [            # 只列出真正错分到的其他类别（不含正确类别）
            {"class":                 错分到的类别（int；无预测为 "unknown"）,
             "count":                 错分到该类别的数量,
             "probability":           数量 / 该 Label 图片总数（即该错分的 error rate）,
             "probability_in_errors": 数量 / 该 Label 错分总数}
            ...
          ]                                # 按 probability 从高到低排序
        },
        ...
      ]
    · label 缺失的记录无法归入某个真实类别，直接跳过；
    · prediction 缺失（None）记到 "unknown"；
    · 没有记录时返回空 list。
    """
    stats = {}
    for r in records:
        label = r.get("label")
        if label is None:
            continue
        try:
            label = int(label)
        except (TypeError, ValueError):
            continue

        s = stats.setdefault(label, {"total": 0, "correct": 0,
                                     "misclassified_to": {}})
        s["total"] += 1
        # 与 classification_accuracy / find_errors 保持同一判定口径
        if r["prediction"] == r["label"]:
            s["correct"] += 1
            continue

        pred = r["prediction"]
        target = "unknown" if pred is None else str(pred)
        s["misclassified_to"][target] = s["misclassified_to"].get(target, 0) + 1

    # 先按 (error_rate 降序, error_count 降序, label 升序) 排好 Label 顺序
    label_order = []
    for label in sorted(stats):
        s = stats[label]
        n_error = sum(s["misclassified_to"].values())
        err_rate = n_error / s["total"] if s["total"] else 0.0
        label_order.append((err_rate, n_error, label))
    label_order.sort(key=lambda t: (-t[0], -t[1], t[2]))

    out = []
    for err_rate, n_error, label in label_order:
        s = stats[label]

        # 每个错分目标一行，按 (probability 降序, count 降序, class 升序) 排序
        rows = []
        for target, count in s["misclassified_to"].items():
            prob = count / s["total"] if s["total"] else 0.0
            prob_in_errors = count / n_error if n_error else 0.0
            cls = "unknown" if target == "unknown" else int(target)
            rows.append((prob, count, target, cls, prob_in_errors))
        rows.sort(key=lambda row: (-row[0], -row[1], _target_class_key(row[2])))

        targets = [{"class": cls,
                    "count": count,
                    "probability": round(prob, 6),
                    "probability_in_errors": round(prob_in_errors, 6)}
                   for prob, count, _target, cls, prob_in_errors in rows]

        out.append({
            "label": label,
            "total": s["total"],
            "correct": s["correct"],
            "error_count": n_error,
            "error_rate": round(err_rate, 6),
            "misclassified_to": targets,
        })
    return out


def build_evaluation_document(records):
    """
    组装 VIC Reasoning 的 evaluation JSON 内容：
      · 最上面：Classification 准确率（total / correct / accuracy / accuracy_percent）；
      · 下面：  per_label = 每个真实 Label 的错分统计
                （见 label_misclassification_stats，按 error_rate 从高到低排序）。
    """
    n_total, n_correct, acc = classification_accuracy(records)
    return {
        "total": n_total,
        "correct": n_correct,
        "accuracy": round(acc, 6),
        "accuracy_percent": round(acc * 100, 2),
        "per_label": label_misclassification_stats(records),
    }


def save_evaluation_json(records, path=None):
    """
    把 VIC Reasoning 分析结果写成 JSON（覆盖写盘；目录不存在时自动创建）。
    path 为 None 时取模块参数 EVALUATION_JSON。返回实际写出的路径。
    """
    path = _resolve(path or EVALUATION_JSON)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build_evaluation_document(records), f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def sample_errors(errors, n=None, seed=None):
    """
    从全部错误记录里【随机抽 n 条】（只看一眼，不把全部错误都取出来）：
      · n 为 None → 用模块参数 MAX_ERROR_SAMPLES（默认 10）；
        n <= 0 或不小于错误总数 → 全部返回（按原顺序）；
      · seed 为 None → 用模块参数 SAMPLE_SEED（默认 22，保证可复现；
        想每次随机不同就把 SAMPLE_SEED 设成 None）。
    返回抽样后的记录列表（按原顺序排列，便于阅读）。
    """
    n = MAX_ERROR_SAMPLES if n is None else int(n)
    if n <= 0 or n >= len(errors):
        return list(errors)
    import numpy as np
    rng = np.random.default_rng(SAMPLE_SEED if seed is None else seed)
    idx = np.sort(rng.choice(len(errors), size=n, replace=False))
    return [errors[i] for i in idx]


def save_errors_json(errors, path):
    """把错误明细写成 JSON（id / label / prediction / total_similarity），覆盖写盘（不自动创建目录）。"""
    path = _resolve(path)
    payload = [{"id": r["id"],
                "label": r["label"],
                "prediction": r["prediction"],
                "total_similarity": r["total_similarity"]} for r in errors]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def _clear_stale_error_outputs():
    """
    删掉上一次运行留下的错误明细 / 错误图（含分页 _p2 / _p3 …）。
    目的：本次错误更少（或没有错误）时，不会残留上次的旧结果，保证输出 = 本次运行结果。
    """
    import glob
    stem, ext = os.path.splitext(_resolve(ERRORS_PNG))
    ext = ext or ".png"
    paths = [_resolve(ERRORS_JSON), f"{stem}{ext}"]
    paths.extend(sorted(glob.glob(f"{stem}_p*{ext}")))
    for p in paths:
        try:
            if os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass


def load_mnist_test_images(npz_path=None):
    """从 npz 文件读取 MNIST Test 图像（反思只需要 x_test）；None → 用模块参数 MNIST_NPZ。"""
    import numpy as np
    path = _resolve(npz_path or MNIST_NPZ)
    if not os.path.exists(path):
        raise FileNotFoundError(f"MNIST 文件不存在: {path}")
    data = np.load(path)
    try:
        return data["x_test"]
    finally:
        data.close()


def save_error_images(errors, x_test, path=None, rows=None, cols=None):
    """
    把（已抽样好的）错误样本画成网格图并【存盘】（只 savefig，不 plt.show）：
      · 每页 rows × cols 张，标题给出 id / label / prediction / total_similarity；
      · 数量超过一页时自动分页：第 1 页 = path，之后为 <stem>_p2 / _p3 …；
      · path 为 None 时取模块参数 ERRORS_PNG；rows / cols 为 None 时取 PAGE_ROWS / PAGE_COLS。
    返回保存的图片路径列表；没有任何错误时返回 []。
    """
    if not errors:
        return []

    import matplotlib
    matplotlib.use("Agg")          # 只存盘、不弹窗（无头/批处理环境也能跑）
    import matplotlib.pyplot as plt

    rows = PAGE_ROWS if rows is None else max(1, int(rows))
    cols = PAGE_COLS if cols is None else max(1, int(cols))
    shown = list(errors)
    if not shown:
        return []

    per_page = rows * cols
    n_pages = int(math.ceil(len(shown) / per_page))

    path = _resolve(path or ERRORS_PNG)
    stem, ext = os.path.splitext(path)
    ext = ext or ".png"

    saved = []
    for page in range(n_pages):
        chunk = shown[page * per_page:(page + 1) * per_page]
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.3),
                                 dpi=100, squeeze=False)
        axes = axes.ravel()

        for ax, r in zip(axes, chunk):
            idx = int(r["id"]) if r["id"] is not None else -1
            if 0 <= idx < len(x_test):
                ax.imshow(x_test[idx], cmap="gray")
            else:
                ax.text(0.5, 0.5, f"id {idx}\nout of range",
                        ha="center", va="center", fontsize=8)
            ax.set_title(
                f"id={idx}  label={r['label']}\n"
                f"pred={r['prediction']}  total_similarity={r['total_similarity']:.3f}",
                fontsize=7, color="darkred", pad=2)
            ax.axis("off")

        # 隐藏本页多余子图
        for ax in axes[len(chunk):]:
            ax.axis("off")

        fig.suptitle(f"Misclassified MNIST samples — page {page + 1}/{n_pages} "
                     f"({len(shown)}/{len(errors)} errors shown)", fontsize=10)
        plt.tight_layout(pad=0.4)

        out = path if page == 0 else f"{stem}_p{page + 1}{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")   # 覆盖写盘
        plt.close(fig)
        saved.append(out)
    return saved


def evaluate(input_json=None, npz_path=None):
    """
    主流程：读取 Classification Results → 计算 Classification 准确率 →
    从错误样本里随机抽 MAX_ERROR_SAMPLES 条，把明细与网格图存盘
    （原 reflection.py 的功能，已合并到这里）；
    同时把准确率 + 每个 Label 的错分统计（数量 / 概率）写入
    tmp/VIC_evaluation.json（VIC Reasoning）。
    返回 dict：{"total", "correct", "accuracy", "errors", "sampled_errors",
                "errors_json", "error_images", "evaluation_json"}
      · errors         全部错误（只在内存里，不写盘）；
      · sampled_errors 随机抽出的那批（写 JSON / 存图用的就是它）。
    """
    in_path = _resolve(input_json or INPUT_JSON)
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"找不到 Classification Results JSON: {in_path}")

    # 先清掉上次的错误明细 / 错误图，保证输出只包含本次结果（覆盖语义）
    _clear_stale_error_outputs()

    records = build_classification(load_classification_results(in_path))
    n_total, n_correct, acc = classification_accuracy(records)
    errors = find_errors(records)
    sampled = sample_errors(errors)

    # VIC Reasoning：准确率（最上面）+ 每个 Label 的错分数量 / 概率（覆盖写盘）
    evaluation_json = save_evaluation_json(records)

    errors_json = None
    error_images = []
    if sampled:
        errors_json = save_errors_json(sampled, ERRORS_JSON)
        x_test = load_mnist_test_images(npz_path or MNIST_NPZ)
        error_images = save_error_images(sampled, x_test)

    return {"total": n_total,
            "correct": n_correct,
            "accuracy": acc,
            "errors": errors,
            "sampled_errors": sampled,
            "errors_json": errors_json,
            "error_images": error_images,
            "evaluation_json": evaluation_json}


if __name__ == "__main__":
    # 命令行可覆盖输入路径：python model_analysis/evaluation.py <VIC_classification_results.json> [mnist.npz]
    _in = sys.argv[1] if len(sys.argv) > 1 else INPUT_JSON
    _npz = sys.argv[2] if len(sys.argv) > 2 else MNIST_NPZ

    _res = evaluate(_in, _npz)

    # 评估输出：Classification 准确率（同时写入 tmp/VIC_evaluation.json）
    print(f"[evaluation] Classification 准确率: {_res['accuracy']:.2%} "
          f"({_res['correct']}/{_res['total']})")
    print(f"[evaluation] VIC Reasoning 分析: {_res['evaluation_json']}"
          f"（准确率 + 每个 Label 的错分数量/概率）")

    # Reflection 结果：只存盘，不显示（错误只随机抽一部分，看一眼即可）
    if _res["sampled_errors"]:
        print(f"[evaluation] 错误样本明细: {_res['errors_json']}"
              f"（随机 {len(_res['sampled_errors'])}/{len(_res['errors'])} 条）")
        for _p in _res["error_images"]:
            print(f"[evaluation] 错误样本图: {_p}")
    else:
        print("[evaluation] 没有分类错误，未生成错误样本图。")
