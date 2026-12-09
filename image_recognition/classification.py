# classification.py
# 【Classification Function】—— 纯函数库，不读取任何 JSON / 文件。
#
# 数据流位置（本模块是识别流水线的最后一步）：
#   Geometric Shape Detection → Rejection → Constraint Filtering（relations）
#   → Visual Similarity Measurement（Digit Recognition 自己的概率）
#   → Concept Matching（matching_function：Image ↔ Digit 的 matching_probability）
#   → Classification（本模块：多个 Digit 的 matching_probability → 取最大 → 分类结果）
#
# 【本模块做的事】（同一个 image，多个 multi-rule 定义 = 多个类别 / Digit）：
#   ① 把【同一个 image】用【不同的 multi-rule 定义】分别探测 + Matching 的结果收在一起
#      （每一项 = 一个类别的匹配结果，如 {"class": "digit_7_combined", "matching_probability": 0.86}）；
#   ② 在这些结果里取【matching_probability 最大】的那一项；
#   ③ 把它的类别（class）与概率（probability）作为该 image 的分类结果返回。
#   —— 只做 argmax，不做阈值判定（是否接受该分类由调用方自行决定）。
#
# 【输入为什么是“匹配结果”而不是“检测结果”】：
#   检测只回答“有没有找到对象”，Matching 才回答“找到的对象有多符合这条规则的语义”；
#   分类必须在 Matching 概率的同一尺度上比较不同类别，取最大才有意义。
#   因此传进来的概率必须是 CM 的 matching_probability
#   （matching_function 的返回值 = 该 multi-rule 各条 Single Rule 匹配概率的最大值
#     = Multi Rule Probability = Image ↔ Digit 的匹配概率），
#   而不是 Digit Recognition 自己的 visual_similarity_probability（覆盖率）。

import math

# ================================================================
# =====  可手动修改的参数（统一定义在 image_recognition/settings.py）  ==
# ================================================================
# 结果里“类别名”/“概率”可能用到的键名（按优先顺序），见 settings.py 的
# “classification.py” 段；这里 import 进本模块命名空间保持旧引用。
import image_recognition.recognition_settings as _settings

CLASS_NAME_KEYS = _settings.CLASS_NAME_KEYS
PROBABILITY_KEYS = _settings.PROBABILITY_KEYS


def _clip01(value):
    """把概率夹到 [0, 1]；非数值 / NaN / inf → 0.0（不让脏数据污染比较）。"""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _probability_of(value):
    """
    从“一项匹配结果”里取概率（float ∈ [0,1]）：
      · 数值 → 直接取（夹到 0~1）；
      · dict → 取 PROBABILITY_KEYS（matching_probability）；没有则看 "matching" 子结果
               （CM 结果里逐条 Single Rule 的摘要）；再没有 → 0.0；
      · [类别名, 概率] 这种两元组 → 取第 2 个；
      · 其它 / 缺失 → 0.0。
    """
    if isinstance(value, dict):
        for key in PROBABILITY_KEYS:
            if value.get(key) is not None:
                return _clip01(value[key])
        return _probability_of(value.get("matching"))
    if isinstance(value, (list, tuple)):
        return _probability_of(value[1]) if len(value) >= 2 else 0.0
    return _clip01(value)


def _name_of(item):
    """从“一项匹配结果”里取类别名（找不到 → None）。"""
    if isinstance(item, dict):
        for key in CLASS_NAME_KEYS:
            if item.get(key) is not None and str(item.get(key)):
                return item.get(key)
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return item[0]
    return None


def _items_of(matching_results):
    """
    把输入规整成“逐类别一项”的 list（三种写法都支持）：
      · dict 且自带概率字段 → 就是【单个结果】，包成一项；
      · dict 其它情况     → 视为 {类别名: 概率或该项结果}；
      · list / tuple       → 逐项（dict 或 [类别名, 概率]）。
    """
    if isinstance(matching_results, dict):
        if any(k in matching_results
               for k in PROBABILITY_KEYS + ("matching", "concept_matching")):
            return [matching_results]
        return list(matching_results.items())
    if isinstance(matching_results, (list, tuple)):
        return list(matching_results)
    return []


def classification_function(matching_results):
    """
    【Classification Function —— 多个 multi-rule 的匹配结果取最大概率，作为分类结果】

    ★ 输入：同一个 image 用【不同的 multi-rule 定义】（= 不同 Digit / 类别）分别做
      Multi Rule Detection + Concept Matching 得到的匹配结果，逐类别一项。
      ★ 这里的概率必须是【CM 的 matching_probability】
      （= matching_function 的 matching_probability
         = 该类别的各条 Single Rule 匹配概率的最大值
         = Multi Rule Probability = Image ↔ Digit 的匹配概率），
      不是 Digit Recognition 的 visual_similarity_probability（覆盖率）——
      只有同一尺度上的概率，取最大才有分类意义。

    参数：
      matching_results : 逐类别的匹配结果，三种写法都接受：
        ① list[dict]：每项含类别名 + 概率，例如
             [{"class": "digit_7_combined", "matching_probability": 0.86, "matching": {...}},
              {"class": "digit_1_combined", "matching_probability": 0.31}]
           类别名取 CLASS_NAME_KEYS 里第一个有值的键；multi_rule_detection_function 的
           返回可直接用（也可自行加 "class" / "name"）。
        ② dict {"类别名": 概率 或 该项结果}，例如 {"digit_7": 0.86, "digit_1": 0.31}；
        ③ list[[类别名, 概率], ...]（vic_main 的 predictions 写法）。

    返回 dict：
      {"stage": "classification",
       "class": 类别名,                    # ★ 分类结果（概率最大项；无输入 → None）
       "probability": float,               # ★ 该类别在 Matching 上的概率（无输入 → 0.0）
       "predictions": [[类别名, 概率], ...],  # 按概率降序（同概率保持输入顺序）
       "n_classes": int,                   # 参与比较的类别数
       "best_index": int,                  # 选中项在输入里的下标（-1 = 无输入）
       "matching": {...}|None,             # 选中项的原始结果（原样带回，便于追溯）
       "formula": str}                     # 取最大的口径说明
    说明：
      · 只做 argmax，【不做阈值判定】：概率再低也返回概率最大的类别；
      · 概率相同 → 保留【先出现的】那一项（稳定、可复现）；
      · 概率缺失 / 非法 → 记 0.0（不抛异常，便于批量跑数据）。
    """
    items = _items_of(matching_results)

    predictions = []
    for item in items:
        predictions.append([_name_of(item), _probability_of(item)])

    best_index = -1
    for i, (_name, prob) in enumerate(predictions):
        if best_index < 0 or prob > predictions[best_index][1]:
            best_index = i

    best_name = predictions[best_index][0] if best_index >= 0 else None
    best_prob = float(predictions[best_index][1]) if best_index >= 0 else 0.0
    # 按概率降序：sorted 是稳定排序 → 同概率时保持输入顺序。
    ordered = sorted(predictions, key=lambda p: p[1], reverse=True)
    return {"stage": "classification",
            "class": best_name,
            "probability": best_prob,
            "predictions": ordered,
            "n_classes": len(predictions),
            "best_index": best_index,
            "matching": items[best_index] if best_index >= 0 else None,
            "formula": ("classification = argmax_{class} P(class)，P(class) = "
                        "该 multi-rule 的 matching_probability（= 其各条 Single Rule 匹配概率的最大值"
                        " = Image ↔ Digit 的匹配概率）")}
