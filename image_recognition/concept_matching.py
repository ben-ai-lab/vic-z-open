# concept_matching.py
# 【Concept Matching（CM）】—— 纯函数库，不读取任何 JSON / 文件。
#
# 数据流位置：
#   Geometric Shape Detection → Rejection → Constraint Filtering（relations）
#   → Visual Similarity Measurement（Digit Recognition 自己的概率）
#   → Concept Matching（本模块：Image ↔ Digit 的匹配概率）
#   → Classification（classification.py：同一个 image 的多个 Digit 的匹配概率取最大）
#
# 【本模块的匹配入口只有一个：matching_function（Matching Function）】
#   （parse_single_rule / bind_detected_object_set / similarity_gaussian 等是它内部用的
#     工具函数——Step 1 解析配对、Step 2 角度相似度；不是额外的 Matching 函数。）
#   matching_function(multi_rule, rule_object_sets)
#     入参 ① multi_rule       = JSON 里的一个 multi-rule（= 一个 Digit）；
#                               它下面有多条【并列的】single rule。
#     入参 ② rule_object_sets = 与这些 single rule 【同序、等长】的列表；
#                               第 i 项 = 第 i 条 single rule 探测出的 Detected Object Sets。
#
#     计算（层级由小到大，顺序不可颠倒）：
#       ① 每个 Detected Object Set ↔ 【产生它的那条 single rule】→ Set 的匹配概率 P(Set)
#          （= α·Visual + (1-α)·Rule，见下面 Similarity Function 的说明）；
#       ② Single Rule Matching Probability P(rule) = 该条 single rule 的 P(Set) 取最大
#          （一条 rule 探测出 K 个 Set → K 个 P(Set) → 取最大的那个）；
#       ③ Multi Rule Probability = 各条 Single Rule 的 P(rule) 取最大。
#
#     为什么 ③ 就是 Image ↔ Digit 的匹配概率：
#       Multi Rule 与 Digit 是【一一对应】的（一个 multi-rule 就是一个 digit，见 JSON），
#       而 multi-rule 下面的各条 single rule 之间是【并列】关系（谁分高就用谁的），
#       所以“该 Digit 的匹配概率” = max over single rules = Multi Rule Probability。
#
#     ★ 整个流水线只用到两个概率，各自属于一个程序，名字不同、公式不同、不可混用：
#         · visual_similarity_probability —— Digit Recognition 自己的概率（Visual Similarity
#           Measurement 的覆盖率：对象点集覆盖原图前景点的比例）；
#         · matching_probability          —— CM 的匹配概率（本模块产出；classification 用这个）。
#       本模块的 matching_probability 就是 Image ↔ Digit 的匹配概率，不存在别的“CM 概率”。
#
# 【Similarity Function：Visual 与 Rule 两层，按 α 加权】
#   similarity = α · Visual Similarity + (1 - α) · Rule Similarity
#   α = CM_ALPHA（默认 0.8，超参数，可手改；也可在 matching_function(..., alpha=...) 覆盖）。
#   ★ 公式与 α 恒定：Rule Similarity 取什么值都不改变公式、也不改变 α
#     （没有 “P = Visual” 之类的特殊分支）。
#     · Visual Similarity —— 调用方（Visual Similarity Measurement）直接传入，∈[0,1]，
#                            本模块不重复计算（未传 → 0.0）；
#     · Rule Similarity   —— 本模块【单独计算】，∈[0,1]：
#         single rule 里有几个 Object 就算几个 Object 的 similarity（每个都 ∈[0,1]；
#         未检出的 Object 记 0.0），全部相加后除以 Object 个数 —— 这就是
#         “相加可能大于 1”的归一化（等价于 N 项的均值），结果仍是 0~1。
#   ★ Rule Similarity 的三种情形（见 _rule_similarity；默认值 = 1.0）：
#     ① 含 Arc / Line（连续相似度项）→ R = Σ ObjectSim / N（几何算出来的）；
#     ② 不含 Arc / Line（只有 Ellipse 等硬约束型 Object）→ 没有东西可连续计算：
#        全部配对（常规情形）= 1.0，有未配对项 = 配对数 / N；
#     ③ rule 没有任何 Object（退化配置）→ 无约束可违反 → R = 1.0。
#     ②③ 就是“没有东西可算 → 默认 1.0”，代入的仍是同一个 α 加权公式（α 不变）。
#   ★ no_warping_rules relation（零参数标记，**已从 Basic Concept Definitions 与
#     knowledge_base/ 全部 JSON 中移除，仅保留以兼容旧 JSON**）：
#     Rule Similarity 恒等于 1.0 → Total = α·Visual + (1-α)·1.0，公式与 α 都不变。
#   ★ 所有 Object 都用同一套 Rule Similarity 公式（不排除任何图形类型）：
#     · Arc / Line → Object Similarity 用 Super Gaussian：
#         g(x) = exp(-(|x - μ|/σ)^n)，μ = 区间中心、σ = span / CM_SIGMA_PER_RANGE、
#         n = CM_SUPER_GAUSSIAN_ORDER；再做端点映射：
#             sim = floor + (1 - floor) · (g - g_edge) / (1 - g_edge)
#         → 区间中心 = 1.0、区间端点 / 区间外 = floor = CM_MIN_SIMILARITY（0.1），
#           每项落在 [0.1, 1]，两端缓降而不是掉到 0。
#     · Ellipse / 其它 → position / radius / ellipse_opening_size / filled 已在探测
#       阶段作硬约束：配对成功（约束已通过）即 Object Similarity = 1.0，未配对 = 0.0。
#     → 整条 rule 只有 Ellipse 时 Rule Similarity = 1.0，P(Set) = α·Visual + (1-α)·1，
#       与其他 rule 用完全相同的公式，没有“P=Visual”的特殊分支。
#   ★ Super Gaussian 的参数同样是超参数：默认值在模块顶部（CM_SIGMA_PER_RANGE /
#     CM_SUPER_GAUSSIAN_ORDER），也可以在 matching_function(..., sigma_per_range=,
#     order=) 里按调用覆盖。
#   ★ 本模块【不做阈值判定】：返回的就是概率（不做 True/False 匹配结论）。
#   ★ 概率层级不变：P(Set) = 上式；P(rule) = max(P(Set))；Multi Rule = max(P(rule))，
#     逐层取 max 不会把 [0,1] 的概率推出区间。
#
# 【两侧必须成对，且来自同一条 single rule】
#   左边 Detected Object Sets：某一条 single rule 探测出来的对象点集
#                              （successfully_detected_object 产出、已过 Rejection /
#                               Constraint Filtering；每个 Set 含 rank / points / per_sub /
#                               n_success / n_total）。
#   右边 Single Rule         ：即 multi-rule 里【产生这些 Set 的那一个定义】
#                              （含 "single-rule" 文本、objects 各 Object 的 Properties、
#                               relations）。
#   ★ 第 i 条 rule 只与第 i 项 Set 配对：绝不交叉、绝不借用别的 rule 的 Set；
#     该条 rule 没有 Set → 它的 P(rule) = 0.0。
#
# 【内部两步】（都藏在 matching_function 里面，不是对外接口）
#   Step 1 —— Concept Pairing（parse_single_rule / bind_detected_object_set）：
#           把 single rule 解析成概念结构，把每个 Set 的 per_sub 按 order 绑定到概念里的
#           Object，得到“概念 Object ↔ 检出对象”的配对表。只做“对应”，不算概率。
#   Step 2 —— Set 的匹配概率（_set_matching_probability）：
#           在配对表之上逐个 Object 比较“概念要求 vs 实测性质”算 Object Similarity，
#           再合成 Rule Similarity（N 项求和 / N），最后与 Visual 按 α 加权成 P(Set)。
#
# 本模块只接收调用方（multi_rule_detection）传入的 multi-rule 与各条 rule 的 Set，
# 不做检测、不读文件。

import math
import re

import numpy as np

# ================================================================
# ==================  常量与基础工具  ============================
# ================================================================
# 支持的 Object 类型（与 basic_concepts.json / multi_rule_detection.KNOWN_OBJECTS 一致）。
OBJECT_TYPES = ("Line", "Ellipse", "Arc")
_TYPE_BY_LOWER = {t.lower(): t for t in OBJECT_TYPES}

# single-rule 文本里的对象别名（如 "Line_2" / "Arc_1"）：类型 + 序号。
_ALIAS_RE = re.compile(r"^([A-Za-z]+)_(\d+)$")
# relations 谓词调用（如 "inMiddle(Line_2, Line_3)"）。
_PREDICATE_CALL_RE = re.compile(r"^([A-Za-z_]\w*)\s*\((.*)\)$")
# single-rule 文本里子句之间的连接词（对象之间 AND；谓词与对象之间也是 AND）。
_RULE_CONJUNCTION_RE = re.compile(r"\s+AND\s+", re.IGNORECASE)
# relations 谓词的参数键名（按顺序）。
_PREDICATE_ARG_KEYS = ("obj_1", "obj_2", "obj_3")
# no_warping_rules：零参数 relation（★ 已弃用：概念已从 Basic Concept Definitions 与
# knowledge_base/ 全部 JSON 中移除，保留常量只为解析旧 JSON；语义见 _rule_similarity）。
NO_WARPING_RULES_PREDICATE = "no_warping_rules"
NO_WARPING_RULES_PREDICATE_COMPACT = "nowarpingrules"   # 分隔符省略写法
# 探测阶段实际使用的硬约束字段（含 basic_concepts.json 的 default 回退），
# 由调用方的 steps（object_detection 的返回合并而来）提供。
_DETECTION_SPEC_KEYS = ("position", "length_range", "angle_ranges",
                        "radius_range", "radius_mode",
                        "ellipse_opening_size_range", "opening_size_range",
                        "opening_direction", "filled")

# ================================================================
# ========  Similarity Function 超参数（统一定义在 settings 中）  ===
# ================================================================
# 见 image_recognition/recognition_settings.py 的 “concept_matching.py” 段；
# 这里 import 进本模块命名空间，便于按调用覆盖参数。
import image_recognition.recognition_settings as _settings

CM_ALPHA = _settings.CM_ALPHA
CM_SIGMA_PER_RANGE = _settings.CM_SIGMA_PER_RANGE
CM_SUPER_GAUSSIAN_ORDER = _settings.CM_SUPER_GAUSSIAN_ORDER
CM_MIN_SIMILARITY = _settings.CM_MIN_SIMILARITY


def _split_object_block(obj):
    """
    从一个 object 字典里解析出 (描述, Object 类型, Properties)：
      {"object description": "...", "Line"|"Ellipse"|"Arc": {<Properties>}}
    —— 与 multi_rule_detection.split_object_block 的判定口径一致（键名 = Object 名字）。
    未命中任何已知 Object → (描述, "", {})。
    """
    obj = obj if isinstance(obj, dict) else {}
    description = str(obj.get("object description") or obj.get("name") or "")
    for obj_type in OBJECT_TYPES:
        if obj_type in obj:
            block = obj.get(obj_type) or {}
            return description, obj_type, (block if isinstance(block, dict) else {})
    return description, "", {}


def _alias_from_description(description):
    """从描述里取对象别名（"top forward_slash Line_1" → "Line_1"）；没有则空串。"""
    for tok in str(description or "").split():
        m = _ALIAS_RE.match(tok)
        if m and _TYPE_BY_LOWER.get(m.group(1).lower()):
            return tok
    return ""


def _qualifiers_from_description(description, object_type):
    """
    从描述里取限定词（去掉 Object 类型名与别名）：
      "left_side short vertical Line_1" → ["left_side", "short", "vertical"]
    """
    quals = []
    type_l = str(object_type or "").lower()
    for tok in str(description or "").split():
        m = _ALIAS_RE.match(tok)
        if m and _TYPE_BY_LOWER.get(m.group(1).lower()):
            continue
        if type_l and tok.lower() == type_l:
            continue
        quals.append(tok)
    return quals


def split_single_rule(single_rule_text):
    """
    把 single-rule 文本按 AND 拆成子句列表（保持原文顺序）：
      "top forward_slash Line_1 AND ... AND inMiddle(Line_2, Line_3)"
      → ["top forward_slash Line_1", ..., "inMiddle(Line_2, Line_3)"]
    —— 空文本 / 非法输入 → []。
    """
    text = str(single_rule_text or "").strip()
    if not text:
        return []
    return [p.strip() for p in _RULE_CONJUNCTION_RE.split(text) if p.strip()]


def _parse_object_clause(clause):
    """
    解析一个【对象子句】："right_side vertical Line_3"
      → {"text", "object_type": "Line", "alias": "Line_3",
         "qualifiers": ["right_side", "vertical"]}
    """
    object_type, alias, qualifiers = "", "", []
    for tok in str(clause or "").split():
        m = _ALIAS_RE.match(tok)
        if m and _TYPE_BY_LOWER.get(m.group(1).lower()):
            object_type = object_type or _TYPE_BY_LOWER[m.group(1).lower()]
            alias = alias or tok
            continue
        canonical = _TYPE_BY_LOWER.get(tok.lower())
        if canonical:
            object_type = object_type or canonical
            continue
        qualifiers.append(tok)
    return {"text": str(clause or ""), "object_type": object_type,
            "alias": alias, "qualifiers": qualifiers}


def _parse_predicate_clause(clause):
    """
    解析一个【谓词子句】："inMiddle(Line_2, Line_3)" → ("inMiddle", ["Line_2", "Line_3"])；
    不是谓词调用（= 对象子句）→ None。
    """
    m = _PREDICATE_CALL_RE.match(str(clause or "").strip())
    if not m:
        return None
    refs = [a.strip() for a in m.group(2).split(",") if a.strip()]
    return m.group(1), refs


def _is_no_warping_rules(predicate):
    """判断一个 relation / 谓词名是否是 no_warping_rules（大小写、连字符、分隔符省略不敏感）。"""
    name = str(predicate or "").strip().lower().replace("-", "_")
    return name in (NO_WARPING_RULES_PREDICATE, NO_WARPING_RULES_PREDICATE_COMPACT)


def _steps_by_order(steps):
    """steps（object 探测结果列表）→ {order: step}（order 缺失时退回列表下标）。"""
    out = {}
    for i, st in enumerate(steps or []):
        if not isinstance(st, dict):
            continue
        try:
            order = int(st.get("order", i))
        except (TypeError, ValueError):
            order = i
        out.setdefault(order, st)
    return out


def _detection_spec(step):
    """
    取某个 object 在【探测阶段实际使用的硬约束】（object_detection 的返回合并进 step 的字段）：
      position（已换算成图像坐标：y 轴做过 1-v 翻转）、length_range / angle_ranges /
      radius_range / ellipse_opening_size_range / opening_size_range /
      opening_direction / filled ……（已含 basic_concepts.json 的 default 回退）。
    —— 与 concept 里的 properties（JSON 原样、常识坐标 y 向上）【分开保存】：
       Step 2 的概率匹配需要“规则要求的区间 vs 实测值”，两者都要，且坐标系不能混。
    step 缺省（没有对应探测结果）→ None。
    """
    if not isinstance(step, dict):
        return None
    spec = {k: step.get(k) for k in _DETECTION_SPEC_KEYS if k in step}
    return spec or None


# ================================================================
# ======  Step 1-a：把 Single Rule 解析成概念结构（配对右边） ======
# ================================================================
def parse_single_rule(single_rule, steps=None):
    """
    【解析 Single Rule —— 概率概念匹配的“右边（概念侧）”】

    single_rule 是 multi-rule 里的【一个定义】（也就是探测出这批 Detected Object Sets 的那条规则）：
      {
        "single-rule": "top forward_slash Line_1 AND ... AND inMiddle(Line_2, Line_3)",
        "objects": [{"object description": "...", "Line"|"Ellipse"|"Arc": {...}}, ...],
        "relations": [{"predicate": "inMiddle", "obj_1": "Line_2", "obj_2": "Line_3"}]
      }
    也允许直接传 single-rule 文本（str）；此时 objects 由 steps 复原（若 steps 可用）。

    参数：
      single_rule : dict（multi-rule 的一个定义）或 str（single-rule 文本）
      steps       : 该定义各 object 的探测结果（detect_object_by_properties 的返回列表），
                    可选；用于补出【探测时实际生效的硬约束】detection_spec。

    返回 concept dict：
      {"text": str,                     # single-rule 原文
       "objects": [ {...} ],            # 概念里的每个 Object（按定义顺序）
       "relations": [ {...} ],          # relations 谓词（引用已解析成 order）
       "no_warping_rules": bool,         # ★ 是否含 no_warping_rules（零参数 relation）
       "n_objects": int, "n_predicates": int,
       "issues": [str, ...]}            # 规则自身的解析问题（只记录、不中断）
    每个 object 条目：
      {"order": int,          # 定义顺序 = 探测顺序 = Set.per_sub 的 order（配对主键）
       "description": str,    # JSON 的 object description（该 Object 的完整描述）
       "object_type": str,    # "Line" / "Ellipse" / "Arc"
       "alias": str,          # single-rule 文本里的别名（"Line_2"）；没有 = ""
       "qualifiers": [str],   # 限定词（["top", "forward_slash"] 等）
       "properties": dict,    # JSON 原样的 Properties（常识坐标：y 向上）
       "detection_spec": dict|None,  # 探测时实际生效的硬约束（含 default 回退；
                                     #   position 已换算成图像坐标：y 轴 1-v 翻转）
       "text": str}           # 该 Object 在 single-rule 文本里的子句原文
    relations 条目：
      {"predicate": str, "refs": [str], "orders": [int], "text": str,
       <JSON 原样的谓词配置（如 "middle" / "axis" / "eps"）...>}
      ★ relation 的配置必须原样保留：constraint_filtering 的判定完全由 JSON 的
        "middle" / "axis" / "eps" 决定，解析层不能把它们丢掉。

    异常：relations 引用了定义中不存在的 object → raise ValueError
          （配置 bug；与 multi_rule_detection.constraint_filtering 的口径一致）。
    """
    issues = []
    # ① 统一成 dict 形态（允许直接传 single-rule 文本）
    if isinstance(single_rule, str):
        rule_node = {"single-rule": single_rule, "objects": [], "relations": []}
    elif isinstance(single_rule, dict):
        rule_node = single_rule
    else:
        rule_node = {}
        issues.append("single-rule-missing")
    text = str(rule_node.get("single-rule") or "")

    # ② 文本 → 对象子句 / 谓词子句（保持原文顺序）
    object_clauses, predicate_clauses = [], []
    for clause in split_single_rule(text):
        parsed = _parse_predicate_clause(clause)
        if parsed is not None:
            predicate_clauses.append(parsed)
        else:
            object_clauses.append(_parse_object_clause(clause))

    # ③ 概念对象列表：以 JSON 的 objects 为准（定义顺序 = 探测顺序）；
    #    缺失时退回用 steps 复原，保证“左边 Set / 右边 Rule”仍可配对。
    raw_objects = [o for o in (rule_node.get("objects") or []) if isinstance(o, dict)]
    if not raw_objects:
        steps_map = _steps_by_order(steps)
        if steps_map:
            issues.append("objects-from-steps")
            raw_objects = [
                {"object description": str(st.get("name") or st.get("description") or ""),
                 str(st.get("object_name") or st.get("object_type") or "Line"):
                     (st.get("properties") or {})}
                for _, st in sorted(steps_map.items())]
    if object_clauses and len(object_clauses) != len(raw_objects):
        issues.append(f"clause-object-count-mismatch:{len(object_clauses)}!={len(raw_objects)}")

    steps_map = _steps_by_order(steps)
    objects = []
    for order, raw in enumerate(raw_objects):
        description, object_type, properties = _split_object_block(raw)
        clause = object_clauses[order] if order < len(object_clauses) else {}
        objects.append({
            "order": order,
            "description": description,
            "object_type": object_type or str(clause.get("object_type") or ""),
            "alias": str(clause.get("alias") or "") or _alias_from_description(description),
            "qualifiers": (list(clause.get("qualifiers") or [])
                           or _qualifiers_from_description(description, object_type)),
            "properties": dict(properties),
            "detection_spec": _detection_spec(steps_map.get(order)),
            "text": str(clause.get("text") or description),
        })
        if not objects[-1]["object_type"]:
            issues.append(f"object-type-unresolved:order={order}")

    # ④ relations：以 JSON 为准，引用（obj_1/obj_2/obj_3）解析成对象 order
    raw_relations = [r for r in (rule_node.get("relations") or []) if isinstance(r, dict)]
    relations = []
    for item in raw_relations:
        predicate = str(item.get("predicate") or "").strip()
        refs = [item.get(k) for k in _PREDICATE_ARG_KEYS if item.get(k) is not None]
        orders = [_resolve_order(objects, r) for r in refs]
        bad_refs = [str(r) for r, o in zip(refs, orders) if o is None]
        if predicate and bad_refs:
            raise ValueError(
                f"Single Rule 的 relations 谓词 {predicate} 引用了定义中不存在的 object: "
                f"{bad_refs}；定义中的 object: {[o['description'] for o in objects]}")
        relation = {
            "predicate": predicate,
            "refs": refs,
            "orders": orders,
            "text": f"{predicate}({', '.join(str(r) for r in refs)})",
        }
        # ★ JSON 里的谓词配置（inMiddle 的 "middle" / "axis"、above / onLeft /
        #   inBetween 的 "eps" 等）原样保留；解析层不得丢弃，否则下游只能退回默认值，
        #   等于“JSON 配置没有生效”。
        for key, value in item.items():
            if key != "predicate" and key not in _PREDICATE_ARG_KEYS:
                relation[key] = value
        relations.append(relation)
    if predicate_clauses and not raw_relations:
        # 文本里有谓词、JSON 的 relations 却是空的 → 记录不一致（不擅自补约束）
        issues.append("relations-text-only")

    # ⑤ no_warping_rules：JSON relations 为准；文本里出现也认（保证文本-only 规则不被漏掉）。
    #    它是零参数 relation，不参与几何硬约束，只切换 Similarity 的计算公式。
    no_warping_rules = (
        any(_is_no_warping_rules(r.get("predicate")) for r in raw_relations)
        or any(_is_no_warping_rules(name) for name, _refs in predicate_clauses))

    return {"text": text,
            "objects": objects,
            "relations": relations,
            "no_warping_rules": bool(no_warping_rules),
            "n_objects": len(objects),
            "n_predicates": len(relations),
            "issues": issues}


# ================================================================
# ======  Step 1-b：把 Detected Object Set 绑定到概念里的 Object  ======
# ================================================================
def _entry_order(entry, fallback=-1):
    """取对象条目（概念对象 / per_sub 条目）的 order；缺失或非法值 → fallback。"""
    try:
        return int(entry.get("order", fallback))
    except (AttributeError, TypeError, ValueError):
        return fallback


def _resolve_order(objects, ref):
    """
    把 Single Rule 里的对象引用（relations 的 obj_1/obj_2/obj_3、别名或描述）
    解析成【概念对象的 order】。解析不到 → None。
    解析顺序（与 multi_rule_detection._resolve_object_order 同一口径，并额外支持别名）：
      ① 完整描述精确匹配（忽略大小写）；
      ② 描述里的词元匹配（"vertical_mid horizontal Line_2" 里的 "Line_2"）；
      ③ 别名精确匹配（single-rule 文本解析出的 alias，如 "Line_2"）；
      ④ 类型 + 序号（"Line_2" → 定义中第 2 个 Line）；
      ⑤ 该类型在定义中唯一时允许直接用类型名（"Arc"）。
    """
    if not objects or ref is None:
        return None
    ref_s = str(ref).strip()
    if not ref_s:
        return None
    ref_l = ref_s.lower()

    # ① 完整描述精确匹配
    for obj in objects:
        if str(obj.get("description") or "").lower() == ref_l:
            return obj.get("order")
    # ② 描述里的词元匹配
    for obj in objects:
        if ref_l in [t.lower() for t in str(obj.get("description") or "").split()]:
            return obj.get("order")
    # ③ 别名精确匹配
    for obj in objects:
        if str(obj.get("alias") or "").lower() == ref_l:
            return obj.get("order")
    # ④ 类型 + 序号
    m = _ALIAS_RE.match(ref_s)
    if m:
        type_l, index = m.group(1).lower(), int(m.group(2))
        same = [o.get("order") for o in objects
                if str(o.get("object_type") or "").lower() == type_l]
        if 1 <= index <= len(same):
            return same[index - 1]
    # ⑤ 该类型唯一时允许直接用类型名
    same = [o.get("order") for o in objects
            if str(o.get("object_type") or "").lower() == ref_l]
    if len(same) == 1:
        return same[0]
    return None


def _match_detected_by_ref(per_sub, obj):
    """
    【兜底绑定】该 Set 的 per_sub 里没有 order 对得上的条目时，
    用别名 / 描述在该 Set 内重新定位同一个 Object（顺序错乱时的健壮性兜底）。
    找不到 → None。
    """
    if not per_sub:
        return None
    views, by_order = [], {}
    for i, entry in enumerate(per_sub):
        if not isinstance(entry, dict):
            continue
        order = _entry_order(entry, i)
        description = str(entry.get("name") or "")
        views.append({"order": order,
                      "description": description,
                      "object_type": str(entry.get("object_name") or ""),
                      "alias": _alias_from_description(description)})
        by_order[order] = entry
    for ref in (obj.get("alias"), obj.get("description")):
        if not ref:
            continue
        order = _resolve_order(views, ref)
        if order is not None and order in by_order:
            return by_order[order]
    return None


def _detected_view(entry):
    """
    检出对象（Set.per_sub 的一个条目）→ 供配对 / 后续 Step 2 使用的视图：
      {"order", "description", "object_type", "detected", "n_object_points", "object_points",
       "endpoints", "ellipse_params", "opening_direction_deg"}
    —— 只做字段整理；object_points / endpoints / ellipse_params 均为原引用（不复制点集）。
    ★ 点集一律取 object_points（对象采样点 = Object 级判定的唯一口径）；
      RANSAC inlier 只是拟合证据，本模块【不读、不透传】，避免上层误用。
    """
    entry = entry if isinstance(entry, dict) else {}
    obj_pts = entry.get("object_points")
    n_obj = entry.get("n_object_points")
    if n_obj is None and obj_pts is not None:
        try:
            n_obj = len(obj_pts)
        except TypeError:
            n_obj = 0
    return {"order": _entry_order(entry),
            "description": str(entry.get("name") or ""),
            "object_type": str(entry.get("object_name") or ""),
            "detected": bool(entry.get("detected")),
            "n_object_points": int(n_obj or 0),
            "object_points": obj_pts,
            "endpoints": entry.get("endpoints"),
            "ellipse_params": entry.get("ellipse_params"),
            "opening_direction_deg": entry.get("opening_direction_deg")}


def bind_detected_object_set(det_object_set, concept):
    """
    【单个 Detected Object Set ↔ 概念（Single Rule）的绑定】—— Step 1 的核心动作。

    配对规则：
      · 主键 = order（定义顺序 = 探测顺序 = per_sub 的 order）：
        概念里第 i 个 Object ↔ 该 Set 中 order == i 的检出对象；
      · order 找不到时用别名 / 描述兜底（记 issue="order-mismatch"，仍算绑定成功）；
      · 仍找不到 → bound=False（概念侧的 Object 仍然记录，便于定位差异）；
      · 绑定后做一致性校验（Object 类型 / 描述），不一致只记 issue，不改绑定结果。

    返回 dict：
      {"rank": int,
       "n_declared": int,        # 本条 Single Rule 要求几个 Object
       "n_bound": int,           # 该 Set 里成功配对上的 Object 数
       "complete": bool,         # n_bound == n_declared（全部配对成功）
       "issues": [str],          # 各 pair 的 issue（order-mismatch / object-type-mismatch ...）
       "pairs": [{"order", "concept", "detected", "bound", "issue", "n_object_points"}],
       "object_set": 原 Set}     # 后续 Step 2 直接取 points / per_sub
    """
    det_object_set = det_object_set if isinstance(det_object_set, dict) else {}
    per_sub = list(det_object_set.get("per_sub") or [])
    by_order = {}
    for i, entry in enumerate(per_sub):
        by_order.setdefault(_entry_order(entry, i), entry)

    pairs = []
    for obj in (concept or {}).get("objects", []):
        entry = by_order.get(obj.get("order"))
        issue = None
        if entry is None:
            entry = _match_detected_by_ref(per_sub, obj)
            if entry is not None:
                issue = "order-mismatch"
        if entry is None:
            pairs.append({"order": obj.get("order"), "concept": obj,
                          "detected": None, "bound": False,
                          "issue": "object-not-found-in-set", "n_object_points": 0})
            continue
        # 一致性校验（只记录 issue，不影响绑定结果）
        concept_type = str(obj.get("object_type") or "").lower()
        detected_type = str(entry.get("object_name") or "").lower()
        if concept_type and detected_type and concept_type != detected_type:
            issue = issue or "object-type-mismatch"
        elif str(obj.get("description") or "").lower() != str(entry.get("name") or "").lower():
            issue = issue or "description-mismatch"
        view = _detected_view(entry)
        pairs.append({"order": obj.get("order"), "concept": obj,
                      "detected": view, "bound": True, "issue": issue,
                      "n_object_points": view["n_object_points"]})

    n_declared = len(pairs)
    n_bound = sum(1 for p in pairs if p["bound"])
    return {"rank": det_object_set.get("rank", -1),
            "n_declared": n_declared,
            "n_bound": n_bound,
            "complete": bool(n_declared > 0 and n_bound == n_declared),
            "issues": [p["issue"] for p in pairs if p["issue"]],
            "pairs": pairs,
            "object_set": det_object_set}


# ================================================================
# ======  Step 2：Probability Matching（概率匹配）  ==============
# ================================================================
# 对应关系已在 Step 1 建好（pairs：概念 Object ↔ 检出对象）。本段的职责只有一个：
#   把“概念要求的角度区间”变成 Similarity Gaussian，把“检出对象的实测角度”代进去，
#   得到每一项的相似度，再按公式合成该 Set 的匹配概率。
# 只做概率，不做检测、不读文件（区间来自 concept 的 detection_spec / properties）。


def _as_range(value):
    """把 [lo, hi] 形态的区间 → (float, float)；无法解析 → None。"""
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _range_list(value):
    """
    角度区间（规范成 [(lo, hi), ...]）：
      · 单个区间 [lo, hi]           → [(lo, hi)]
      · 区间列表 [[lo,hi], [lo,hi]] → 原样（探测阶段是“任一区间命中即可”）
      · None / 无法解析             → []
    """
    one = _as_range(value)
    if one is not None:
        return [one]
    out = []
    for item in (value if isinstance(value, (list, tuple)) else []):
        rng = _as_range(item)
        if rng is not None:
            out.append(rng)
    return out


def _ring_delta(x, mu, period):
    """环形角度差：x 相对 mu 的最近等价角（∈ (-period/2, period/2]）。"""
    return ((float(x) - float(mu) + period / 2.0) % period) - period / 2.0


def _clip01(value):
    """把概率 / 相似度夹到 [0,1]；None / 非数值 → 0.0。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _super_gaussian(delta, sigma, order=None):
    """
    Super Gaussian 形状函数：exp(-(|Δ|/σ)^n)，默认 n = CM_SUPER_GAUSSIAN_ORDER（3）。
      · n = 2 → 普通高斯（顶部较尖、尾部平滑）；
      · n = 3 → 略平顶 + 较缓肩部（默认：两端下降不急不缓）；
      · n = 4 → 超高斯（平顶 + 陡肩：区间内更“宽容”，越界衰减更快）。
    order 可覆盖默认阶数（超参数）。
    返回 [0, 1] 的原始形状值（未做端点映射）。
    """
    n = CM_SUPER_GAUSSIAN_ORDER if order is None else float(order)
    z = abs(float(delta)) / float(sigma)
    return float(math.exp(-(z ** n)))


def similarity_gaussian(x, lo, hi, period=None, sigma_per_range=None, order=None):
    """
    【Similarity Gaussian（Super Gaussian）—— Object Similarity 的计算方法】

    把 Single Rule 里【标准对象的角度区间】[lo, hi] 变成相似度函数：
      · μ = 区间中心；
      · σ = span / CM_SIGMA_PER_RANGE（默认 3 —— 区间半宽 = 1.5σ；
        比原来的 span/4 更宽，中心附近的高相似度区域更大）；
      · 形状用 Super Gaussian：g(d) = exp(-(|d|/σ)^n)，n = CM_SUPER_GAUSSIAN_ORDER（默认 3）
        （n = 2 普通高斯；n = 3 略平顶 + 较缓肩部；n = 4 平顶 + 陡肩）；
      · 再把【区间端点】映射到下限 floor = CM_MIN_SIMILARITY（默认 0.1）：
            rel = (g(d) - g_edge) / (1 - g_edge)，g_edge = g(区间半宽)；
            rel 夹到 [0, 1]；similarity = floor + (1 - floor) · rel。
        → 区间中心 = 1.0；区间端点 = 0.1；区间外 = 0.1。
    —— “开口方向相同并不意味着完全相似”：同一区间内，越靠近中心越相似；
       每项落在 [0.1, 1]，与 Visual Similarity 同一尺度，α 加权才公平；
       两端缓降而不是直接掉到 0，避免一个轻微越界就把整条 Rule 拉得很低。

    period 不为 None 时按【环形角度】比较（Line 用 180°，Arc 用 360°）：
      · 跨 0° 的区间（如 Arc 的 [295, 85]，等价于旧写法 [-65, 85]；Line 的 [135, 45]）
        用最近等价角，结果正确；
      · 跨度 >= period（如 any=[0,360]）视为“不做方向限制” → 相似度 1.0。

    参数：
      x              : 检出对象的角度（实测值）；None / 非数值 → similarity=None
      lo, hi         : 概念侧标准区间（度）
      period         : 环形周期的度数；None = 不做环形处理
      sigma_per_range: 覆盖 CM_SIGMA_PER_RANGE（σ = span / 该值；越大越宽容）
      order          : 覆盖 CM_SUPER_GAUSSIAN_ORDER（Super Gaussian 阶数 n）
    返回 dict（含中间量，便于定位为什么是这个相似度）：
      {"similarity": float|None, "range": (lo,hi), "mu": float, "sigma": float,
       "span": float, "delta": float, "z": float, "period": float|None,
       "order": float, "edge": float|None, "floor": float,
       "unrestricted": bool}
    """
    n = CM_SUPER_GAUSSIAN_ORDER if order is None else float(order)
    k = CM_SIGMA_PER_RANGE if sigma_per_range is None else float(sigma_per_range)
    if k <= 0.0:                            # 非法超参数 → 回退默认，避免除零
        k = CM_SIGMA_PER_RANGE
    floor = _clip01(CM_MIN_SIMILARITY)
    out = {"similarity": None, "range": None, "mu": None, "sigma": None,
           "span": None, "delta": None, "z": None, "period": period,
           "order": n, "edge": None, "floor": floor,
           "unrestricted": False}
    rng = _as_range((lo, hi))
    if rng is None:
        return out
    lo_f, hi_f = rng
    if period is None and hi_f < lo_f:      # 配置写反 → 视为同一个区间
        lo_f, hi_f = hi_f, lo_f
    out["range"] = (lo_f, hi_f)

    full = float(period) if period else 360.0
    span = (hi_f - lo_f) % float(period) if period else (hi_f - lo_f)
    if period and span == 0.0:
        # lo == hi：写成整圈（如 any=[0,360]）视为不限制，否则是单点约束
        span = float(period) if (lo_f % period == 0.0 and hi_f % period == 0.0) else 0.0
    if span >= full - 1e-6:                 # “any” → 不做方向限制
        out.update(similarity=1.0, span=span, unrestricted=True)
        return out

    sigma = span / k                        # k=3 → 半宽 = 1.5σ（σ 更大 → 曲线更宽）
    mu = lo_f + span / 2.0
    if period:
        mu = mu % float(period)
    if sigma <= 1e-9:                       # 退化区间（单点约束）：用整圈尺度兜底
        sigma = full / k
    half = max(span / 2.0, sigma)           # 区间半宽（单点区间 → 用兜底 σ）
    edge = _super_gaussian(half, sigma, order=n)   # 区间端点处的原始值 → 映射 floor 的基准
    out.update(mu=mu, sigma=sigma, span=span, edge=edge)
    if x is None:
        return out
    try:
        x_f = float(x)
    except (TypeError, ValueError):
        return out
    delta = _ring_delta(x_f, mu, period) if period else (x_f - mu)
    z = abs(delta) / sigma
    g = _super_gaussian(delta, sigma, order=n)
    rel = (g - edge) / (1.0 - edge) if edge < 1.0 else 0.0
    rel = 0.0 if rel < 0.0 else (1.0 if rel > 1.0 else rel)
    sim = floor + (1.0 - floor) * rel                        # 端点 → floor、中心 → 1
    out.update(similarity=_clip01(sim), delta=delta, z=z)
    return out


def _angle_center(value, period):
    """
    角度值 → 中心值：拿到区间（[lo,hi] / (lo,hi)）取其中点，拿到单值直接归一。
    period 不为 None 时按环形取中点（跨 0° 正确）。
    """
    rng = _as_range(value)
    if rng is not None and not isinstance(value, (int, float)):
        lo, hi = rng
        if period:
            span = (hi - lo) % float(period) or float(period)
            return (lo + span / 2.0) % float(period)
        return (lo + hi) / 2.0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return (v % float(period)) if period else v


def _line_angle_deg(endpoints=None, points=None):
    """
    实测直线的【倾角（走向角）】：y 向上、逆时针，归一到 [0, 180)（直线无首尾，θ ≡ θ+180）。
    与 line_detection.line_orientation_deg 完全同口径：a = degrees(arctan2(-vy, vx)) % 180。
      · 优先用候选端点 endpoints（Line 候选一定有 endpoints，端点来自 ±band 投影极值）；
        ★ endpoints 实际有两种写法，必须都接受：
            - 扁平四元组 (x0, y0, x1, y1) —— line_detection 候选的【生产格式】；
            - 嵌套 [[x0, y0], [x1, y1]] —— 旧测试 / 兼容格式。
          以前只按嵌套解包，真实的扁平四元组会 unpack 失败并【静默退回 PCA】，
          使 CM 的 Line 角度与检测器拟合直线的角度不一致（本次回归修复）。
      · 端点缺失（或退化成零长度）→ 用【object_points（对象采样点）】的主方向（PCA 兜底）——
        仍是 Object 口径；不再回退 RANSAC inlier（inlier 只是拟合证据）；
      · 都不可用 → None。
    """
    vx = vy = None
    if endpoints is not None:
        try:
            ep = np.asarray(endpoints, dtype=float)
            if ep.shape == (2, 2):
                (x0, y0), (x1, y1) = ep
            elif ep.size == 4:
                x0, y0, x1, y1 = ep.reshape(-1)
            else:
                raise ValueError
            vx, vy = float(x1) - float(x0), float(y1) - float(y0)
        except (TypeError, ValueError):
            vx = vy = None
    zero_len = vx is not None and abs(vx) < 1e-12 and abs(vy) < 1e-12
    if (vx is None or zero_len) and points is not None:
        try:
            pts = np.asarray(points, dtype=float).reshape(-1, 2)
        except (TypeError, ValueError):
            pts = None
        if pts is not None and len(pts) >= 3:
            cen = pts - pts.mean(axis=0)
            vals, vecs = np.linalg.eigh(cen.T @ cen)
            v = vecs[:, int(np.argmax(vals))]
            vx, vy = float(v[0]), float(v[1])
    if vx is None or (abs(vx) < 1e-12 and abs(vy) < 1e-12):
        return None
    return float(math.degrees(math.atan2(-vy, vx)) % 180.0)


def _best_gaussian(x, ranges, period, sigma_per_range=None, order=None):
    """
    多区间（探测阶段“任一区间命中即可”）→ 取相似度最高的那一个区间的高斯结果。
    区间列表为空 → 视为 any=[0, 360]。
    sigma_per_range / order 透传给 similarity_gaussian（超参数覆盖）。
    """
    ranges = list(ranges or []) or [(0.0, 360.0)]
    best = None
    for (lo, hi) in ranges:
        g = similarity_gaussian(x, lo, hi, period=period,
                                sigma_per_range=sigma_per_range, order=order)
        key = -1.0 if g["similarity"] is None else g["similarity"]
        if best is None or key > best[0]:
            best = (key, g)
    return best[1]


def _object_similarity(pair, sigma_per_range=None, order=None):
    """
    【Step 2 —— 单个 Object 的相似度】概念要求（Single Rule）vs 实测值：

      · Arc  → 【开口方向项】标准区间 = detection_spec["opening_direction"]
               （探测时实际生效的硬约束，含 basic_concepts.json 的 default 回退；
                数学角、y 向上、[0,360) 环形；跨 0° 用 lo > hi，如 [295,85]）；
               实测值 = 检出弧的开口方向 opening_direction_deg（[0,360)）。
               Similarity Gaussian（Super Gaussian，period = 360°，
               输出 [0.1,1]：中心 1.0 / 端点 0.1 / 区间外 0.1）。
      · Line → 【倾角项】标准区间 = detection_spec["angle_ranges"]（走向角，[0,180) 环形，
               跨 0° 用 lo > hi，如 [135,45]；多个区间取相似度最高者）；
               实测值 = 检出直线的走向角（[0,180)，端点优先，object_points 主方向兜底）。
               Similarity Gaussian（Super Gaussian，period = 180°，
               输出 [0.1,1]：中心 1.0 / 端点 0.1 / 区间外 0.1）。
      · Ellipse / 其它 → 【硬约束型 Object】：position / radius /
               ellipse_opening_size / filled 已在探测阶段作硬约束；配对成功说明这些
               约束已经通过，因此 Object Similarity = 1.0（未配对 = 0.0）。它和其他
               Object 一样进入 Rule Similarity 的分子 / 分母；整条 rule 只有 Ellipse
               时 Rule Similarity = 1.0，而不是走 P = Visual 的特例。

    区间来源优先级：detection_spec（探测生效值）> properties（JSON 原样）。
    sigma_per_range / order 透传给 Super Gaussian（超参数覆盖，默认取模块常量）。

    返回 dict：
      {"order", "description", "object_type", "term": "arc"|"line"|"ellipse"|None,
       "similarity": float|None,      # None = 该类型没有连续相似度项
       "reason": str,                 # 为什么是这个值 / 为什么不可用
       "required": {...},             # 概念侧标准区间
       "measured": {...},             # 实测值
       "gaussian": {...}}             # similarity_gaussian 的中间量
    """
    concept = pair.get("concept") or {}
    det = pair.get("detected") or {}
    object_type = str(concept.get("object_type") or det.get("object_type") or "")
    out = {"order": concept.get("order"),
           "description": concept.get("description", ""),
           "object_type": object_type,
           "term": {"Arc": "arc", "Line": "line", "Ellipse": "ellipse"}.get(object_type),
           "similarity": None,
           "reason": "",
           "required": None,
           "measured": None,
           "gaussian": None}

    # 未配对（该 rank 没检出这个 Object）→ 该项记 0.0（最差），仍计入所属项
    if not pair.get("bound") or not det:
        out["similarity"] = 0.0
        out["reason"] = "object-not-detected"
        return out

    # 硬约束型 Object（Ellipse 等）：没有连续角度可算，但探测阶段已强制检查
    # position / radius / ellipse_opening_size / filled；配对成功 = 这些约束已通过。
    # 记 1.0，使所有 Object 类型都进入同一套 Rule Similarity 求和 / 求均值公式。
    if object_type not in ("Arc", "Line"):
        out["similarity"] = 1.0
        out["reason"] = "hard-constraints-satisfied"
        return out

    spec = concept.get("detection_spec") or {}
    props = concept.get("properties") or {}
    if object_type == "Arc":
        ranges = (_range_list(spec.get("opening_direction"))
                  or _range_list(props.get("opening_direction")))
        x = _angle_center(det.get("opening_direction_deg"), period=360.0)
        period, key, default = 360.0, "opening_direction", (0.0, 360.0)
    else:
        ranges = (_range_list(spec.get("angle_ranges"))
                  or _range_list(props.get("angle")))
        x = _line_angle_deg(det.get("endpoints"), det.get("object_points"))
        period, key, default = 180.0, "angle_ranges", [(0.0, 180.0)]

    out["required"] = {key: [list(r) for r in (ranges or default)]}
    out["measured"] = {"value": x}
    if x is None:
        out["reason"] = "no-measurement"
        return out

    g = _best_gaussian(x, ranges or default, period,
                       sigma_per_range=sigma_per_range, order=order)
    out["gaussian"] = g
    out["similarity"] = g["similarity"]
    out["reason"] = ("unrestricted" if g["unrestricted"] else "gaussian")
    return out


# ================================================================
# ======  Rule Similarity：三种情形与「默认值 = 1.0」  ===========
# ================================================================
# 口径（2026-12-05 明确，替代已移除的 no_warping_rules）：Rule Similarity 只有
# 「rule 里存在可连续计算的项」时才由几何决定，其余情形一律取默认值 1.0：
#   ① 含 Arc / Line（连续相似度项 = 角度 Super Gaussian）
#        → R = Σ ObjectSim / N（N = rule 的 Object 数；未配对 / 实测缺失按 0.0 计入）；
#   ② 不含 Arc / Line（rule 只有 Ellipse 等硬约束型 Object）
#        → 没有可连续计算的东西：全部配对（常规情形）= 1.0，
#          有未配对项（Set 不完整）= 配对数 / N（不让“少了一个对象反而更高分”）；
#   ③ rule 连一个 Object 都没有（退化配置）
#        → 无约束可违反 → R = 1.0（默认值）。
# ②③ 都落到默认值 1.0，因此 Total Similarity 的公式与 α 完全不需要改：
#   P(Set) = α · Visual + (1 - α) · Rule Similarity     （α = CM_ALPHA = 0.8）
# ★ 判断“有没有连续项”的依据必须与 _object_similarity 的分支一致：那里用
#   `object_type not in ("Arc", "Line")` 判硬约束型，这里用同一个元组。
_CONTINUOUS_OBJECT_TYPES = ("Arc", "Line")

# Rule Similarity 的默认值（没有任何东西可计算时）。
_DEFAULT_RULE_SIMILARITY = 1.0


def _rule_similarity(objects):
    """按上面 ①②③ 的口径把逐 Object 相似度合成 Rule Similarity。

    参数：
      objects : _object_similarity() 的返回值列表（顺序 = rule 里 Object 的顺序；
                未配对的 Object 已在 _object_similarity 里记 similarity=0.0 / reason=object-not-detected）

    返回 dict：
      {"rule_similarity": float,          # ∈[0,1]；②③ 情形可能等于默认值 1.0
       "source": "continuous-objects"     # ① 由几何算出来（含 Arc / Line）
              | "hard-constraints-only"   # ② 只有硬约束型 Object（全部配对 → 1.0）
              | "degenerate-rule",        # ③ rule 没有任何 Object → 默认 1.0
       "n_objects": int,                  # = N（Rule Similarity 的分母）
       "n_continuous": int}               # 连续项（Arc / Line）的个数；0 → source=②

    ★ 三种情形用的都是同一个 Total 公式、同一个 α（本函数只产出 R，不碰 α）。
    """
    items = [0.0 if o.get("similarity") is None else _clip01(o["similarity"])
             for o in objects]
    n_continuous = sum(1 for o in objects
                       if str(o.get("object_type") or "") in _CONTINUOUS_OBJECT_TYPES)

    # ③ 退化配置：rule 里没有任何 Object → 没有东西可计算 → 默认值 1.0。
    if not items:
        return {"rule_similarity": _DEFAULT_RULE_SIMILARITY,
                "source": "degenerate-rule",
                "n_objects": 0,
                "n_continuous": 0}

    # ① ② 统一是 Σ / N：含连续项时是几何均值；只剩硬约束项时每项只能是 0 / 1，
    #    全部配对即 1.0（= 默认值），有未配对项则按 配对数 / N 折算。
    source = "continuous-objects" if n_continuous else "hard-constraints-only"
    return {"rule_similarity": sum(items) / len(items),
            "source": source,
            "n_objects": len(items),
            "n_continuous": n_continuous}


# ================================================================
# ======  Step 2：Set 的匹配概率（Similarity Function）  ========
# ================================================================
# 对应关系已在 Step 1 建好（pairs：概念 Object ↔ 检出对象）。本段的职责：
#   ① 逐 Object 算 Object Similarity（Arc/Line = Super Gaussian；Ellipse 等硬约束型 = 1/0）；
#   ② Rule Similarity = Σ Object Similarity / Object 个数（0~1；除 N 就是归一化）；
#   ③ P(Set) = α·Visual + (1-α)·Rule Similarity（α = CM_ALPHA，可按调用覆盖）；
#      ★ Rule Similarity 的三情形（含“没有东西可算 → 默认 1.0”）见 _rule_similarity；
#      ★ 兼容旧 JSON：含 no_warping_rules 的 rule → Rule Similarity 恒等于 1.0，
#        Total 仍为 α·Visual + (1-α)·Rule Similarity（α 仍生效）。
#   ★ 所有 Object 都进同一套公式，不排除 Ellipse；纯 Ellipse rule 的 Rule Similarity = 1.0；
#     Visual 与 Rule 同一尺度（都 0~1），α 加权后仍是 0~1；
#     对外接口（matching_function）与概率层级（Set → Single Rule → Multi Rule）不变。
def _set_matching_probability(bound_set, visual_probability=None, alpha=None,
                              sigma_per_range=None, order=None,
                              no_warping_rules=False):
    """
    【Step 2 —— 单个 Detected Object Set 的匹配概率 P(Set)】

        Object Similarity_i = Arc/Line: Super Gaussian(概念区间, 实测值) ∈ [0.1,1]
                              Ellipse 等: 1.0（硬约束已通过）/ 0.0（未配对）
        Rule Similarity     = (Σ_i Object Similarity_i) / N            ∈ [0,1]（N = Object 数）
        P(Set)              = α·Visual + (1 - α)·Rule Similarity       ∈ [0,1]

      ★ Rule Similarity 的三种情形（由 _rule_similarity 判定，返回值 source 写明是哪种）：
        ① 含 Arc / Line（连续相似度项）→ R = Σ ObjectSim / N（由几何算出来的）；
        ② 不含 Arc / Line（只剩 Ellipse 等硬约束型 Object）→ 没有东西可连续计算：
           全部配对（常规情形）即 R = 1.0；有未配对项则 R = 配对数 / N；
        ③ rule 没有任何 Object（退化配置）→ 无约束可违反 → R = 1.0（默认值）。
        ②③ 就是“没有东西可算 → 默认 1.0”，代入的仍是同一个 α 加权公式（α 不变）。
      ★ 兼容旧 JSON：该 rule 含 no_warping_rules relation 时（零参数标记，概念已移除）
            Rule Similarity 直接置 1.0
        —— Total Similarity 仍用上面的 α 加权公式（α 仍然生效），
           即 P(Set) = α·Visual + (1-α)·1.0；公式与 α 都不改变。

      · Visual = Visual Similarity Measurement 给【这个 Set】的概率（未传 → 0.0）；
      · N = 该 single rule 里的 Object 个数（rule 有几个就算几个，包含 Ellipse；
        多项相加可能 >1，所以除以 N 归一化回 0~1）；
      · 某个 Object 未配对 / 实测值缺失 → 它的 Object Similarity 记 0.0（仍占分母，
        避免“少了一个对象反而更高分”）；
      · Ellipse 等硬约束型 Object 在配对成功时记 1.0，和 Arc/Line 一样进分子 / 分母；
        因此整条 rule 只有 Ellipse 时 Rule Similarity = 1.0（情形 ②），P(Set) 仍走统一公式；
      · rule 没有任何 Object（退化配置）时没有可违反的约束，Rule Similarity = 1.0（情形 ③）；
      · α 默认 CM_ALPHA = 0.8（超参数，可手改 / 按调用覆盖）。

    ★ Arc/Line 的连续项是开口方向（period 360°）与走向角（period 180°）；
      position、length、radius、ellipse 参数、filled 等仍在探测阶段作硬约束；
      relations 谓词也仍是硬过滤（均未进入连续分数）。

    参数：
      bound_set          : bind_detected_object_set 的返回（含 pairs / complete / rank）
      visual_probability : Visual Similarity Measurement 给【这个 Set】的概率
                           （也接受该项的明细 dict，取 "probability"，缺省取 "visual_similarity"）
      alpha              : 覆盖 CM_ALPHA（Visual 的权重；Rule 的权重 = 1 - alpha）
      sigma_per_range    : 覆盖 CM_SIGMA_PER_RANGE（Super Gaussian 的 σ = span / 该值）
      order              : 覆盖 CM_SUPER_GAUSSIAN_ORDER（Super Gaussian 阶数 n）
      no_warping_rules   : （兼容旧 JSON）该 rule 是否含 no_warping_rules relation；
                           True → Rule Similarity 直接置 1.0（Total 仍为 α·Visual + (1-α)·1.0，
                           公式与 α 不变）。新 JSON 已不再使用该标记。
    返回 dict：
      {"rank", "matching_probability", "visual_similarity", "rule_similarity", "alpha",
       "alpha_applied", "no_warping_rules", "rule_similarity_source", "formula",
       "terms": {"visual","arc","line","ellipse"}, "rule_object_similarities": [float],
       "objects": [逐 Object 明细], "complete", "n_terms", "n_rule_objects"}
      —— matching_probability 就是该 Set 的匹配概率 P(Set)（∈[0,1]，不做阈值判定）；
         terms 里的 arc / line / ellipse 是分组均值（仅诊断；Rule Similarity 用逐 Object 的均值）。
         rule_similarity_source 取 "continuous-objects" / "hard-constraints-only" /
         "degenerate-rule" / "no-warping-rules-legacy"，说明 R 是算出来的还是默认值 1.0。
         no_warping_rules=True 时 rule_similarity 恒为 1.0，alpha 仍生效（alpha_applied=True）。
    """
    alpha = _clip01(CM_ALPHA if alpha is None else alpha)
    if isinstance(visual_probability, dict):
        visual = visual_probability.get("probability",
                                        visual_probability.get("visual_similarity"))
    else:
        visual = visual_probability
    visual = _clip01(visual)

    objects = [_object_similarity(p, sigma_per_range=sigma_per_range, order=order)
               for p in (bound_set.get("pairs") or [])]

    # Rule Similarity：见 _rule_similarity（三种情形：① 几何均值；② 只剩硬约束型
    # Object；③ 退化 rule → 默认 1.0）。所有 Object 都取一项，求和后除以 N（含 Ellipse）。
    #   · Arc/Line → Super Gaussian（未配对 / 实测值缺失按 0.0 计入）；
    #   · Ellipse 等硬约束型 → 配对成功 1.0、未配对 0.0；
    #   · 没有任何 Object 的退化 rule → 无约束可违反，Rule Similarity = 1.0（默认值）。
    groups = {"arc": [], "line": [], "ellipse": []}
    rule_items = []
    for o in objects:
        sim = 0.0 if o["similarity"] is None else _clip01(o["similarity"])
        if o["term"] in groups:
            groups[o["term"]].append(sim)
        rule_items.append(sim)
    rs = _rule_similarity(objects)
    rule_similarity = rs["rule_similarity"]
    rule_similarity_source = rs["source"]

    terms = {"visual": visual}
    for k in ("arc", "line", "ellipse"):
        terms[k] = (sum(groups[k]) / len(groups[k])) if groups[k] else None

    # Total Similarity 公式始终为：P(Set) = α·Visual + (1-α)·Rule Similarity（α 生效）。
    # ★ 兼容旧 JSON 的 no_warping_rules：Rule Similarity 直接置 1.0，
    #   即 P(Set) = α·Visual + (1-α)·1.0；公式与 α 均不变。
    if no_warping_rules:
        rule_similarity = 1.0
        rule_similarity_source = "no-warping-rules-legacy"
        formula = ("P(Set) = α·Visual + (1-α)·1.0"
                   "（no_warping_rules：Rule Similarity 恒等于 1.0，α 仍生效）")
    else:
        formula = "P(Set) = α·Visual + (1-α)·RuleSimilarity"
    probability = alpha * visual + (1.0 - alpha) * rule_similarity

    return {"rank": bound_set.get("rank", -1),
            "matching_probability": _clip01(probability),
            "visual_similarity": visual,
            "rule_similarity": rule_similarity,
            "alpha": alpha,
            "alpha_applied": True,
            "no_warping_rules": bool(no_warping_rules),
            "rule_similarity_source": rule_similarity_source,
            "formula": formula,
            "terms": terms,
            "rule_object_similarities": rule_items,
            "objects": objects,
            "complete": bool(bound_set.get("complete")),
            "n_terms": sum(1 for k in ("visual", "arc", "line", "ellipse")
                           if terms[k] is not None),
            "n_rule_objects": len(rule_items)}


# ================================================================
# ==========  一条 single rule 的匹配（内部：Single Rule 层）  ======
# ================================================================
def _single_rule_matching(rule, object_sets, steps=None, visual_probabilities=None,
                          rule_index=0, alpha=None, sigma_per_range=None, order=None):
    """
    【一条 single rule 的匹配 —— Single Rule Matching Probability（内部函数）】

      ① Step 1：parse_single_rule + bind_detected_object_set → 每个 Set 的配对表；
      ② Step 2：逐个 Set 调 _set_matching_probability → P(Set)；
      ③ P(rule) = max(P(Set))（这条 rule 没有 Set → 0.0）。

    参数：
      rule                 : multi-rule 里的那一条定义（dict；也接受 single-rule 文本 str）
      object_sets          : 这条 rule 探测出的 Detected Object Sets（可为 []）
      steps                : 这条 rule 各 object 的探测结果（提供探测时生效的硬约束）
      visual_probabilities : 与 object_sets 同序的 Visual Similarity 结果（第①项的输入）
      rule_index           : 这条 rule 在 multi-rule 里的序号
      alpha                : 覆盖 CM_ALPHA（Visual / Rule 的混合系数）
      sigma_per_range      : 覆盖 CM_SIGMA_PER_RANGE（Super Gaussian 尺度）
      order                : 覆盖 CM_SUPER_GAUSSIAN_ORDER（Super Gaussian 阶数）
    返回 dict：
      {"stage": "single-rule-matching",
       "rule_index": int,                        # 在 multi-rule 里的序号
       "single_rule": str,                       # single-rule 原文
       "concept": {...},                         # Step 1 解析出的概念结构
       "sets": [{...配对结果..., "match": {...}}],  # 每个 Set 的配对表 + "match" = P(Set) 明细
       "set_matching_probabilities": [float],    # 与 sets 同序的 P(Set)
       "best_rank": int|None,                    # P(Set) 最大的那个 Set 的 rank
       "n_sets": int, "n_declared": int, "n_pairs": int, "n_bound": int,
       "complete_ranks": [int], "paired": bool,
       "no_warping_rules": bool,                  # ★ 已弃用标记（仅旧 JSON）；True 时 Rule Sim 恒为 1.0
       "matching_probability": float}            # ★ Single Rule Matching Probability
    异常：relations 引用了定义中不存在的 object → ValueError（配置 bug）。
    """
    concept = parse_single_rule(rule, steps=steps)
    sets = [bind_detected_object_set(s, concept) for s in (object_sets or [])]
    visuals = list(visual_probabilities or [])

    matches = []
    for i, bound in enumerate(sets):
        vis = visuals[i] if i < len(visuals) else None
        m = _set_matching_probability(
            bound, visual_probability=vis, alpha=alpha,
            sigma_per_range=sigma_per_range, order=order,
            no_warping_rules=concept.get("no_warping_rules", False))
        bound["match"] = m
        matches.append(m)

    best = max(matches, key=lambda m: m["matching_probability"]) if matches else None
    return {"stage": "single-rule-matching",
            "rule_index": rule_index,
            "single_rule": concept["text"],
            "concept": concept,
            "sets": sets,
            "set_matching_probabilities": [m["matching_probability"] for m in matches],
            "best_rank": best["rank"] if best else None,
            "n_sets": len(sets),
            "n_declared": concept["n_objects"],
            "n_pairs": sum(s["n_declared"] for s in sets),
            "n_bound": sum(s["n_bound"] for s in sets),
            "complete_ranks": [s["rank"] for s in sets if s["complete"]],
            "paired": any(s["complete"] for s in sets),
            "no_warping_rules": bool(concept.get("no_warping_rules")),
            "matching_probability": float(best["matching_probability"]) if best else 0.0}


# ================================================================
# ==========  Matching Function（本模块唯一的匹配入口）  ==========
# ================================================================
def _rules_of(multi_rule):
    """
    取出 multi-rule 里的【并列 single rule 列表】：
      · list / tuple      → 原样（每项 = 一条 single rule；Digit JSON 解析出来就是这种形态）；
      · dict 含 "rules"   → 取其中的 rules；
      · dict（单条 rule）  → 包成 [rule]（只匹配一条 rule 时方便直接传）；
      · str（single-rule 文本）→ 包成 [text]（parse_single_rule 同样接受文本）。
    都不是 → []（没有 rule 可匹配）。
    """
    if isinstance(multi_rule, dict):
        rules = multi_rule.get("rules")
        return list(rules) if isinstance(rules, (list, tuple)) else [multi_rule]
    if isinstance(multi_rule, str):
        return [multi_rule]
    if isinstance(multi_rule, (list, tuple)):
        return list(multi_rule)
    return []


def _visual_of(object_set):
    """Set 自带的 Visual Similarity 结果（Set 上没有 → None）。"""
    return object_set.get("visual_similarity") if isinstance(object_set, dict) else None


def _rule_item_parts(item):
    """
    从“第 i 条 single rule 的探测结果”里拆出三样东西（三者都来自【同一条 rule】）：
      (detected_object_sets, steps, visual_probabilities)

    接受两种写法：
      · dict —— 该条 rule 的检测结果，取 detected_object_sets / steps / visual_probabilities
                （缺 visual_probabilities 时退回每个 Set 自带的 visual_similarity）；
      · list —— 直接就是那一批 Detected Object Sets（此时 steps=None，
                Visual 概率取每个 Set 自带的 visual_similarity，没有则 None）。
    缺失 / None → ([], None, [])。
    """
    if isinstance(item, dict):
        sets = list(item.get("detected_object_sets") or [])
        visuals = list(item.get("visual_probabilities") or [])
        if not visuals:
            visuals = [_visual_of(s) for s in sets]
        return sets, item.get("steps"), visuals
    if isinstance(item, (list, tuple)):
        sets = list(item)
        return sets, None, [_visual_of(s) for s in sets]
    return [], None, []


def matching_function(multi_rule, rule_object_sets=None, alpha=None,
                      sigma_per_range=None, order=None):
    """
    【Matching Function —— 本模块唯一的匹配入口：Image ↔ Digit 的匹配概率】

    输入（两边必须来自【同一个 multi-rule】）：
      multi_rule       : JSON 里的一个 multi-rule（= 一个 Digit），
                         即多条【并列】single rule 组成的列表（也接受 {"rules": [...]}）。
      rule_object_sets : 与这些 single rule 【同序、等长】的列表；
                         第 i 项 = 第 i 条 single rule 探测出的 Detected Object Sets，
                         两种写法都可以：
                           · dict —— 该条 rule 的检测结果（含 "detected_object_sets" /
                                      "steps" / "visual_probabilities"），CM 自行取用；
                           · list —— 直接就是那一批 Set（此时 steps 缺省，
                                      Visual 概率取每个 Set 自带的 visual_similarity）。
                         缺项 / 该项为 None → 视作该条 rule 没有 Set（P(rule) = 0.0）。
      alpha            : 覆盖 CM_ALPHA —— similarity = α·Visual + (1-α)·Rule（默认 0.8）。
                         Rule 取默认值 1.0（无连续项 / 退化 rule）时 α 仍生效。
      sigma_per_range  : 覆盖 CM_SIGMA_PER_RANGE（Super Gaussian 的 σ = span / 该值）。
      order            : 覆盖 CM_SUPER_GAUSSIAN_ORDER（Super Gaussian 阶数 n）。

    ★ 层级（由小到大，不可颠倒）：
        ① 每个 Set ↔ 产生它的那条 single rule → P(Set)；
        ② Single Rule Matching Probability P(rule) = 该条 rule 的 P(Set) 取最大；
        ③ Multi Rule Probability = 各条 P(rule) 取最大
           = 本函数返回的 matching_probability
           = 【这个 Image 与这个 Digit 的 Matching Probability】。
      第 i 条 rule 只与第 i 项 Set 配对：绝不交叉、绝不借用别的 rule 的 Set。

    返回 dict：
      {"stage": "concept-matching",
       "n_single_rules": int,                  # 参与匹配的 single rule 条数
       "single_rules": [                       # 逐条 single rule 的匹配结果（顺序 = 输入顺序）
           {"rule_index": int,                 # 在 multi-rule 里的序号
            "single_rule": str, "concept": {...},
            "n_sets": int, "n_declared": int, "n_pairs": int, "n_bound": int,
            "complete_ranks": [int], "paired": bool, "best_rank": int|None,
            "set_matching_probabilities": [float],
            "sets": [{...每个 Set 的配对表 + "match"...}],
            "matching_probability": float}     # ★ Single Rule Matching Probability
       ],
       "rule_matching_probabilities": [float], # 逐条 rule 的 P(rule)（与 single_rules 同序）
       "matching_probability": float,          # ★ Multi Rule = Image ↔ Digit 的匹配概率
       "best_rule_index": int|None,            # P(rule) 最大的那条 rule 的序号
       "alpha": float,                         # 配置的 α（Rule 取默认 1.0 时同样生效）
       "sigma_per_range": float, "super_gaussian_order": float,  # 本次生效的超参数
       "formula": str}
    说明：本函数【只做 Matching，不做分类】。同一个 image 用不同 multi-rule（不同 Digit）
          各跑一次，再把各自的 matching_probability 交给
          classification.classification_function，取最大者 = 该 image 的分类结果。
    """
    rules = _rules_of(multi_rule)
    items = list(rule_object_sets or [])

    single_rules = []
    for i, rule in enumerate(rules):
        item = items[i] if i < len(items) else None
        sets, steps, visuals = _rule_item_parts(item)
        single_rules.append(_single_rule_matching(rule, sets, steps=steps,
                                                  visual_probabilities=visuals,
                                                  rule_index=i, alpha=alpha,
                                                  sigma_per_range=sigma_per_range,
                                                  order=order))

    probabilities = [r["matching_probability"] for r in single_rules]
    best_index = (max(range(len(probabilities)), key=lambda k: probabilities[k])
                  if probabilities else None)
    eff_alpha = _clip01(CM_ALPHA if alpha is None else alpha)
    eff_k = CM_SIGMA_PER_RANGE if sigma_per_range is None else float(sigma_per_range)
    eff_n = (CM_SUPER_GAUSSIAN_ORDER if order is None else float(order))
    return {"stage": "concept-matching",
            "n_single_rules": len(single_rules),
            "single_rules": single_rules,
            "rule_matching_probabilities": probabilities,
            "matching_probability": (float(probabilities[best_index])
                                     if best_index is not None else 0.0),
            "best_rule_index": best_index,
            "alpha": eff_alpha,
            "sigma_per_range": eff_k,
            "super_gaussian_order": eff_n,
            "formula": ("P(Set) = α·Visual + (1-α)·RuleSimilarity，"
                        "RuleSimilarity = mean(该 rule 各 Object 的 Super Gaussian 相似度)；"
                        "没有可连续计算的项（只剩 Ellipse 等硬约束型 / 退化 rule）时取默认 1.0（α 仍生效）；"
                        "P(rule) = max over 该条 rule 的 Set；"
                        "matching_probability = max over 各条 Single Rule "
                        "= Multi Rule Probability = Image ↔ Digit 的匹配概率")}
