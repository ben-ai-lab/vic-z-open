# vic_main.py
# VIC 主程序（生产入口）：【唯一负责读取 JSON 文件的地方】，并驱动完整识别流水线。
# 严格的数据流（不可打乱）：
#   vic_main.py ──读取 JSON 文件──> Digit Recognition（multi_rule_detection.py）
#              ──传入参数──> geometric_shape_detection 下的 Detection 程序
#   · Digit JSON 由本文件 load_digit_node() 读取；
#   · basic_concepts.json 由本文件 load_basic_props() 读取；
#   · 两者都作为【已解析的数据】传给 Digit Recognition，Recognition 与 Detection 都不读文件。
# 全部识别实现都在 multi_rule_detection.py 里，本文件不含任何检测算法。
#
# 【运行配置 VICConfig】：默认值 = 生产配置（静默、并行、跑全部 MNIST Test 样本、
# 最终结果【覆盖】写入 tmp/VIC_classification_results.json）。调试 / 性能测试【不另写程序】，
# 只在 tests/test_vic.py 里构造一份 debug 配置传给 main(config) 即可。
# 样本选择：默认按 label / n_sample 抽样；VICConfig(ids=...) 可“提取指定 ID 的 Image”
# （单个 int 或 int 列表，直接指定 MNIST Test 下标，跳过抽样逻辑）。
#
# 【并行 & 处理状况】：
#   · 进程数在 settings.py 的 “vic_main.py” 段【N_WORKERS】显式指定（默认 None = 自动 = 可用 CPU 数；
#     正整数 = 固定进程数；VICConfig(n_workers=...) 可临时覆盖）；
#   · JSON 级并行：不同 input JSON 互不依赖，可以同时识别；
#   · Image 级并行：同一个 JSON 下的不同 Images 也互不依赖，可以同时识别；
#     两层由【同一个】固定大小进程池实现（任务按 Image 外层 × JSON 内层交错，
#     见 _make_tasks），不会像“外层 JSON 池 + 内层图片池”那样超订。
#   · 每 progress_every（settings.py 默认 100）个 Images 在主进程打印一行处理状况：
#     已完成/总数、平均 matching_probability、img/s、elapsed、ETA、分 JSON 进度。
#     并行 / 串行（on_sample 回调 / parallel=False）使用同一套打印格式。
#   · 全部结束（含分类与写盘）后，最后打印一行总运行时长：
#     [image_recognition] total running time: h:mm:ss (x.xx s | N images × M JSON ...)。
#
# 【识别链条】：
#   Geometric Shape Detection → Rejection → Constraint Filtering（relations）
#   → Visual Similarity Measurement（Digit Recognition 自己的概率）
#   → Concept Matching（matching_function：Image ↔ Digit 的 matching_probability）
#   → Classification（由本文件汇总多个 JSON 的 matching_probability，用 classification.py 的
#     classification_function 取最大概率）
#
# 用法（标准包内绝对导入，需以【仓库根目录】为工作目录，或用 pip install -e . 安装）：
#   1) 命令行（生产默认配置，可用 argv 覆盖输入 JSON）：
#        python -m image_recognition.vic_main [xxx.json ...]
#   2) 单张图（供上层调用）：
#        from image_recognition.vic_main import run_digit_recognition
#        r = run_digit_recognition(img, "knowledge_base/complex_concepts_combined/digit_7_combined.json")
#        r["visual_similarity_probability"] # ★ Digit Recognition 自己的概率（Visual Similarity，float ∈ [0,1]）
#        r["matching_probability"]          # ★ CM 的匹配概率 = Image ↔ Digit
#                                           #   —— 分类（classification_function）用的是这个，不是前者。
#   3) 批量 + 自定义（调试）配置：
#        from image_recognition.vic_main import VICConfig, main
#        main(VICConfig(label=4, n_sample=10, parallel=False))
#   4) 需要逐样本的完整结果（例如可视化）时，传一个 on_sample 回调：
#        main(cfg, on_sample=lambda idx, label, json_name, r: ...)
#      —— 本文件不含任何可视化代码；绘图全部在 tests/test_vic.py。
#   两个概率属于两个不同程序（Digit Recognition / CM），定义与公式都不同，不可混用。
# ================================================================

import os
import sys
import time
import json as _json
from dataclasses import dataclass, field

import numpy as np

# ================================================================
# =====  可调运行参数统一定义在 image_recognition/settings.py  =====
# ================================================================
# 输入 JSON 列表、并行进程数、默认路径等全部集中在 settings.py 的
# “vic_main.py” 段；旧名字 DEFAULT_INPUT_JSON / N_WORKERS 保持不变。
# 实际 import 放在下方 sys.path 引导之后（直接运行本文件时需要先补仓库根）。

# 包内绝对导入需要【仓库根目录】在 sys.path 上（以仓库根为工作目录、
# 或用 pip install -e . 安装均可）。
# 若直接用 `python image_recognition/vic_main.py` 运行本文件，脚本目录
# （.../image_recognition）会占据 sys.path[0]，而【仓库根】不在 sys.path 上，
# 导致包内绝对导入（`from image_recognition import multi_rule_detection`）失败。
# 因此：仅当本文件被【直接作为脚本运行】（而非作为包模块 import）时，才把仓库根
# 加入 sys.path —— 这是包内脚本被直接运行时的标准引导做法，且不影响正常 import。
if __package__ in (None, ""):
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

# 可调运行参数（统一定义在 image_recognition/settings.py；见上方说明）。
import image_recognition.recognition_settings as _settings

DEFAULT_INPUT_JSON = _settings.DEFAULT_INPUT_JSON
N_WORKERS = _settings.N_WORKERS


# 复用 multi_rule_detection 里的实现（标准包内绝对导入，二者同属 image_recognition 包）
import image_recognition.multi_rule_detection as DR
from image_recognition.classification import classification_function

# 本文件所在目录 & 项目根目录（相对路径按项目根解析）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_HERE)


def resolve_json_path(json_filename):
    """
    把"JSON 文件路径"解析成绝对路径（严格指定，不做多位置搜索）：
      · 绝对路径 → 直接使用；
      · 相对路径 → 相对项目根解析。
    文件不存在则报错。
    """
    if os.path.isabs(json_filename):
        path = json_filename
    else:
        path = os.path.join(_ROOT_DIR, json_filename)
    path = os.path.normpath(os.path.abspath(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 JSON 文件: {json_filename}\n解析为: {path}")
    return path


# basic_concepts.json 的路径（唯一读取点在本文件的 load_basic_props 里）。
_BASIC_CONCEPTS_JSON = os.path.join(_ROOT_DIR, _settings.BASIC_CONCEPTS_JSON)

_basic_props_cache = None


def load_basic_props(path=None):
    """
    【唯一读取 basic_concepts.json 的地方】读取其 "properties" 字典并返回（带缓存）。
    注意：本函数属于 vic_main.py（JSON 读取层），Digit Recognition 与 Objects Detection
    都【不读文件】——本函数读到的数据会作为 basic_props 参数向下传递。
    文件不存在时返回 {}（此时各 property 必须由 digit JSON 显式给出，否则检测程序会因
    缺参数报错，绝不静默兜底）。
    """
    global _basic_props_cache
    if _basic_props_cache is None:
        p = path or _BASIC_CONCEPTS_JSON
        if not os.path.isfile(p):
            _basic_props_cache = {}
        else:
            with open(p, "r", encoding="utf-8") as f:
                _basic_props_cache = _json.load(f).get("properties", {})
    return _basic_props_cache


def load_digit_node(json_path, key=DR.DIGIT_KEY):
    """
    【唯一读取 Digit JSON 的地方】读取 Digit JSON 文件，返回顶层 list（各候选定义）。
    顶层键统一为 "multi-rule"；若不存在则回退到任意 "digit*" 键（兼容旧文件带数字后缀）。
    本函数属于 vic_main.py（JSON 读取层），读到的数据作为 digit_node 向下传递。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = _json.load(f)
    if key in raw:
        return raw[key]
    for k in raw:
        if isinstance(k, str) and k.startswith("multi-rule"):
            return raw[k]
    raise KeyError(f"no '{key}'-like list found in {json_path} (keys={list(raw.keys())})")


def run_digit_recognition(img, json_filename, basic_props=None):
    """
    VIC 标准入口：对单张图做 Digit Recognition。
    数据流（严格）：本函数读取 Digit JSON 文件 → 得到 digit_node → 连同 basic_props

    【作为数据】传给 Digit Recognition（DR.multi_rule_detection_function）。DR 与 Detection 都不读文件。
    参数：
      img          : 输入图像（如 28x28 MNIST 灰度图）
      json_filename: Digit JSON 文件路径（如 "knowledge_base/complex_concepts_combined/digit_7_combined.json"），
                     严格指定：相对路径按项目根解析，不存在则报错。
      basic_props  : basic_concepts.json 的 properties（不传则用默认路径读取一次并缓存）。
    返回：run_digit_recognition 的完整结果 dict（含 visual_similarity_probability / similarity /
          per_definition / concept_matching / matching_probability 等）。
          ★ visual_similarity_probability = 【Digit Recognition 本程序】的概率
                                          （= 选中定义的 Visual Similarity 覆盖率，各定义取最大），
                                          与 CM 无关；
          ★ matching_probability          = 【CM】的匹配概率
                                          （= Multi Rule Probability = Image ↔ Digit
                                             = 各条 Single Rule 匹配概率的最大值），
                                          classification_function 分类时用的就是这个。
          两者来自两个不同程序，切勿混用。
    """
    json_path = resolve_json_path(json_filename)
    digit_node = load_digit_node(json_path)
    if basic_props is None:
        basic_props = load_basic_props()
    return DR.multi_rule_detection_function(img, digit_node=digit_node, basic_props=basic_props)


# ================================================================
# ==================  运行配置（VICConfig）  ======================
# ================================================================
# 默认值 = 【生产配置】：静默、并行、跑全部 MNIST Test 样本、最终结果【覆盖】写入
# tmp/VIC_classification_results.json。调试 / 性能测试只需要构造一份不同的配置传给 main()，
# 不需要也不允许另写一套流水线（tests/test_vic.py 就是这样一个薄驱动）。


@dataclass
class VICConfig:
    """VIC 主程序的运行配置（默认 = 生产配置）。"""
    # 输入 JSON：单个路径字符串，或多个路径组成的 list（每个 JSON 独立跑一遍）。
    #   相对路径按项目根解析；命令行运行时可被 argv 覆盖。
    # 注意：DEFAULT_INPUT_JSON 是 list（可变默认值），dataclass 不允许直接当默认值，
    #   必须用 default_factory 为每个实例生成一份独立的副本。
    input_json: object = field(default_factory=lambda: list(DEFAULT_INPUT_JSON))
    # 从 MNIST Test 集中抽取的数字标签：None = 所有标签；0~9 = 只测该标签。
    label: int | None = _settings.VIC_DEFAULT_LABEL
    # 每个 JSON 抽取的样本数：-1 / None = 全部；>0 = 从候选池中随机抽取该数量。
    n_sample: int | None = _settings.VIC_DEFAULT_N_SAMPLE
    # 指定 MNIST Test 样本下标（即结果 JSON 里的 "id"）：None = 不指定（按 label / n_sample 抽样）；
    #   单个 int 或 int 列表 = 只跑这些 Image（直接“提取指定 ID 的 Image”，
    #   跳过 label / n_sample / seed 的抽样逻辑；重复的 id 只跑一次，顺序按给定顺序）。
    ids: object = _settings.VIC_DEFAULT_IDS
    # 随机种子：整数 → 可复现同一批样本；None → 每次随机。
    seed: int | None = _settings.VIC_DEFAULT_SEED
    # 是否打印运行日志（每个 JSON / 每个样本的 probability、保存路径等）。
    verbose: bool = _settings.VIC_DEFAULT_VERBOSE
    # 处理状况打印间隔：>0 每 N 个 Images 打印一行（全局进度 + 每个 JSON 的进度、
    # 平均 probability、速度、elapsed、ETA）；None/0 = 不打印。并行 / 串行都生效。
    progress_every: int | None = _settings.VIC_PROGRESS_EVERY
    # 是否启用并行（多进程）；main(..., on_sample=...) 提供回调时自动退化为串行。
    parallel: bool = _settings.VIC_PARALLEL
    # 进程池大小：默认取 settings.py 的 N_WORKERS（默认 None = 可用 CPU 数，Linux 下按
    #   sched_getaffinity，容器/任务集限制生效；且不会超过任务数，避免多开空转的 worker）。
    #   这里显式给正整数时【优先于】N_WORKERS（临时调试 / 性能测试用）。
    n_workers: int | None = _settings.VIC_DEFAULT_N_WORKERS
    # 并行批大小：每个 worker 一次领取多少张 Images（None = 自动，约每 worker 8 个批次）。
    #   >0 的固定值也可以，用于微调 IPC 开销与负载均衡。
    chunk_size: int | None = _settings.VIC_DEFAULT_CHUNK_SIZE
    # Classification Results JSON（VicMain 的最终结果）的输出路径（相对路径按项目根解析）。
    # 默认写到 tmp/ 目录下，供 model_analysis/evaluation.py 读取分析；
    # 文件名统一加 VIC_ 前缀，便于与其他程序（tests / tmp 下的分析脚本等）的输出相区别。
    # 该目录需已存在（不自动创建）。每次运行【覆盖】原文件（不追加 / 不合并）。
    results_json: str = _settings.RESULTS_JSON
    # MNIST npz 路径（相对路径按项目根解析）。
    mnist_npz: str = _settings.MNIST_NPZ


# ================================================================
# ==================  MNIST 数据加载  =============================
# ================================================================
def load_mnist(npz_path=_settings.MNIST_NPZ):
    """
    从 npz 文件加载 MNIST（主程序批量识别用）。
    return: (x_train, y_train), (x_test, y_test)
    x shape: (N,28,28), uint8 0~255
    相对路径按【项目根】解析。
    """
    if not os.path.isabs(npz_path):
        npz_path = os.path.join(_ROOT_DIR, npz_path)
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"文件不存在: {npz_path}\n请确认 large_files/mnist.npz")
    data = np.load(npz_path)
    try:
        return ((data["x_train"], data["y_train"]),
                (data["x_test"], data["y_test"]))
    finally:
        data.close()


# ================================================================
# ==================  处理状况打印（每 N 个 Images 一行）  =======
# ================================================================
def _fmt_hms(seconds):
    """把秒数格式化成 m:ss / h:mm:ss（进度行与 ETA 用）。"""
    seconds = max(0, int(round(float(seconds))))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _ProgressReporter:
    """
    处理状况打印器：每 progress_every 个 Images 打印一行（默认 100），全部完成时补一行汇总。
    只在【主进程】里被调用（worker 不打印、不写盘），因此无需加锁。

    统计口径：
      · 全局：已完成 Images / 计划 Images（= 每 JSON 图片数；一张图的所有 JSON
              都跑完才算 1 张）、平均 matching_probability、速度（img/s）、elapsed、ETA；
      · 分 JSON：每个 JSON 已完成 / 总数 —— 并行时即各类别各自的推进情况。
    并行 / 串行共用同一个打印器，输出格式一致。
    """

    def __init__(self, json_stems, per_json_images, every=100):
        # 同一个 JSON 在输入里出现多次时，计划数 / 完成数都按次数累加，口径保持一致。
        self._planned = {}
        for stem in json_stems:
            self._planned[stem] = self._planned.get(stem, 0) + int(per_json_images)
        self._done_by_json = {s: 0 for s in self._planned}
        self._sum_by_json = {s: 0.0 for s in self._planned}
        self.total = sum(self._planned.values())   # 识别次数 = 图片数 × JSON 数
        self.done = 0                              # 已完成的识别次数
        # 全局进度按【图片】计：同一张图的所有 JSON 都跑完，才算完成 1 张。
        self.images_total = int(per_json_images)
        self.images_done = 0
        self._n_json_per_image = max(1, len(json_stems))
        self._img_counts = {}                      # 图片 idx -> 已完成的 JSON 数
        self._prob_sum = 0.0
        self._every = (int(every)
                       if isinstance(every, (int, float)) and every > 0 else None)
        self._t0 = 0.0
        self._last_print_done = None

    @property
    def enabled(self):
        return self._every is not None and self.images_total > 0

    def start(self):
        """记录起始时间（在真正开始跑样本之前调用）。"""
        self._t0 = time.perf_counter()

    def update(self, json_stem, probability, idx=None):
        """
        记录【一张 Image × 一个 JSON】处理完成；每 _every 张 Images（或全部完成时）打印一行。
        probability = 该 JSON 的 matching_probability（★ CM 概率，与分类同源）。
        idx = 图片下标：用来判断“这张图的所有 JSON 是否都完成”，
              所以打印间隔 = progress_every 张【图】，而不是 progress_every 次识别。
        """
        p = float(probability or 0.0)
        self.done += 1
        self._prob_sum += p
        if json_stem in self._done_by_json:
            self._done_by_json[json_stem] += 1
            self._sum_by_json[json_stem] += p
        if idx is None:
            return
        n = self._img_counts.get(idx, 0) + 1
        self._img_counts[idx] = n
        if n < self._n_json_per_image:
            return
        self.images_done += 1
        if self.enabled and (self.images_done % self._every == 0
                             or self.images_done >= self.images_total):
            self._print()

    def finish(self):
        """全部结束后补一行汇总（若最后一行进度恰好是 100%，则不重复打印）。"""
        if (self.enabled and self.images_done > 0
                and self._last_print_done != self.images_done):
            self._print()

    def _print(self):
        elapsed = time.perf_counter() - self._t0 if self._t0 else 0.0
        rate = self.images_done / elapsed if elapsed > 0 else 0.0
        pct = (100.0 * self.images_done / self.images_total
               if self.images_total else 100.0)
        avg = self._prob_sum / self.done if self.done else 0.0
        parts = [f"[progress] {self.images_done}/{self.images_total} images ({pct:.1f}%)",
                 f"avg_probability={avg:.3f}"]
        if rate > 0:
            parts.append(f"{rate:.2f} img/s")
        parts.append(f"elapsed {_fmt_hms(elapsed)}")
        if rate > 0 and self.images_done < self.images_total:
            parts.append(f"ETA {_fmt_hms((self.images_total - self.images_done) / rate)}")
        # flush=True：stdout 被重定向到日志 / 管道 / IDE 输出面板时是【块缓冲】，
        #   不显式 flush 的话进度行会攒到缓冲区满（或进程结束）才出现，
        #   看起来就像“没有按间隔输出”。终端（TTY）下本来就是行缓冲，无副作用。
        print(" | ".join(parts), flush=True)
        # 分 JSON 进度：只有一个 JSON 时全局行已足够，不重复打印。
        if len(self._planned) > 1:
            per_json = "  ".join(
                f"{s}:{self._done_by_json[s]}/{self._planned[s]}"
                f"(avg {self._sum_by_json[s] / self._done_by_json[s]:.3f})"
                if self._done_by_json[s] else
                f"{s}:0/{self._planned[s]}"
                for s in self._planned)
            print(f"           per-JSON: {per_json}", flush=True)
        self._last_print_done = self.images_done


# ================================================================
# ==================  并行执行（多进程 worker 池）  ================
# ================================================================
# 设计要点：
#   · run_digit_recognition 为纯 numpy 的 CPU 密集计算，用【多进程】而非多线程。
#   · 并行有两个层次，本模块用【一个固定大小的进程池 + 一维任务队列】同时实现：
#       ① JSON 级并行：不同 input JSON 互不依赖，可以同时识别；
#       ② Image 级并行：同一个 JSON 下的不同 Images 也互不依赖，可以同时识别。
#     任务队列按【Image 外层 × JSON 内层】交错排列（见 _make_tasks）：
#     进程池里的任意 N 个 worker 在任意时刻都在同时处理【多个不同 JSON × 多张不同 Image】。
#     （若按 JSON 分块排列，池子会先把 digit_1 全部跑完才轮到 digit_2，JSON 之间就没有并行。）
#     不采用“外层 JSON 一个池、内层图片又一个池”的嵌套池，那样 10×N 会严重超订。
#   · 每个 Digit JSON 只在【主进程】读一次（load_digit_node），解析后的 digit_node 通过
#     进程池 initializer 交给 worker（fork 平台直接继承），worker 不再逐张图片重复读盘。
#   · worker 按批领取任务（chunk_size），减少进程间往返/任务调度开销；
#     只回传【轻量标量 + 轻量 dict】，不回传含大数组的完整结果，内存占用与总图片数无关。
#   · 【所有写盘都在主进程完成】，worker 不碰 VIC_classification_results.json，
#     从根上避免多进程同时写同一文件导致的竞态/丢更新/文件损坏。
#
# fork 上下文：macOS/Linux 下用 fork，子进程可直接继承主进程已加载的
#   _POOL_X_TEST / _POOL_Y_TEST / _POOL_DIGIT_NODES（不做序列化拷贝，省内存也省启动开销）。
_POOL_X_TEST = None   # 主进程预加载的测试图像，fork 后子进程可直接读取
_POOL_Y_TEST = None
_POOL_BASIC_PROPS = None   # 主进程预加载的 basic_concepts properties，fork 后子进程可直接读取
_POOL_DIGIT_NODES = None   # 主进程预读的 {json路径: digit_node}，fork 后子进程可直接读取


def _init_pool(x_test, y_test, basic_props=None, digit_nodes=None):
    """进程池 initializer：把 MNIST 测试集、basic_props、各 JSON 的 digit_node 放入模块级全局。"""
    global _POOL_X_TEST, _POOL_Y_TEST, _POOL_BASIC_PROPS, _POOL_DIGIT_NODES
    _POOL_X_TEST = x_test
    _POOL_Y_TEST = y_test
    _POOL_BASIC_PROPS = basic_props
    _POOL_DIGIT_NODES = digit_nodes or {}


def _opt_float(value):
    """安全转 float：None / 非数值 / NaN / inf → None（保留“该分项不存在”的语义）。"""
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _best_set_match(cm):
    """
    从 CM 结果里找出【P(Set) 最大】的那个 Set 的 match 明细（只取轻量标量，可跨进程回传）。
    层级：P(rule) = max over 该条 rule 的 Set；matching_probability = max over 各条 rule，
    因此 P(Set) 最大的 Set 同时也是 P(rule) 最大、multi-rule 最大的那个。
    返回 match dict | None（没有任何 Set / 没有 match 时 None）。
    """
    best = None
    best_prob = None
    for rule in (cm.get("single_rules") or []):
        for bound in (rule.get("sets") or []):
            match = bound.get("match") or {}
            prob = _opt_float(match.get("matching_probability"))
            if prob is None:
                continue
            if best is None or prob > best_prob:
                best, best_prob = match, prob
    return best


def _matching_summary(json_stem, result):
    """
    从一个 multi-rule 的识别结果里抽出【分类 / 写盘要用的匹配摘要】（轻量、可跨进程回传）：
      {"name": JSON 名（= 类别名）,
       "matching_probability": ★ 总的 Similarity = P(Image ↔ Digit)
                               = α·Visual + (1-α)·Rule（各条 Single Rule 取最大）；
                               Rule Similarity 没有可连续计算的项时取默认 1.0（如纯 Ellipse rule），total 仍按 α 加权,
       "visual_similarity": 该 Set 的 Visual Similarity（P(Set) 公式里的 Visual 项）,
       "rule_similarity": 该 Set 的 Rule Similarity
                          （所有 Object 都计入 Σ/N；没有连续项（纯 Ellipse 等）或退化 rule
                           时取默认 1.0；旧 JSON 含 no_warping_rules 时恒为 1.0）,
       "visual_similarity_probability": Digit Recognition 自己的概率（覆盖率，仅供对照）,
       "rule_matching_probabilities": [逐条 Single Rule 的匹配概率],
       "n_single_rules": 参与 Matching 的 Single Rule 条数,
       "best_rule_index": 匹配概率最大的那条 rule 的序号,
       "def_index": Digit Recognition 选中的定义下标}
    —— classification_function 直接吃 "name" / "matching_probability" 即可取最大概率；
       Classification Results JSON 的 prediction 写盘时取 matching_probability / visual_similarity /
       rule_similarity 三项，字段名分别是 total_similarity / visual_similarity / rule_similarity
       （通常 total_similarity = 后两项的加权和；rule_similarity 取默认 1.0 时
         total_similarity 仍按 α 加权计算）。
    """
    cm = result.get("concept_matching") or {}
    best_match = _best_set_match(cm)
    return {"name": json_stem,
            "matching_probability": float(result.get("matching_probability", 0.0) or 0.0),
            # 三项相似度全部取自 P(Set) 最大的那个 Set，保证
            # total_similarity = α·visual + (1-α)·rule 在同一尺度上自洽
            # （不混用别的定义 / 别的 Set 的数值）。
            "visual_similarity": (_opt_float(best_match.get("visual_similarity"))
                                  if best_match is not None else 0.0),
            "rule_similarity": (_opt_float(best_match.get("rule_similarity"))
                                if best_match is not None else None),
            "visual_similarity_probability": float(
                result.get("visual_similarity_probability", 0.0) or 0.0),
            "rule_matching_probabilities": [float(p) for p in
                                            (cm.get("rule_matching_probabilities") or [])],
            "n_single_rules": int(cm.get("n_single_rules", 0) or 0),
            "best_rule_index": cm.get("best_rule_index"),
            "def_index": int(result.get("def_index", -1))}


def _task_seed(base_seed, idx, json_stem):
    """
    由 (seed, 图片 idx, JSON 名) 派生【单个任务】的确定性 RANSAC 种子。

    · 不用内置 hash()：字符串 hash 受 PYTHONHASHSEED 影响，跨进程会变；
    · 并行 worker（_worker_recognize）与串行分支（parallel=False / on_sample 回调）都调用
      本函数，于是【同一 seed 下串行与并行得到完全一致的识别结果】——调试可视化
      （visualise_digit / tests）里看到的数值就是生产口径的数值，且同一 seed 重跑必然一致。
    """
    return (int(base_seed) * 1_000_003
            + int(idx) * 1013
            + (sum(ord(c) for c in json_stem) & 0xFFFF)) & 0xFFFFFFFF


def _worker_recognize(task):
    """
    单个并行任务：对 (图片idx, json路径, json类别名, 种子) 做一次 Digit Recognition。
    Digit JSON 已由主进程预读进 _POOL_DIGIT_NODES（fork 后直接继承），worker 不读文件。
    只返回轻量标量 / 轻量 dict，避免把大数组回传主进程（IPC 序列化成本 + 内存）。

    种子：RANSAC 内部用全局 np.random 采样，具有随机性。
      · fork 出的多个 worker 会继承【同一份】父进程随机状态，若不在任务内重置，
        多个进程会跑出相同的随机序列（多样性下降）；
      · 这里按 (seed, 图片idx, json名) 派生子种子（_task_seed），使：
          1) 每个 (图, JSON) 组合的随机性独立且可复现；
          2) 同一配置下重跑并行流程，得到完全一致的识别结果（便于回归对比）。
    """
    idx, json_path, json_stem, base_seed = task
    if base_seed is not None:
        np.random.seed(_task_seed(base_seed, idx, json_stem))
    r = DR.multi_rule_detection_function(
        _POOL_X_TEST[idx],
        digit_node=_POOL_DIGIT_NODES[json_path],   # JSON 已在主进程读过一次，worker 不重复读盘
        basic_props=_POOL_BASIC_PROPS)
    # 分类用的概率 = ★ CM 的匹配概率（Image ↔ Digit），不是 Digit Recognition 自己的覆盖率。
    prob = float(r.get("matching_probability", 0.0) or 0.0)
    return (int(idx), int(_POOL_Y_TEST[idx]), json_stem, prob,
            int(r.get("def_index", -1)), _matching_summary(json_stem, r))


def _worker_recognize_batch(tasks):
    """worker 一次领取【一批】任务：减少进程间往返与任务调度开销（顺序处理该批）。"""
    return [_worker_recognize(t) for t in tasks]


def _chunked(seq, size):
    """把 list 切成大小为 size 的批次。"""
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _make_tasks(json_paths, idx_list, seed=None):
    """
    生成并行任务队列（一维）：每个任务 = (图片 idx, JSON 路径, JSON 类别名, 种子)。

    ★ 排列顺序 = 【Image 外层 × JSON 内层】交错：
        第 1 张图的 digit_1..digit_N，第 2 张图的 digit_1..digit_N，…
      这样进程池里同时在跑的 N 个 worker 一定覆盖【多个不同 JSON】（JSON 级并行），
      同时各自处理【不同 Image】（Image 级并行）。
      若按 JSON 分块排列（digit_1 的全部图片 → digit_2 的全部图片 → …），
      进程池会先把 digit_1 跑完才轮到 digit_2，JSON 之间实际上没有并行。
    """
    tasks = []
    for idx in idx_list:
        for json_path in json_paths:
            json_stem = os.path.splitext(os.path.basename(json_path))[0]
            tasks.append((int(idx), json_path, json_stem, seed))
    return tasks


def _default_n_workers():
    """
    默认进程数 = 可用 CPU 数。
    Linux 下优先用 sched_getaffinity（容器 / taskset 限制生效，不会按宿主核数超订）；
    其他平台退回 os.cpu_count()。
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _config_n_workers(config):
    """
    解析本次运行的进程数（worker 数），优先级：
      ① VICConfig(n_workers=正整数)（临时调试 / 性能测试显式指定）
      ② settings.py 的 N_WORKERS（生产运行的显式参数，默认 None）
      ③ None = 自动（_default_n_workers：可用 CPU 数，且不超过任务数）
    N_WORKERS 写错（0 / 负数 / 非整数）直接报错，避免“以为指定了、其实悄悄退回自动”。
    """
    nw = config.n_workers
    if not (isinstance(nw, int) and not isinstance(nw, bool) and nw > 0):
        nw = N_WORKERS
    if nw is None:
        return None
    if not (isinstance(nw, int) and not isinstance(nw, bool) and nw > 0):
        raise ValueError(
            f"N_WORKERS 非法: {nw!r}（应设为 None = 自动，或正整数 = 固定进程数）")
    return int(nw)


def _run_parallel(json_paths, idx_list, progress, verbose=False, seed=None,
                  basic_props=None, n_workers=None, chunk_size=None,
                  digit_nodes=None):
    """
    并行跑完所有 (JSON × 图片) 组合，返回收集结果：
      candidates_by_id : {id: [[json_stem, prob], ...]}          # prob = 该 JSON 的 Matching 概率
      label_by_id      : {id: label}
      matching_by_id   : {id: {json_stem: matching 摘要}}        # 交给 classification_function
    并行结构（同时满足两层并行）：
      · JSON 级：任务按 Image 外层 × JSON 内层交错（_make_tasks），不同 JSON 同时跑；
      · Image 级：同一 JSON 的不同图片也同时跑；
      · 两层共用【同一个】大小 = n_workers 的进程池，不会像嵌套池那样超订。
    说明：
      · 结果全部在主进程用 as_completed 收集，worker 不写任何文件；
      · 处理状况由主进程的 progress 打印：每 progress_every 个 Images 一行（全局 + 分 JSON）；
      · seed 不为 None 时，各任务的 RANSAC 随机种子由 (seed, idx, json名) 派生，
        保证并行结果可复现，且各进程随机性互不相同（见 _worker_recognize）。
      · 调用前需先把 _POOL_X_TEST / _POOL_Y_TEST 赋好（fork 平台子进程可直接继承）。
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    candidates_by_id = {}
    label_by_id = {}
    matching_by_id = {}      # id -> {json_stem: matching 摘要}（逐类别的匹配结果，分类用）

    # 一维任务队列：Image 外层 × JSON 内层交错 → JSON 级 + Image 级同时并行。
    tasks = _make_tasks(json_paths, idx_list, seed=seed)
    total = len(tasks)

    n_workers = (n_workers if isinstance(n_workers, int) and n_workers > 0
                 else _default_n_workers())
    # 任务数比进程数少时，多开的 worker 只会空转（白付 fork 开销与内存）。
    n_workers = min(n_workers, max(1, total))

    # 批大小：默认让每个 worker 大约 8 个批次（太少 → IPC 开销大，太大 → 负载不均）。
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        chunk_size = max(1, min(64, (total + n_workers * 8 - 1) // (n_workers * 8)))
    batches = list(_chunked(tasks, chunk_size))

    # 选择启动方式：优先 fork（可继承 MNIST 数据 / digit_node，启动快、省内存）。
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = None   # Windows 等不支持 fork 的平台退回默认方式

    if verbose:
        print(f"[image_recognition] parallel: json_files={len(json_paths)}, "
              f"images_per_json={len(idx_list)}, total_images={total}, "
              f"workers={n_workers}, chunk_size={chunk_size}, batches={len(batches)}")

    with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_pool,
            initargs=(_POOL_X_TEST, _POOL_Y_TEST, basic_props, digit_nodes)) as ex:
        futures = [ex.submit(_worker_recognize_batch, b) for b in batches]
        for fut in as_completed(futures):
            for idx, label, json_stem, prob, def_index, matching in fut.result():
                candidates_by_id.setdefault(idx, []).append([json_stem, prob])
                matching_by_id.setdefault(idx, {})[json_stem] = matching
                label_by_id[idx] = label
                if verbose:
                    print(f"  [{json_stem}] idx={idx:<6} matching_probability={prob:.3f} "
                          f"def_index={def_index}  "
                          f"(recognition {progress.done + 1}/{progress.total})")
                progress.update(json_stem, prob, idx)

    return candidates_by_id, label_by_id, matching_by_id


# ================================================================
# ==================  主程序（批量识别 + 分类 + 写盘）  ============
# ================================================================
def main(config=None, on_sample=None):
    """
    VIC 主程序：MNIST 采样 → 批量 Digit Recognition（可并行）→ Classification →
    写 Classification Results JSON（供 posthoc_analysis/evaluation.py 评估）。

      config    : VICConfig 运行配置；None 时用生产默认配置（输入 JSON 可由命令行参数覆盖）。
                 ★ config.ids 非 None 时只用这些指定的 MNIST Test Image（跳过 label /
                   n_sample 抽样），用于“提取指定 ID 的 Image”做单张 / 少量调试。
      on_sample : 可选回调 on_sample(idx, label, json_name, result)，串行模式下对
                  【每个样本】调用一次，result = run_digit_recognition 的完整返回（含
                  prep / steps / similarity / concept_matching 等）。
                  ★ 本文件只负责“把结果交出去”，回调里做什么（例如 tests/test_vic.py
                    画 Detected Object Set）与本文件无关；本文件不含任何可视化代码。
                  ★ 提供回调时自动走串行分支（回调无法跨进程）。
    返回：写盘的记录列表（classification_results）。
    说明：调试 / 性能测试【不要另写流水线】，构造一份 debug 配置传进来即可，
          例如 tests/test_vic.py。
    """
    global _POOL_X_TEST, _POOL_Y_TEST

    # 总运行时长计时起点：覆盖 MNIST 加载 → 采样 → 识别（串行 / 并行）→ 分类 → 写盘全过程。
    _t_main = time.perf_counter()

    if config is None:
        # 命令行给了 JSON 就用命令行，否则用默认输入。
        input_json = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_INPUT_JSON
        config = VICConfig(input_json=input_json)

    # 输入的 JSON：单个字符串或字符串列表均可 → 归一化为路径列表。
    json_input = config.input_json
    if isinstance(json_input, (list, tuple)):
        json_input_list = list(json_input)
    else:
        json_input_list = [json_input]
    json_paths = [resolve_json_path(p) for p in json_input_list]

    # 测试必须使用 Test Data（不用 Train Data）。
    _, (x_test, y_test) = load_mnist(config.mnist_npz)

    if config.verbose:
        for _p in json_paths:
            print(f"[image_recognition] JSON = {_p}  (MNIST Test, label={config.label})")
        print("")

    if config.ids is not None:
        # ---------- 指定 ID：直接提取这些 MNIST Test Image，跳过抽样 ----------
        #   · 单个 int / numpy 整数 → 只跑这一张；list / tuple / ndarray → 按给定顺序跑这些张；
        #   · 跳过 label / n_sample / seed 的抽样逻辑（ID 就是“用哪张图”的唯一依据，
        #     label 不再做筛选；结果里记录的仍是该图片在 MNIST 里的真实标签）；
        #   · 重复的 id 只跑一次，避免同一张图产生重复的 prediction。
        raw_ids = (config.ids if isinstance(config.ids, (list, tuple, np.ndarray))
                   else [config.ids])
        idx_list = np.asarray(
            list(dict.fromkeys(int(i) for i in raw_ids)), dtype=int)
        if len(idx_list) == 0:
            raise ValueError("ids 不能为空（应为 None / 单个 id / 非空 id 列表）")
        out_of_range = idx_list[(idx_list < 0) | (idx_list >= len(y_test))]
        if len(out_of_range) > 0:
            raise IndexError(
                f"ids 超出 MNIST Test 下标范围 [0, {len(y_test) - 1}]: "
                f"{out_of_range.tolist()}")
    else:
        rng = np.random.default_rng(config.seed)
        # 选择候选样本池：
        #   · label 为 None → 取【所有标签】的样本；
        #   · label 为某数字 → 只取该标签的样本。
        if config.label is None:
            pool = np.arange(len(y_test))
        else:
            pool = np.where(y_test == config.label)[0]
        # 选择抽取数量：
        #   · n_sample 为 None 或 == -1 → 取【全部】符合条件的样本（即整个样本池）；
        #   · n_sample > 0             → 从样本池中随机抽取该数量（不超过池大小时不重复抽取）。
        if config.n_sample is None or config.n_sample == -1:
            idx_list = rng.permutation(pool)
        elif config.n_sample > 0:
            size = min(config.n_sample, len(pool))
            idx_list = rng.choice(pool, size=size, replace=False)
        else:
            raise ValueError(f"n_sample 非法: {config.n_sample}（应设为 None / -1 / 正整数）")

    # 处理状况打印器（并行 / 串行共用）：每 progress_every 个 Images 打印一行。
    #   total = JSON 数 × 每个 JSON 的图片数；同时统计每个 JSON 各自的进度。
    progress = _ProgressReporter(
        [os.path.splitext(os.path.basename(p))[0] for p in json_paths],
        len(idx_list), every=config.progress_every)

    # 结果收集：存储形式（每个图片 ID 一条记录，最终写成 Classification Results JSON）
    #   {"id": 图片 ID,
    #    "label": 7,                            # 该图片在 MNIST 里的原始真实标签（0~9）
    #    "classification": {"class": "digit_7", "probability": 0.402},  # ★ 分类结果（取最大 Similarity）
    #    "predictions": [
    #        {"class": "digit_7",
    #         "total_similarity": 0.402,    # 总的 Similarity（通常 = α·Visual + (1-α)·Rule；
    #                                       #   Rule 取默认 1.0（无连续项 / 退化 rule）时仍按 α 加权）
    #         "visual_similarity": 0.55,    # Visual Similarity
    #         "rule_similarity": 0.25},     # Rule Similarity（Ellipse 也计入；无连续项 / 退化 rule = 1.0）
    #        {"class": "digit_1", ...}]}
    # —— 多个 JSON 各自独立运行，各自在该 ID 下产生一项 prediction（类别 = JSON 名不含后缀）。
    # —— 全部跑完后，对同一个 ID 用 classification_function 在各类别里取最大 Similarity → classification。
    _candidates_by_id = {}   # id -> [[类别, 总的 Similarity], ...]
    _label_by_id = {}        # id -> 原始真实标签（MNIST label）
    _matching_by_id = {}     # id -> {类别: matching 摘要}（逐类别的三项相似度，写盘 / 分类用）

    # 决定是否走并行分支：
    #   · 提供 on_sample 回调时强行串行（回调无法跨进程）。
    #   · 关闭 parallel 时串行。
    _use_parallel = bool(config.parallel) and on_sample is None

    progress.start()

    if _use_parallel:
        # ---------- 并行分支：多进程（JSON × Images 两层同时并行） ----------
        _POOL_X_TEST = x_test
        _POOL_Y_TEST = y_test
        # 每个 Digit JSON 只在主进程读一次；worker 直接复用解析好的 digit_node。
        _digit_nodes = {_p: load_digit_node(_p) for _p in json_paths}
        _candidates_by_id, _label_by_id, _matching_by_id = _run_parallel(
            json_paths, idx_list, progress, verbose=config.verbose,
            seed=config.seed, basic_props=load_basic_props(),
            n_workers=_config_n_workers(config), chunk_size=config.chunk_size,
            digit_nodes=_digit_nodes)
        if config.verbose:
            print("")

    # ---------- 串行分支：逐 JSON 逐图片（调试 / on_sample 回调） ----------
    # 外层循环：每个 JSON 文件独立运行一遍 Digit Recognition（互不混用，相当于一个循环）。
    if not _use_parallel:
        _basic_props = load_basic_props()
        for json_path in json_paths:
            json_name = os.path.basename(json_path)
            json_stem = os.path.splitext(json_name)[0]   # JSON 文件名（不含后缀）
            if config.verbose:
                print(f"==== JSON: {json_name} ====")

            # 每个 Digit JSON 只读一次（不逐张图片重复读盘 + json.load）。
            digit_node = load_digit_node(json_path)

            for idx in idx_list:
                # 与并行分支同一套派生种子（_task_seed）：串行（调试 / on_sample 回调）
                # 与并行（生产）在【同一 seed】下必须得到完全一致的识别结果。
                if config.seed is not None:
                    np.random.seed(_task_seed(config.seed, int(idx), json_stem))
                # 一次只用一个 JSON 的 digit_node 给 Recognition
                r = DR.multi_rule_detection_function(
                    x_test[idx], digit_node=digit_node, basic_props=_basic_props)
                sim = r["similarity"]
                # 只拿【分类要用的】概率 = ★ CM 的匹配概率（Image ↔ Digit
                # = 各条 Single Rule 匹配概率的最大值）；它来自 CM，不是本程序的 visual_similarity。
                probability = float(r.get("matching_probability", 0.0) or 0.0)
                # 记录：图片 ID 下追加一项 [类别(JSON 文件名不含后缀), 概率]
                _candidates_by_id.setdefault(int(idx), []).append(
                    [json_stem, probability])
                # 记录该类别的 matching 摘要（同一个 image 的不同 multi-rule 结果，分类时取最大）
                _matching_by_id.setdefault(int(idx), {})[json_stem] = \
                    _matching_summary(json_stem, r)
                # 记录原始真实标签（每张图固定不变，重复赋值即可）
                _label_by_id[int(idx)] = int(y_test[idx])
                if config.verbose:
                    print(f"  [{json_stem}] idx={int(idx):<6} "
                          f"matching_probability={probability:.3f} "
                          f"visual_similarity={r.get('visual_similarity_probability', 0.0):.3f} "
                          f"hit_def={r.get('def_index', -1)} "
                          f"({sim['covered']}/{sim['total']})")
                # 回调：把【该样本的完整识别结果】交给调用方（例如 tests/test_vic.py 的绘图）。
                #   本文件只负责把结果交出去，不含任何可视化代码。
                if on_sample is not None:
                    on_sample(int(idx), int(y_test[idx]), json_name, r)
                # 处理状况：每 progress_every 张 Images 打印一行（与并行模式同格式）。
                progress.update(json_stem, probability, int(idx))

            if config.verbose:
                print(f"  done: {len(idx_list)} samples\n")

    progress.finish()

    # —— 整理 predictions：每个 ID 的类别按【总的 Similarity】从大到小排序 ——
    #   每条 prediction = 一个类别（JSON）的三项相似度：
    #     total_similarity  总的 Similarity = P(Image ↔ Digit)（通常 = 后两项的加权和）
    #                       = α·Visual Similarity + (1-α)·Rule Similarity（各条 Single Rule 取最大）
    #                       ★ Rule 取默认 1.0（无连续项 / 退化 rule）时
    #                         total 仍 = α·Visual + (1-α)·1.0，α 仍生效
    #     visual_similarity Visual Similarity（该 Set 的 Visual 项）
    #     rule_similarity   Rule Similarity（该 Set 的 Rule 项；所有 Object 都计入 Σ/N；
    #                       无连续项 / 退化 rule = 1.0）
    classification_results = []
    for idx in sorted(_candidates_by_id):
        details = _matching_by_id.get(idx, {})
        preds = []
        for cls, prob in _candidates_by_id[idx]:
            d = details.get(cls) or {}
            preds.append({
                "class": cls,
                "total_similarity": float(prob),
                "visual_similarity": (None if d.get("visual_similarity") is None
                                      else float(d["visual_similarity"])),
                "rule_similarity": (None if d.get("rule_similarity") is None
                                    else float(d["rule_similarity"])),
            })
        preds.sort(key=lambda p: p["total_similarity"], reverse=True)
        classification_results.append({"id": idx,
                                       "label": _label_by_id.get(idx),
                                       "predictions": preds})

    # —— Classification Function：同一个 image 的多个 multi-rule 匹配结果 → 取最大 Similarity ——
    #   · 每个类别（JSON）的 Similarity = 该 multi-rule 的 matching_probability（已写进 predictions）；
    #   · _matching_by_id 里带着该类别的 Visual / Rule 分项，一并传给 classification_function 便于追溯；
    #   · 每次运行都【覆盖】写盘，predictions 与 _matching_by_id 一定同源，分类结果与 predictions 永远一致。
    for rec in classification_results:
        details = _matching_by_id.get(rec["id"], {})
        entries = []
        for pred in rec["predictions"]:
            cls = pred["class"]
            entry = {"class": cls, "matching_probability": pred["total_similarity"]}
            if cls in details:
                entry["matching"] = details[cls]
            entries.append(entry)
        cls_result = classification_function(entries)
        rec["classification"] = {"class": cls_result["class"],
                                 "probability": cls_result["probability"]}

    def _fmt_prediction(pred):
        """单条 prediction（一个类别的三项相似度）多行展开，一项一行便于肉眼核对。"""
        return ("      {\n"
                f'        "class": {_json.dumps(pred.get("class"), ensure_ascii=False)},\n'
                '        "total_similarity": '
                f'{_json.dumps(pred.get("total_similarity"), ensure_ascii=False)},\n'
                '        "visual_similarity": '
                f'{_json.dumps(pred.get("visual_similarity"), ensure_ascii=False)},\n'
                '        "rule_similarity": '
                f'{_json.dumps(pred.get("rule_similarity"), ensure_ascii=False)}\n'
                "      }")

    def _fmt_record(rec):
        """单条记录的多行展开：classification 一行，每个 prediction 独占一段，其余字段各占一行。"""
        preds = ",\n".join(_fmt_prediction(p) for p in rec["predictions"])
        return ("  {\n"
                f'    "id": {rec["id"]},\n'
                f'    "label": {_json.dumps(rec.get("label"), ensure_ascii=False)},\n'
                '    "classification": '
                f'{_json.dumps(rec.get("classification"), ensure_ascii=False)},\n'
                '    "predictions": [\n'
                f"{preds}\n"
                "    ]\n"
                "  }")

    # —— 写盘：始终【覆盖】原文件（"w" 直接截断同名文件），不做追加 / 不合并历史内容 ——
    #   输出目录（默认 tmp/）需已存在，这里不自动创建。
    out_json = config.results_json
    if not os.path.isabs(out_json):
        out_json = os.path.join(_ROOT_DIR, out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        f.write("[\n")
        f.write(",\n".join(_fmt_record(r) for r in classification_results))
        f.write("\n]\n")
    if config.verbose:
        print(f"[image_recognition] classification results saved to {out_json} "
              f"(overwrite; "
              f"{len(classification_results)} records × "
              f"{sum(len(r['predictions']) for r in classification_results)} prediction entries)")

    # —— 总运行时长：全部结束（含分类与写盘）后最后打印一行 ——
    # 格式与进度行的 elapsed / ETA 一致（_fmt_hms），另附秒数与识别规模便于对照。
    _total_s = time.perf_counter() - _t_main
    print(f"[image_recognition] total running time: {_fmt_hms(_total_s)} "
          f"({_total_s:.2f} s | {len(idx_list)} MNIST images × "
          f"{len(json_paths)} JSON = {len(idx_list) * len(json_paths)} recognitions)")

    return classification_results


if __name__ == "__main__":
    main()

