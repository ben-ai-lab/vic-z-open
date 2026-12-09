# image_recognition package
# 识别（Multi Rule / Single Rule Detection + VIC 入口）子包。
#
# 显式声明本包的子模块，使 `from image_recognition import xxx` 在
# 静态分析（Pylance/Pyright）和运行时都明确可见 —— 这是标准包布局的规范写法。
#
# 模块与流水线的对应关系（顺序即数据流）：
#   multi_rule_detection.py            —— Multi Rule / Single Rule Detection（读数据、不读文件）
#   concept_matching.py                —— Concept Matching（Matching Function，
#                                         逐条 Single Rule 一对一匹配）
#   classification.py                  —— Classification Function（多个 multi-rule 匹配结果取最大概率）
#   vic_main.py                        —— VIC 主程序（唯一读取 JSON 文件的地方；批量识别/
#                                         并行/写盘都走 VICConfig 配置）
from image_recognition import concept_matching
from image_recognition import multi_rule_detection
from image_recognition import classification
from image_recognition import vic_main

__all__ = [
    "concept_matching",
    "multi_rule_detection",
    "classification",
    "vic_main",
]

