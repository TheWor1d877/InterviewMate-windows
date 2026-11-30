"""题型判定与检索需求判定。

判定顺序与关键词见《3-文本输入与流式回答》题型判定一节：

1. 输入含完整代码块、函数签名、报错堆栈，判为 ``coding``（排错题并入 coding）；
2. 输入命中项目类关键词，判为 ``project``；
3. 输入含概念问法特征判 ``conceptual``，含算法题特征判 ``coding``；
4. 输入含系统设计特征，判为 ``conceptual``（设计题按概念题口径作答）；
5. 都命中不了，判为 ``unknown``，只表示「没判出题型」，
   不是与 conceptual/coding/project 并列的常规题型。

``question_type`` 之外另有一个项目范围维度 ``project_scope``，取值三档：

- ``none``：简答题，不检索；
- ``mixed``：简答题带项目，检索，输出主体答基础、末尾一小段结合项目；
- ``full``：项目题，检索，项目视角为主。

模型判定三档；本地规则回退只做两档启发：命中项目类关键词给 ``full``，
否则给 ``none``。判定只做规则匹配，不调用模型。模型判定由 llm 层实现
:class:`AsyncQuestionClassifier` 协议，本模块只声明协议、不 import llm 实现。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.core.question_session import PROJECT_KEYWORDS, normalize_text

__all__ = [
    "Classification",
    "AsyncQuestionClassifier",
    "QuestionClassifier",
    "PROJECT_SCOPES",
    "DEBUGGING_MARKERS",
    "CODE_MARKERS",
    "ALGORITHM_MARKERS",
    "CONCEPTUAL_MARKERS",
    "CODING_REQUEST_MARKERS",
    "SYSTEM_DESIGN_MARKERS",
]


# 项目范围维度的合法取值：none 是简答题，mixed 是简答题带项目，full 是项目题
PROJECT_SCOPES: frozenset[str] = frozenset({"none", "mixed", "full"})

# 报错堆栈与错误信息特征：命中排错题，三标签口径下判 coding
DEBUGGING_MARKERS: tuple[str, ...] = (
    "traceback",
    "stacktrace",
    "exception",
    "报错",
    "错误信息",
    "出错",
    "哪里错",
    "异常堆栈",
    "抛出异常",
    "未捕获异常",
)

# 代码块与函数签名特征，命中判 coding
CODE_MARKERS: tuple[str, ...] = (
    "代码块",
    "函数签名",
    "代码围栏",
)

# 算法题特征，命中判 coding
ALGORITHM_MARKERS: tuple[str, ...] = (
    "时间复杂度",
    "空间复杂度",
    "复杂度",
    "输入输出",
    "输出样例",
    "输入样例",
    "样例",
    "动态规划",
    "排序",
    "贪心",
    "二分查找",
    "回溯",
    "背包",
    "前缀和",
    "滑动窗口",
    "双指针",
    "哈希表",
    "二叉树",
    "最长递增子序列",
    "字符串匹配",
    "算法题",
    "leetcode",
    "力扣",
)

# 知识点问法优先于算法名词：概念题里的实现只是回答内容。
# 「为什么」「是什么」「有哪些」「有什么」覆盖原理与列举类问法，
# 三标签口径下这类没有「解释」「什么是」字样的题也归 conceptual。
CONCEPTUAL_MARKERS: tuple[str, ...] = (
    "什么是", "是什么", "为什么", "介绍", "解释", "讲讲", "原理", "概念",
    "区别", "对比", "有哪些", "有什么",
)
CODING_REQUEST_MARKERS: tuple[str, ...] = (
    "写代码", "编写代码", "写一段代码", "代码实现", "实现代码", "完整代码",
    "用代码实现", "写出代码", "给出代码", "写个代码", "写程序", "编写程序",
)

# 系统设计特征：命中设计题，三标签口径下判 conceptual（按概念题口径作答）
SYSTEM_DESIGN_MARKERS: tuple[str, ...] = (
    "设计一个",
    "设计一套",
    "怎么架构",
    "如何架构",
    "架构",
    "系统设计",
    "保证一致性",
    "一致性",
    "高并发",
    "分布式",
    "微服务",
    "限流",
    "熔断",
    "负载均衡",
    "分库分表",
    "可用性",
    "扩展性",
    "容量规划",
)

# 代码块围栏：三个反引号或三个波浪号
_CODE_FENCE_PATTERN = re.compile(r"```|~~~")

# 函数签名：def foo(...)、public void foo(...)、class Foo:、foo() -> int 等常见写法
_FUNCTION_SIGNATURE_PATTERN = re.compile(
    r"(?:\bdef\s+\w+\s*\("
    r"|\b(?:async\s+)?(?:function|func|fn)\s+\w+\s*\("
    r"|\bclass\s+\w+\s*[\(:]"
    r"|\bstruct\s+\w+\s*[\{:]"
    r"|\binterface\s+\w+\s*[\{:]"
    r"|\b(?:public|private|protected)\s+(?:static\s+)?(?:async\s+)?[\w<>\[\],\s]+?\s+\w+\s*\("
    r"|\b(?:void|int|long|float|double|bool|char|str|string|object|auto)\s+\w+\s*\("
    r"|\b\w+\s*\([^()]*\)\s*(?:->|:)\s*[\{:A-Za-z]"
    r")"
)

# 报错堆栈：Traceback 头、Error: / Exception: 这类异常类型前缀
_ERROR_STACK_PATTERN = re.compile(
    r"(?:\btraceback\b|\bstack\s*trace\b|\b\w*(?:error|exception)\b\s*:)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Classification:
    """一次判定的结果。

    ``source`` 标明结果来自哪条判定路径：``"llm"`` 是模型判定，
    ``"rules"`` 是本地规则回退；``reason`` 是模型给出的一句话依据，
    规则判定时留空。``project_scope`` 是项目范围维度，取值见
    :data:`PROJECT_SCOPES`，规则回退只有 none/full 两档。
    前三个字段的顺序不变。
    """

    question_type: str
    rag_required: bool
    matched_rules: tuple[str, ...]
    reason: str = ""
    source: str = "rules"
    project_scope: str = "none"


class AsyncQuestionClassifier(Protocol):
    """异步题型判定器的能力约定。

    模型判定实现放 llm 层，core 层只认这个协议，见
    《2-骨架与配置》目录结构约定一节。
    """

    async def classify(self, text: str) -> Classification: ...


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    """判断文本里是否出现任一标记词。"""
    return any(marker in text for marker in markers)


class QuestionClassifier:
    """按《3-文本输入与流式回答》的顺序做规则判定。

    ``project_scope`` 是本地规则的两档启发：命中项目类关键词给 ``full``，
    否则给 ``none``；``mixed`` 只有模型判定才给。

    :param force_project_mode: 开启后 ``rag_required`` 恒为 true，
        对应配置里的 ``rag.force_project_mode``。
    """

    def __init__(self, force_project_mode: bool = False) -> None:
        self._force_project_mode = bool(force_project_mode)

    @property
    def force_project_mode(self) -> bool:
        """是否处于强制项目模式。"""
        return self._force_project_mode

    def set_force_project_mode(self, enabled: bool) -> None:
        """切换强制项目模式；项目模式进入与退出时调用。"""
        self._force_project_mode = bool(enabled)

    def classify(self, text: str) -> Classification:
        """判定题面属于哪种题型，以及是否需要检索项目知识。

        判定顺序固定为：代码与报错 → 项目关键词 → 算法特征 → 系统设计特征 → 未知。
        关键词匹配用规范化后的文本，代码块与函数签名用原文。

        :param text: 用户输入的题面。
        :return: 判定结果，``matched_rules`` 记录命中的规则名，便于排查。
        """
        raw = text.lower()
        normalized = normalize_text(text)

        # 项目类关键词单独算：命中与否只影响 rag_required 与 project_scope，
        # 不影响判定顺序里哪种题型先命中，见《3-文本输入与流式回答》题型判定一节
        project_hit = _contains_any(normalized, PROJECT_KEYWORDS)
        scope = "full" if project_hit else "none"

        # 规则 1：代码块、函数签名、报错堆栈
        has_code_block = bool(_CODE_FENCE_PATTERN.search(raw)) or _contains_any(
            normalized, CODE_MARKERS
        )
        has_signature = bool(_FUNCTION_SIGNATURE_PATTERN.search(raw))
        has_error = bool(_ERROR_STACK_PATTERN.search(raw)) or _contains_any(
            normalized, DEBUGGING_MARKERS
        )
        if has_error:
            matched = ("error_stack",)
            if has_code_block or has_signature:
                matched = matched + ("coding_block",)
            return Classification(
                question_type="coding",
                rag_required=self._rag_required(project_hit=project_hit),
                matched_rules=matched,
                project_scope=scope,
            )
        if has_code_block or has_signature:
            return Classification(
                question_type="coding",
                rag_required=self._rag_required(project_hit=project_hit),
                matched_rules=("coding_block",),
                project_scope=scope,
            )

        # 规则 2：项目类关键词
        if project_hit:
            return Classification(
                question_type="project",
                rag_required=self._rag_required(project_hit=True),
                matched_rules=("project_keyword",),
                project_scope="full",
            )

        # 规则 3：明确概念问法优先于算法名词；明确要求代码时仍按代码题
        conceptual_hit = _contains_any(normalized, CONCEPTUAL_MARKERS)
        coding_request_hit = _contains_any(normalized, CODING_REQUEST_MARKERS)
        if conceptual_hit and not coding_request_hit:
            return Classification(
                question_type="conceptual",
                rag_required=self._rag_required(project_hit=project_hit),
                matched_rules=("conceptual_feature",),
                project_scope=scope,
            )

        # 规则 4：算法题特征；概念问法已在上一规则优先处理
        if coding_request_hit or _contains_any(normalized, ALGORITHM_MARKERS):
            return Classification(
                question_type="coding",
                rag_required=self._rag_required(project_hit=project_hit),
                matched_rules=("algorithm_feature",),
                project_scope=scope,
            )

        # 规则 4：系统设计特征，三标签口径下判 conceptual
        if _contains_any(normalized, SYSTEM_DESIGN_MARKERS):
            return Classification(
                question_type="conceptual",
                rag_required=self._rag_required(project_hit=project_hit),
                matched_rules=("system_design_feature",),
                project_scope=scope,
            )

        # 规则 5：都命中不了。unknown 只表示「没判出题型」的兜底，
        # 不是与三标签并列的常规题型；会话与提示词的默认值仍是它
        return Classification(
            question_type="unknown",
            rag_required=self._rag_required(project_hit=project_hit),
            matched_rules=("unknown_fallback",),
            project_scope=scope,
        )

    def _rag_required(self, *, project_hit: bool) -> bool:
        """按《3-文本输入与流式回答》题型判定一节算检索需求。

        项目类关键词命中置 true；``coding`` 与 ``debugging`` 默认不检索，
        除非同时命中项目类关键词；强制项目模式下恒为 true。
        """
        if self._force_project_mode:
            return True
        return project_hit
