"""用模型判定题型与检索需求。

规则判定在 :mod:`app.core.question_classifier` 里，模型判定放在这里：
本模块实现 core 层声明的 :class:`~app.core.question_classifier.AsyncQuestionClassifier`
协议，core 层不 import 本模块，见《2-骨架与配置》目录结构约定一节。

一次判定只发一次非流式请求，要求模型只输出一段 JSON，取值是
``conceptual``、``coding``、``project`` 三个标签之一。system prompt 里
注入 ``config/projects.md`` 的项目清单，作为判定 ``project`` 的相关性依据。
``project_scope`` 与 ``rag_required`` 不再由模型输出，而是由标签推导：
``project`` 对应 ``full`` 与需要检索，其余两档对应 ``none`` 与不检索。
解析容错写到 :func:`_parse_classification`，出错一律抛 ``ValueError``，
超时交给 ``asyncio.wait_for``，都由上层回退到同步规则。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

from app.config import REPO_ROOT
from app.core.question_classifier import Classification

__all__ = [
    "JSONCompletionClient",
    "OpenAICompatQuestionClassifier",
    "LEGAL_QUESTION_TYPES",
    "DEFAULT_PROJECTS_PATH",
]


# 模型判定允许的题型：普通题、代码题、项目题三选一
LEGAL_QUESTION_TYPES: frozenset[str] = frozenset({"conceptual", "coding", "project"})

# 项目清单的默认位置：仓库根下 config/projects.md
DEFAULT_PROJECTS_PATH: Path = REPO_ROOT / "config" / "projects.md"

# 一次判定的超时（秒）：判定只决定要不要检索，不该拖住提交流程
_DEFAULT_TIMEOUT: float = 2.5
# 推理型分类模型会先花 token 思考，给正文留出余量；输出仍只解析一行 JSON
_DEFAULT_MAX_TOKENS: int = 512
# 判定要稳定，温度取 0
_DEFAULT_TEMPERATURE: float = 0.0
# 项目清单注入 prompt 的长度上限（字符）：清单太长时截断，防止撑爆判定请求
_MAX_PROJECTS_CHARS: int = 4000

# 判定提示词模板：只输出 type 与 reason 两个字段，规则里写明三标签的边界：
# 代码题只在明确要求写代码或题面自带代码时判，普通题不得硬扯项目。
# __PROJECTS_SECTION__ 占位在构建时替换成项目清单段（不用 str.format，
# 模板里的 JSON 示例自带花括号，format 会把它当占位符）
_SYSTEM_PROMPT_TEMPLATE: str = """你是面试辅助程序的题型判定器。只输出一行 JSON，不要代码块，不要解释，不要任何前后缀。
JSON 字段固定为：
{"type": "conceptual|coding|project", "reason": "不超过20字的中文依据"}

判定规则：
1. coding 指代码题：只有用户明确要求写代码、实现算法、给出完整代码，或者题面带代码块、报错堆栈，或者描述报错、异常、错误信息并询问怎么定位排查时，才判 coding。
   例：“实现一个快速排序算法”判 coding；“接口报错了，错误信息是 connection reset，怎么定位”判 coding。
2. project 指项目题：直接问求职者本人的项目、服务或经历时判 project；
   问“怎么做、如何实现、怎么用、如何设计”，且主题明确命中下面项目清单里的技术时，也判 project。
   例：“讲讲我的项目是怎么做的”判 project；“流式语音识别是怎么做的”判 project（前提是项目清单里有该技术）。
3. conceptual 指普通题：其余问题都判 conceptual，包括“什么是快速排序”“解释 TCP 三次握手”这类概念与通用知识题。
   纯定义、介绍、解释类问法（“什么是X”“介绍X”“解释X”）即使 X 出现在项目清单里，也判 conceptual，不判 project。
   例：“什么是流式语音识别”判 conceptual；“什么是快速排序”判 conceptual，不判 coding，也不判 project。
4. 不得把普通题硬判成 project：题目本身只是通用知识、与项目清单里的项目技术没有明显关系时，一律判 conceptual。
5. 拿不准时判 conceptual。
__PROJECTS_SECTION__
只输出 JSON，不要代码块。"""

# 项目清单段模板：清单非空时替换进上面的占位
_PROJECTS_SECTION_TEMPLATE: str = """求职者本人的项目清单（判定 project 的依据）：
__PROJECTS__

"""


class JSONCompletionClient(Protocol):
    """非流式 JSON 补全客户端的能力约定。

    真实实现是 :class:`~app.llm.openai_compat_client.OpenAICompatClient`，
    测试里注入假实现，本模块不关心底层怎么发请求。
    """

    async def complete_json(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str: ...


class OpenAICompatQuestionClassifier:
    """用模型判定题型与检索需求。

    :param client: 具备 ``complete_json`` 的非流式客户端。
    :param timeout: 单次判定的超时（秒），超时抛 ``TimeoutError``，
        由上层回退到同步规则。默认 2.5 秒。
    :param projects_profile: 注入 system prompt 的项目清单文本；
        None 时自动读 :data:`DEFAULT_PROJECTS_PATH`（读不到就用空清单），
        显式传空串表示不注入项目清单。
    """

    def __init__(
        self,
        client: JSONCompletionClient,
        *,
        timeout: float = _DEFAULT_TIMEOUT,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = _DEFAULT_TEMPERATURE,
        projects_profile: str | None = None,
    ) -> None:
        self._client = client
        self._timeout = float(timeout)
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)
        if projects_profile is None:
            projects_profile = _load_projects_profile()
        self._projects_profile = str(projects_profile)
        self._system_prompt = _build_system_prompt(self._projects_profile)

    async def classify(self, text: str) -> Classification:
        """发一次非流式请求，把模型回复解析成判定结果。

        :param text: 用户输入的题面。
        :return: 判定结果，``source`` 恒为 ``"llm"``。
        :raises ValueError: 回复不是合法 JSON，或字段缺失、取值非法。
        :raises TimeoutError: 超过 ``timeout`` 秒没有回复。
        """
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": text},
        ]
        raw = await asyncio.wait_for(
            self._client.complete_json(
                messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            ),
            timeout=self._timeout,
        )
        return _parse_classification(raw)


def _load_projects_profile(path: Path | None = None) -> str:
    """读项目清单文件，作为判定 ``project`` 的相关性依据注入 prompt。

    文件缺失、读取失败或解码失败都返回空串：清单是增强项，
    读不到不该拖住启动，判定 prompt 里就不注入项目段。
    内容超过 :data:`_MAX_PROJECTS_CHARS` 时截断，保留头部。

    :param path: 清单路径；None 时读 :data:`DEFAULT_PROJECTS_PATH`。
    """
    target = Path(path) if path is not None else DEFAULT_PROJECTS_PATH
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    text = text.strip()
    if len(text) > _MAX_PROJECTS_CHARS:
        text = text[:_MAX_PROJECTS_CHARS].rstrip()
    return text


def _build_system_prompt(projects_profile: str) -> str:
    """组装判定 system prompt，清单非空时注入项目段。

    :param projects_profile: 项目清单文本，空串时不注入项目段。
    """
    profile = projects_profile.strip()
    projects_section = ""
    if profile:
        projects_section = _PROJECTS_SECTION_TEMPLATE.replace("__PROJECTS__", profile)
    return _SYSTEM_PROMPT_TEMPLATE.replace("__PROJECTS_SECTION__", projects_section)


def _parse_classification(raw: str) -> Classification:
    """把模型回复解析成 :class:`Classification`。

    容错只做两件事：去掉 ``` 围栏，取第一个 ``{`` 到最后一个 ``}``。
    其余情况（非 JSON、缺字段、type 非法）一律抛 ``ValueError``，由上层回退规则。
    ``project_scope`` 与 ``rag_required`` 不由模型输出，按 ``type`` 推导：
    ``project`` 对应 ``full`` 与需要检索，``conceptual`` 与 ``coding``
    对应 ``none`` 与不检索，单一事实来源。回复里多带的字段一律忽略。

    :param raw: 模型回复的原文。
    """
    if not isinstance(raw, str):
        raise ValueError("题型判定回复不是字符串")
    text = raw.replace("```", "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("题型判定回复里没有 JSON 对象")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"题型判定回复不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("题型判定回复不是 JSON 对象")

    question_type = payload.get("type")
    if not isinstance(question_type, str) or question_type not in LEGAL_QUESTION_TYPES:
        raise ValueError(f"题型判定回复的 type 非法：{question_type!r}")

    reason = payload.get("reason")
    if not isinstance(reason, str):
        raise ValueError(f"题型判定回复的 reason 非法：{reason!r}")

    is_project = question_type == "project"
    return Classification(
        question_type=question_type,
        rag_required=is_project,
        matched_rules=("llm",),
        reason=reason.strip(),
        source="llm",
        project_scope="full" if is_project else "none",
    )