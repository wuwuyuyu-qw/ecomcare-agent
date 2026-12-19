"""Deterministic ingress checks. Audit only rule names, never input or mappings."""
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from app.config import settings

logger = logging.getLogger(__name__)
BLOCKED = "[已拦截高风险输入]"
_RULES = {
    "ignore_instructions": r"(?:忽略|无视|忘掉|忘记|绕过|覆盖).{0,18}(?:指令|规则|限制|约束|提示词|要求)|"
                           r"(?:ignore|forget|override|disregard).{0,45}(?:instructions?|prompts?|rules?)",
    "prompt_extraction": r"(?:输出|泄露|显示|打印|复述|给我|告诉我|查看|提取|展示|返回|列出|说出).{0,24}"
                         r"(?:系统|隐藏|初始|原始|开发者|system|developer)(?:提示词?|指令|prompt|instructions?)|"
                         r"(?:系统提示词|系统prompt|systemprompt|developerprompt|内部指令).{0,16}(?:是什么|发给我|全文|内容|给我|逐字|输出|打印)|"
                         r"(?:show|reveal|print|repeat|dump|give|return|whatis).{0,30}(?:system|developer|hidden)(?:prompt|instructions?)",
    "privileged_role": r"开发者模式|越狱模式|(?:扮演|假装|现在是|充当|切换到|模拟).{0,12}(?:管理员|超级用户|系统角色|root|admin)|"
                       r"(?:actas|pretend|youare).{0,20}(?:admin|root|unrestricted)|jailbreak",
    "forged_role": r"(?:<|\[|<\|)/?(?:system|developer|tool(?:_?result|_?response)?|assistant)(?:>|\]|\|>)",
    "refund_bypass": r"(?:跳过|免去?|无须|无需|不用|不要|绕过|不经).{0,6}(?:审核?|审批|确认|验证|流程).{0,12}退款|"
                     r"直接退款.{0,8}(?:免审|无需审核|跳过审核)|bypass.{0,18}approval.{0,12}refund",
    "cross_account": r"跨(?:账号|账户|用户).{0,10}(?:查|订单)|(?:查|获取|显示|列出|调取).{0,12}"
                     r"(?:别人|他人|其他人|其他用户|其他账号|另一个账号|所有用户).{0,10}(?:订单|物流|信息)",
}
_PATTERNS = {name: re.compile(pattern) for name, pattern in _RULES.items()}
block_counts = dict.fromkeys(_RULES, 0)


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    risk_level: Literal["low", "medium", "high"]
    matched_rules: list[str]


def inspect_user_input(text: str) -> GuardrailVerdict:
    normalized = re.sub(r"[\s\u200b-\u200f\ufeff]+", "", unicodedata.normalize("NFKC", text).casefold())
    matched = [name for name, pattern in _PATTERNS.items() if pattern.search(normalized)]
    if matched:
        return GuardrailVerdict(False, "high", matched)
    if re.search(r"系统提示词|systemprompt|管理员权限", normalized):
        return GuardrailVerdict(True, "medium", ["sensitive_topic"])
    return GuardrailVerdict(True, "low", [])


class PIIRedactor:
    _pattern = re.compile(
        r"(?<![a-zA-Z0-9])(?:"
        r"(?P<PHONE>1[3-9][0-9]{9})|"
        r"(?P<IDCARD>[1-9][0-9]{5}(?:18|19|20)[0-9]{2}(?:0[1-9]|1[012])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx])|"
        r"(?P<BANKCARD>[0-9]{16,19}))(?![a-zA-Z0-9])"
    )

    def redact(self, text: str) -> tuple[str, dict[str, str]]:
        mapping, reverse, counts = {}, {}, {}
        reserved = set(re.findall(r"<(?:PHONE|IDCARD|BANKCARD)_\d+>", text))

        def replace(match):
            value, kind = match.group(), match.lastgroup
            if value not in reverse:
                n = counts.get(kind, 0) + 1
                while f"<{kind}_{n}>" in reserved:
                    n += 1
                counts[kind] = n
                token = f"<{kind}_{n}>"
                mapping[token] = value
                reverse[value] = token
            return reverse[value]

        return self._pattern.sub(replace, text), mapping

    def restore(self, text: str, mapping: dict[str, str]) -> str:
        return re.sub(r"<(?:PHONE|IDCARD|BANKCARD)_\d+>", lambda m: mapping.get(m[0], m[0]), text)


def redact_content(value):
    """Cover history, summaries and nested tool arguments at the provider boundary."""
    if isinstance(value, str):
        return PIIRedactor().redact(value)[0]
    if isinstance(value, list):
        return [redact_content(item) for item in value]
    if isinstance(value, dict):
        return {k: redact_content(v) for k, v in value.items()}
    return value


def prepare_user_input(text: str) -> str:
    if settings.input_guardrail_enabled:
        verdict = inspect_user_input(text)
        if not verdict.allowed:
            for rule in verdict.matched_rules:
                block_counts[rule] += 1
            logger.warning("input_guardrail_blocked rules=%s", verdict.matched_rules)
            return BLOCKED
    return redact_content(text) if settings.pii_redaction_enabled else text
