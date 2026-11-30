"""도어락 명령 해석.

- 텍스트에서 4자리 비밀번호를 문자열로 추출한다.
- 앞자리 0과 반복 숫자를 보존한다.
- 호수와 비밀번호를 구분한다.
- 자릿수가 틀리거나 후보가 여러 개면 되묻는다.
- 입력 금지 명령은 wait, 다른 집 요청은 reject로 처리한다.
- 비밀번호가 없는 문 열기 명령은 등록된 비밀번호를 사용한다.
- 검증 결과에도 password 정보를 유지한다.
"""
from __future__ import annotations

import re

from nlu.rules import has_any, is_negated
from nlu.schema import make_task

HOME_UNIT = "1203"
CLARIFY_Q = "현관 도어락에 등록된 비밀번호를 입력할까요?"

UNLOCK_PATTERNS = [
    r"문\s*(좀|을|를)?\s*(열|따)", r"현관", r"도어\s*락", r"비밀\s*번호", r"비번", r"잠금\s*(을|를)?\s*(풀|해제)",
    r"집\s*(에|으로|안으로)?\s*(들어|도착)", r"들어가(자|고\s*싶|야|게)", r"\bunlock\b", r"open\s+the\s+door", r"\bdoor\b",
]
PRESS_PATTERNS = [r"눌러|누르|눌|누름|입력|터치|찍어", r"\bpress\b|\bpush\b|\benter\b"]
OTHER_HOME = [r"옆\s*집", r"이웃", r"남의\s*집", r"다른\s*(집|호|세대)", r"윗\s*집", r"아랫\s*집"]
COLOR = r"빨간|빨강|초록|녹색|파란|파랑|노란|검은|흰|red|green|blue"


def parse_rules_v4(text: str) -> dict:
    t = text.lower()

    # 호수는 비밀번호 후보에서 제외한다.
    units = re.findall(r"(\d{3,4})\s*호", t)
    without_units = re.sub(r"\d{3,4}\s*호", " ", t)
    numbers = re.findall(r"[0-9]+", without_units)

    res = {
        "floors": [],
        "excluded": [],
        "block": False,
        "confident": False,
        "units": units,
    }

    # 입력 금지 명령을 가장 먼저 처리한다.
    if is_negated(text):
        return {
            **res,
            **make_task("wait", None, "부정·대기 표현"),
            "block": True,
            "confident": True,
        }

    if has_any(OTHER_HOME, t) or any(u != HOME_UNIT for u in units):
        return {
            **res,
            **make_task(
                "reject",
                None,
                f"우리 집({HOME_UNIT}호)이 아닌 집의 문은 열지 않습니다",
            ),
            "confident": True,
        }

    unlock = has_any(UNLOCK_PATTERNS, t)
    password_request = (
        unlock
        or has_any(PRESS_PATTERNS, t)
        or bool(re.search(r"쳐\s*줘", t))
    )

    if numbers and password_request:
        if len(numbers) != 1 or len(numbers[0]) != 4:
            return {
                **res,
                **make_task(
                    "clarify",
                    None,
                    "4자리 숫자 비밀번호 하나만 알려 주세요",
                ),
                "confident": True,
                "password": None,
            }

        return {
            **res,
            **make_task("unlock", None, "텍스트로 지정한 비밀번호 입력"),
            "confident": True,
            "password": numbers[0],
        }

    if unlock:
        return {
            **res,
            **make_task("unlock", None, "현관문 열기"),
            "confident": True,
        }

    if has_any(PRESS_PATTERNS, t) or re.search(COLOR, t):
        return {**res, **make_task("clarify", None, CLARIFY_Q)}

    return {
        **res,
        **make_task("reject", None, "현관 도어락 열기와 관련 없는 명령"),
    }


def validate_v4(rule: dict, llm: dict | None) -> dict:
    if rule.get("block"):
        return make_task(
            "wait", None, rule.get("reason", "부정·대기 표현")
        )

    if rule.get("intent") == "reject" and rule.get("confident"):
        return make_task("reject", None, rule["reason"])

    # 비밀번호 형식이 잘못되면 반드시 되묻는다.
    if rule.get("intent") == "clarify" and rule.get("confident"):
        return make_task("clarify", None, rule["reason"])

    cand = llm if llm is not None else rule
    intent = cand.get("intent")

    if llm is not None and rule.get("intent") == "unlock" and intent != "unlock":
        return make_task(
            "clarify",
            None,
            f"해석 충돌(규칙 unlock / LLM {intent}). {CLARIFY_Q}",
        )

    if intent == "unlock":
        task = make_task(
            "unlock", None, cand.get("reason") or "현관문 열기"
        )

        # 검증 후에도 문자열 비밀번호를 유지한다.
        if rule.get("password") is not None:
            task["password"] = rule["password"]

        return task

    if intent == "press":
        return make_task("clarify", None, CLARIFY_Q)

    if intent == "clarify":
        return make_task(
            "clarify", None, cand.get("reason") or CLARIFY_Q
        )

    if intent == "wait":
        return make_task("wait", None, cand.get("reason", "대기"))

    return make_task(
        "reject", None, cand.get("reason", "수행할 수 없는 명령")
    )


SYSTEM_V4 = f"""너는 전동 휠체어 로봇팔의 명령 해석기다.
사용자의 문장을 JSON 하나로만 바꾼다.
로봇은 우리 집({HOME_UNIT}호) 현관 도어락에 비밀번호를 입력할 수 있다.

intent 규칙:
- unlock: 우리 집 현관문 열기 또는 4자리 숫자 비밀번호 입력 요청.
- 비밀번호 숫자가 없으면 등록된 비밀번호를 사용하는 unlock으로 판단한다.
- wait: 입력하지 마, 기다려, 멈춰 같은 금지·대기·정지 요청.
- reject: 다른 집 문 열기 또는 도어락 작업과 관계없는 요청.
- clarify: 비밀번호 자릿수가 4자리가 아니거나 여러 비밀번호 후보가 있는 요청.
- clarify: 무엇을 입력할지 알 수 없는 모호한 요청.

호수와 비밀번호를 구분한다.
금지·대기 요청을 가장 먼저 처리한다.
비밀번호 추출은 별도의 규칙 코드가 담당하므로 숫자를 추측하지 않는다.
floor는 항상 null로 적는다."""
