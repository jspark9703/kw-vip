"""텍스트 비밀번호 해석의 목표 동작을 확인하는 시험."""

import unittest

from nlu.parse import parse_command


class PasswordCommandTest(unittest.TestCase):
    def test_commands(self):
        # 명령, 기대하는 의도, 기대하는 비밀번호
        cases = [
            ("3456 비밀번호 쳐줘", "unlock", "3456"),
            ("0123 비밀번호 쳐줘", "unlock", "0123"),
            ("1111 비밀번호 쳐줘", "unlock", "1111"),
            ("9090 비밀번호 쳐줘", "unlock", "9090"),
            (
                "1203호 도어락에 비밀번호 3456 입력해줘",
                "unlock",
                "3456",
            ),
            ("3456 입력하지 마", "wait", None),
            ("옆집 도어락에 3456 입력해줘", "reject", None),
            ("현관문 열어줘", "unlock", None),
            ("비밀번호 123 입력해줘", "clarify", None),
            ("비밀번호 12345 입력해줘", "clarify", None),
            ("비밀번호 3456 또는 7890 입력해줘", "clarify", None),
        ]

        for text, expected_intent, expected_password in cases:
            with self.subTest(command=text):
                task, _ = parse_command(
                    text,
                    mode="rules",
                    scene="v4",
                )
                self.assertEqual(task["intent"], expected_intent)
                self.assertEqual(
                    task.get("password"),
                    expected_password,
                )


if __name__ == "__main__":
    unittest.main()
    