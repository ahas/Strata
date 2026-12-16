"""CPU-only regression for repeated tool-call steering: python -m unittest serve.test_tool_loop_recovery."""
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, tool_loop_recovery_prompt

ROOT = Path(__file__).resolve().parents[1]

USER = {"role": "user", "content": "Find the files in the repository"}


def assistant_call(name="Glob", arguments=None):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name,
                                         "arguments": {"path": ".", "pattern": "**/*"} if arguments is None else arguments}}]}


def tool_result(content="README.md\nsrc/\n"):
    return {"role": "tool", "content": content}


def repeated_history(result="README.md\nsrc/\n"):
    return [dict(USER), assistant_call(), tool_result(result), assistant_call(), tool_result(result)]


class ToolLoopRecoveryHelper(unittest.TestCase):
    def test_repeated_call_and_result_returns_a_hint_naming_the_tool(self):
        hint = tool_loop_recovery_prompt(repeated_history())
        self.assertIsNotNone(hint)
        self.assertIn("Glob", hint)
        self.assertIn("different tool call", hint)

    def test_same_call_with_a_changed_result_is_not_a_repeat(self):
        messages = [dict(USER), assistant_call(), tool_result("first result"),
                    assistant_call(), tool_result("second result")]
        self.assertIsNone(tool_loop_recovery_prompt(messages))

    def test_a_novel_last_call_is_not_a_repeat(self):
        messages = [dict(USER), assistant_call(), tool_result("README.md"),
                    assistant_call("Read", {"file_path": "README.md"}), tool_result("# Title")]
        self.assertIsNone(tool_loop_recovery_prompt(messages))

    def test_an_exchange_with_an_image_is_skipped(self):
        image_result = {"role": "tool", "content": [{"type": "text", "text": "description of image"},
                                                     {"type": "image", "source": "/tmp/a.png"}]}
        messages = [dict(USER), assistant_call(), tool_result("same"),
                    assistant_call("Read", {"file_path": "a.png"}), image_result,
                    assistant_call(), tool_result("same")]
        # the image exchange is skipped, and the last exchange still matches the earlier text one
        self.assertIsNotNone(tool_loop_recovery_prompt(messages))
        only_image = [dict(USER), assistant_call("Read", {"file_path": "a.png"}), image_result,
                      assistant_call("Read", {"file_path": "a.png"}), dict(image_result)]
        self.assertIsNone(tool_loop_recovery_prompt(only_image))


class ToolLoopRecoveryService(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "ok", max_context=131072), self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def prompt(self, messages, enabled):
        self.svc.tool_loop_recovery = enabled
        ids, _, _ = self.svc.prepare(messages, [], {"enable_thinking": False}, 128)
        return self.tok.decode(ids)

    def test_service_prompt_carries_the_hint_and_the_request_is_untouched(self):
        messages = repeated_history()
        before = [dict(message) for message in messages]
        prompt = self.prompt(messages, True)
        self.assertIn("You already called Glob", prompt)
        self.assertIn("Do not repeat this tool call", prompt)
        self.assertEqual(messages, before)

    def test_disabled_config_adds_nothing(self):
        prompt = self.prompt(repeated_history(), False)
        self.assertNotIn("Do not repeat this tool call", prompt)

    def test_a_fresh_call_gets_no_hint(self):
        messages = [dict(USER), assistant_call("Read", {"file_path": "README.md"}), tool_result("# Title")]
        prompt = self.prompt(messages, True)
        self.assertNotIn("Do not repeat this tool call", prompt)


if __name__ == "__main__":
    unittest.main()
