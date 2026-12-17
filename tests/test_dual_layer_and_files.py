import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from db import Database
from layer1 import build_layer1_prompt, format_chat_reply
from layer2 import Layer2Executor


class TestDualLayerAndSendFile(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.db = Database(sqlite_path=str(self.db_path))
        self.executor = Layer2Executor("fake-token", self.db)
        self.chat_id = -100123456

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_send_file_sanitizes_filename_and_returns_content(self) -> None:
        res = self.executor.execute(
            {
                "action": "send_file",
                "filename": "../../my note!.md",
                "content": "# Hello\nExample markdown.",
                "caption": "Here you go.",
            },
            {"chat_id": self.chat_id},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["method"], "send_file")
        self.assertEqual(res["filename"], "my_note_.md")
        self.assertEqual(res["file_content"], "# Hello\nExample markdown.")
        self.assertEqual(res["caption"], "Here you go.")

    def test_send_file_requires_content(self) -> None:
        res = self.executor.execute(
            {"action": "send_file", "filename": "empty.md", "content": ""},
            {"chat_id": self.chat_id},
        )
        self.assertFalse(res["ok"])

    def test_format_chat_reply_uses_writer_endpoint_and_sanitizes(self) -> None:
        with patch("layer1.call_llm", return_value='Haan Amo, yahan hoon 😄"}\nWait—extra'):
            out = format_chat_reply(
                base_url="https://writer.example/v1",
                user_text="Anyone there?",
                router_decision={"action": "chat", "intent": "confirm presence", "reply": "Here"},
                history=[{"role": "User", "content": "Hi"}],
                memories=[{"mem_key": "style_human_behavior_1", "mem_value": "Casual Hinglish"}],
            )
        self.assertEqual(out, "Haan Amo, yahan hoon 😄")

    def test_format_chat_reply_falls_back_to_router_draft_on_error(self) -> None:
        with patch("layer1.call_llm", side_effect=RuntimeError("timeout")):
            out = format_chat_reply(
                base_url="https://writer.example/v1",
                user_text="Hi",
                router_decision={"action": "chat", "reply": "Hlo Amo 😊"},
            )
        self.assertEqual(out, "Hlo Amo 😊")

    def test_prompt_gives_ai_decision_control_and_send_file(self) -> None:
        prompt = build_layer1_prompt(
            user_text="Create an example md file and send me",
            context_snapshot={"chat_id": self.chat_id},
            saved_commands=[],
            history=[],
            memories=[],
        )
        self.assertIn("send_file", prompt)
        self.assertIn("YOU are in full control of whether to respond", prompt)
        self.assertNotIn('NEVER output `{"action": "ignore"}`', prompt)


if __name__ == "__main__":
    unittest.main()
