import unittest
from pathlib import Path

from db import Database
from layer1 import build_layer1_prompt
from layer2 import Layer2Executor
from learning import apply_draft_to_memories, format_draft_for_review


class TestLearningAndAntiMeddling(unittest.TestCase):
    def setUp(self) -> None:
        self.db_file = Path("/tmp/test_daz_learning.db")
        if self.db_file.exists():
            self.db_file.unlink()
        self.db = Database(database_url="", sqlite_path=str(self.db_file))
        self.executor = Layer2Executor("123:FAKE", self.db)

    def tearDown(self) -> None:
        if self.db_file.exists():
            self.db_file.unlink()

    def test_learning_mode_saves_style_and_rules_after_approval(self) -> None:
        cid = -100999
        res_on = self.executor.execute({"action": "set_learning_mode", "enabled": True}, {"chat_id": cid})
        self.assertTrue(res_on["ok"])
        self.assertTrue(self.db.get_chat_settings(cid)["learning_mode"])

        draft = self.db.create_learning_draft(
            cid,
            source_label="Skeld",
            summary="Group talks casually in Hinglish.",
            draft_data={
                "summary": "Group talks casually in Hinglish.",
                "when_to_reply": ["Stay quiet during 1-on-1 banter unless Daz is mentioned"],
                "how_to_reply": ["Keep replies short and skip repetitive greetings"],
                "conversation_style": ["Members use short Hinglish replies with light emojis"],
                "knowledge_items": [{"key": "avoid_meddling", "value": "Don't interrupt Amo and Kuromi"}],
            },
        )
        # Must NOT auto-save to memories before approval
        self.assertEqual(self.db.list_memories(cid), [])
        review_text = format_draft_for_review(draft)
        self.assertIn("Conversation style & human behavior", review_text)
        self.assertIn(f"/learn approve {draft['id']}", review_text)

        # Approve via Layer 2
        app_res = self.executor.execute({"action": "approve_learning_draft", "draft_id": draft["id"]}, {"chat_id": cid})
        self.assertTrue(app_res["ok"])
        self.assertEqual(app_res["result"]["saved_items"], 4)

        mems = {m["mem_key"]: m["mem_value"] for m in self.db.list_memories(cid)}
        self.assertIn(f"rule_when_to_reply_{draft['id']}", mems)
        self.assertIn(f"rule_how_to_reply_{draft['id']}", mems)
        self.assertIn(f"style_human_behavior_{draft['id']}", mems)
        self.assertEqual(mems["kb_avoid_meddling"], "Don't interrupt Amo and Kuromi")

    def test_prompt_has_anti_meddling_and_no_public_chat_reader(self) -> None:
        prompt = build_layer1_prompt(
            user_text="wyd",
            context_snapshot={"directly_addressed": False, "reply_is_self": False, "reply_is_other_user": True},
            saved_commands=[],
            history=[],
        )
        self.assertIn("reply_is_other_user", prompt)
        self.assertIn("last_sender_was_self", prompt)
        self.assertIn("group rules", prompt.lower())
        self.assertIn("`{\"action\": \"ignore\"}`", prompt.lower())
        self.assertNotIn("read_public_chat", prompt)
        self.assertNotIn("train_public_chat", prompt)


    def test_recent_messages_rolling_buffer_caps_at_80(self) -> None:
        cid = -100777
        for i in range(1, 96):
            self.db.record_message(cid, i, 1, "amo", f"msg {i}")
        rows = self.db.get_recent_messages(cid, limit=120)
        self.assertEqual(len(rows), 80)
        self.assertEqual(rows[0]["message_id"], 16)
        self.assertEqual(rows[-1]["message_id"], 95)


    def test_markdown_fixes_tg_comma_typo(self) -> None:
        from layer1 import markdown_to_telegram_html
        html_out = markdown_to_telegram_html("[Amo](tg,//user?id=6879860873)")
        self.assertEqual(html_out, '<a href="tg://user?id=6879860873">Amo</a>')


if __name__ == "__main__":
    unittest.main()
