import tempfile
import unittest
from pathlib import Path

from db import Database
from layer1 import build_layer1_prompt, format_execution_reply, parse_json_decision
from layer2 import Layer2Executor


class TestReactionsAndArchive(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.db = Database(sqlite_path=str(self.db_path))
        self.executor = Layer2Executor("fake-token", self.db)
        self.chat_id = -100123456

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_record_update_and_remove_message_reactions(self) -> None:
        self.db.record_message_reaction(
            self.chat_id, 501, 42, username="Amo", full_name="Among Us", emojis=["👾"]
        )
        reacts = self.db.get_message_reactions(self.chat_id, 501)
        self.assertEqual(len(reacts), 1)
        self.assertEqual(reacts[0]["emojis"], ["👾"])
        self.assertEqual(reacts[0]["username"], "@amo")

        # User changes reaction to ❤️
        self.db.record_message_reaction(
            self.chat_id, 501, 42, username="Amo", full_name="Among Us", emojis=["❤️"]
        )
        reacts = self.db.get_message_reactions(self.chat_id, 501)
        self.assertEqual(len(reacts), 1)
        self.assertEqual(reacts[0]["emojis"], ["❤️"])

        # User removes reaction
        self.db.record_message_reaction(self.chat_id, 501, 42, emojis=[])
        self.assertEqual(self.db.get_message_reactions(self.chat_id, 501), [])

    def test_layer2_get_reactions_action(self) -> None:
        self.db.record_message(self.chat_id, 700, 999, "daz", "Reacted with 🔥.", is_bot=True)
        self.db.record_message_reaction(
            self.chat_id, 700, 42, username="amo", full_name="Amo", emojis=["❤️"]
        )
        res = self.executor.execute(
            {"action": "get_reactions", "message_id": "REPLY_MESSAGE"},
            {"chat_id": self.chat_id, "reply_message_id": 700, "self_bot_id": 999},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"]["target_message_id"], 700)
        self.assertEqual(res["result"]["reactions_on_message"][0]["emojis"], ["❤️"])
        self.assertEqual(res["result"]["recent_reactions"][0]["emojis"], ["❤️"])

    def test_clear_chat_history_archives_entries_without_deleting_archive(self) -> None:
        self.db.append_chat_history(self.chat_id, "User (Amo)", "We planned a movie night on Friday")
        self.db.append_chat_history(self.chat_id, "Assistant", "Sounds fun, what movie?")
        self.assertEqual(self.db.count_chat_archive(self.chat_id), 0)

        self.db.clear_chat_history(self.chat_id)
        self.assertEqual(self.db.get_chat_history(self.chat_id, limit=10), [])
        self.assertEqual(self.db.count_chat_archive(self.chat_id), 2)

        hits = self.db.search_chat_archive(self.chat_id, query="movie night")
        self.assertEqual(len(hits), 1)
        self.assertIn("movie night", hits[0]["content"])

    def test_record_message_overflow_archives_evicted_messages(self) -> None:
        for i in range(1, 86):
            self.db.record_message(self.chat_id, i, 42, "amo", f"msg number {i}")
        self.assertEqual(len(self.db.get_recent_messages(self.chat_id, limit=100)), 80)
        hits = self.db.search_chat_archive(self.chat_id, query="msg number 2")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["message_id"], 2)

    def test_layer2_search_archive_action(self) -> None:
        self.db.archive_chat_entry(self.chat_id, "User (Amo)", "Group invite note is alpha-42")
        self.db.archive_chat_entry(self.chat_id, "Assistant", "Got it, saved alpha-42.")
        res = self.executor.execute(
            {"action": "search_archive", "query": "alpha-42"},
            {"chat_id": self.chat_id},
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"]["matches"], 2)
        self.assertEqual(res["result"]["total_archived"], 2)

    def test_layer1_prompt_includes_focus_reaction_and_archive_rules(self) -> None:
        prompt = build_layer1_prompt(
            user_text="What reaction is on ur message",
            context_snapshot={"chat_id": self.chat_id, "reply_reactions": [{"user": "Amo", "emojis": ["👾"]}]},
            saved_commands=[],
            history=[],
            memories=[],
        )
        self.assertIn("get_reactions", prompt)
        self.assertIn("search_archive", prompt)
        self.assertIn("OWNER only", prompt)
        self.assertIn("Answer ONLY what was just asked", prompt)
        self.assertIn("reply_reactions", prompt)



    def test_parse_json_picks_last_object_when_llm_self_corrects(self) -> None:
        raw = (
            '{"action": "chat", "reply": "Haan Amo, bolo? 😁"}\n'
            'Wait—let me check properly. The message is just "Anyone".\n'
            '{"action": "chat", "reply": "Haan Amo, main yahan hoon 😄 Kya chahiye?"}'
        )
        decision = parse_json_decision(raw)
        self.assertEqual(decision["action"], "chat")
        self.assertEqual(decision["reply"], "Haan Amo, main yahan hoon 😄 Kya chahiye?")
        self.assertNotIn("Wait—", decision["reply"])
        self.assertNotIn('{"action"', decision["reply"])

    def test_parse_json_recovers_truncated_trailing_get_reactions(self) -> None:
        raw = (
            '{"action": "chat", "reply": "Haan Amo, sun raha hoon 😊 Bolo"}\n'
            'Wait—he asked earlier "What did I react to ur message". Let me call get_reactions on my last message.\n'
            '{"action":"get_reactions","message_id":2310'
        )
        decision = parse_json_decision(raw)
        self.assertEqual(decision["action"], "get_reactions")
        self.assertEqual(decision["message_id"], 2310)


if __name__ == "__main__":
    unittest.main()
