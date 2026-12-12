import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import Config
from llm_client import _parse_prompt_tool_call
from memory import MemoryStore
from tools import AgentToolbox
from agent import DazAgent, TOOL_SCHEMAS, classify_intents, select_tools_for_intents


def _make_config(tmp_dir: Path) -> Config:
    ws = tmp_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    return Config(
        telegram_bot_token="123456:TESTTOKEN",
        owner_ids={6879860873},
        base_dir=tmp_dir,
        workspace_dir=ws,
        db_path=tmp_dir / "test_daz.db",
        database_url="",
        ai_provider_type="openai_compatible",
        ai_base_url="http://localhost:9999/v1",
        ai_api_key="test",
        ai_model="gpt-4o-mini",
        max_agent_steps=6,
        max_history_turns=16,
        command_timeout=10,
        port=8080,
    )


class DazRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.cfg = _make_config(self.tmp_dir)
        self.mem = MemoryStore(self.cfg.db_path)
        self.tb = AgentToolbox(self.cfg, self.mem)
        self.agent = DazAgent(self.cfg, self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parse_xml_attr_and_wrapped_tool_calls(self) -> None:
        raw_attr = (
            '<tool_call name="create_automation" '
            'arguments="{\'name\': \'join_request->approve_join_request\', '
            '\'trigger\': \'join_request\', \'action\': \'approve_join_request\', '
            '\'args\': {\'chat_id\': \'-1006018475534\', \'delay_seconds\': 0}}" />'
        )
        tc1 = _parse_prompt_tool_call(raw_attr, TOOL_SCHEMAS)
        self.assertIsNotNone(tc1)
        self.assertEqual(tc1.name, "create_automation")
        self.assertEqual(tc1.arguments["trigger"], "join_request")

        raw_rule = (
            '<tool_call name="set_response_rule" '
            'arguments=\'{"scope": "chat", "chat_id": -1006018475534, "always_reply": true, "mode": "everyone"}\' />'
        )
        tc2 = _parse_prompt_tool_call(raw_rule, TOOL_SCHEMAS)
        self.assertIsNotNone(tc2)
        self.assertEqual(tc2.name, "set_response_rule")
        self.assertTrue(tc2.arguments["always_reply"])

        raw_wrapped = '<tool_call>{"name": "get_activity_log", "arguments": {"query": "welcome"}}</tool_call>'
        tc3 = _parse_prompt_tool_call(raw_wrapped, TOOL_SCHEMAS)
        self.assertIsNotNone(tc3)
        self.assertEqual(tc3.name, "get_activity_log")
        self.assertEqual(tc3.arguments["query"], "welcome")

    def test_sanitize_reply_strips_raw_tool_call_xml(self) -> None:
        dirty = '<tool_call name="set_response_rule" arguments="{}" /> Done!'
        self.assertEqual(self.agent._sanitize_reply(dirty), "Done!")

        dirty_block = '<tool_call>{"name":"x"}</tool_call>Updated.'
        self.assertEqual(self.agent._sanitize_reply(dirty_block), "Updated.")

    def test_reply_to_every_message_intent_and_behavior(self) -> None:
        for phrase in ("Daz reply to every messages now", "Respond to every message now on"):
            intents = classify_intents(phrase)
            self.assertIn("response_rules", intents)
            tools = select_tools_for_intents(intents, TOOL_SCHEMAS)
            names = {t["name"] for t in tools}
            self.assertIn("set_response_rule", names)

        chat_id = -1006018475534
        self.assertTrue(self.mem.should_require_wake_word(chat_id))
        res = self.tb.set_response_rule(scope="chat", chat_id=chat_id, always_reply=True, mode="everyone")
        self.assertEqual(res["status"], "saved_chat_rule")
        self.assertFalse(self.mem.should_require_wake_word(chat_id))
        allowed, is_own = self.mem.evaluate_access(999999, chat_id, "supergroup", self.cfg.owner_ids)
        self.assertTrue(allowed)
        self.assertFalse(is_own)

        # Turning it off restores wake-word requirement
        self.tb.set_response_rule(scope="chat", chat_id=chat_id, always_reply=False, mode="owner_only")
        self.assertTrue(self.mem.should_require_wake_word(chat_id))

    def test_wake_words_and_private_group_rules(self) -> None:
        self.tb.manage_wake_words("add", ["jarvis"])
        self.assertIn("jarvis", self.mem.get_wake_words())

        self.tb.set_response_rule(scope="global", groups_disabled=True, private_disabled=False)
        allowed_grp, _ = self.mem.evaluate_access(6879860873, -1001, "supergroup", self.cfg.owner_ids)
        allowed_priv, _ = self.mem.evaluate_access(6879860873, 6879860873, "private", self.cfg.owner_ids)
        self.assertFalse(allowed_grp)
        self.assertTrue(allowed_priv)

    def test_owner_instructions_and_recall(self) -> None:
        intents = classify_intents("Instruction: never mention internal tool names")
        self.assertEqual(intents, {"memory"})
        self.tb.learn_lesson("no_tool_names", "Never mention internal tool names.", category="owner_instruction")
        recalled = self.tb.recall_learnings(category="owner_instruction")
        self.assertTrue(any(r["topic"] == "no_tool_names" for r in recalled["learnings"]))
        self.tb.forget_learning("no_tool_names")
        recalled_after = self.tb.recall_learnings(category="owner_instruction")
        self.assertFalse(any(r["topic"] == "no_tool_names" for r in recalled_after["learnings"]))

    def test_telegram_admin_routing_and_permission_tagging(self) -> None:
        intents = classify_intents("Set this as your pfp")
        self.assertIn("telegram_admin", intents)
        names = {t["name"] for t in select_tools_for_intents(intents, TOOL_SCHEMAS)}
        self.assertIn("telegram_api", names)

        with patch.object(
            self.tb,
            "_tg_post_with_retry",
            return_value={"ok": False, "error_code": 403, "description": "Forbidden: not enough rights to change chat title"},
        ):
            res = self.tb.telegram_api("setChatTitle", {"chat_id": -1001, "title": "New Title"})
            self.assertFalse(res["ok"])
            self.assertTrue(res.get("permission_issue"))

        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            res = self.tb.telegram_api("deleteMyProfilePhoto", {})
            self.assertTrue(res["ok"])
            called_url = mock_post.call_args[0][0]
            self.assertTrue(called_url.endswith("/removeMyProfilePhoto"))

    def test_activity_log_root_cause(self) -> None:
        intents = classify_intents("Why did you send that welcome message?")
        self.assertIn("memory", intents)
        names = {t["name"] for t in select_tools_for_intents(intents, TOOL_SCHEMAS)}
        self.assertIn("get_activity_log", names)

        self.mem.log_activity(
            chat_id=-1001,
            action_type="scheduled_reminder",
            summary="Fired reminder #1: Welcome to the group!",
            source="scheduler",
        )
        res = self.tb.get_activity_log(query="Welcome", chat_id=-1001)
        self.assertGreaterEqual(res["count"], 1)
        self.assertIn("Fired reminder #1", res["activities"][0]["summary"])

    def test_automations_and_reminders(self) -> None:
        auto_res = self.tb.create_automation(
            trigger_type="join_request",
            action_type="approve_join_request",
            chat_id=-1001,
        )
        self.assertEqual(auto_res["status"], "automation_created")
        self.assertGreaterEqual(len(self.tb.list_automations()["automations"]), 1)

        rem_res = self.tb.schedule_reminder(message="Check group", delay_seconds=60, target_chat_id=-1001)
        self.assertEqual(rem_res["status"], "scheduled")
        self.assertGreaterEqual(len(self.tb.list_reminders()["reminders"]), 1)


    def test_none_text_response_is_cleaned_and_always_reply_autofilled(self) -> None:
        from llm_client import LLMResponse, ToolCallRequest, _clean_llm_text

        self.assertEqual(_clean_llm_text("None"), "")
        self.assertEqual(_clean_llm_text(None), "")
        self.assertEqual(_clean_llm_text("null"), "")

        # Simulate LLM returning "None" on first try, then calling set_response_rule(scope='chat', mode='everyone')
        # without always_reply or chat_id when user says "Reply to every message from now"
        responses = [
            LLMResponse(text="None", tool_calls=[]),
            LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        id="tc1",
                        name="set_response_rule",
                        arguments={"scope": "chat", "mode": "everyone"},
                    )
                ],
            ),
            LLMResponse(text="Got it, I'll reply to every message here now.", tool_calls=[]),
        ]
        with patch.object(self.agent.llm, "generate", side_effect=responses):
            resp = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Reply to every message from now",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertNotEqual(resp.text.strip().lower(), "none")
        self.assertFalse(self.mem.should_require_wake_word(-1006018475534))

    def test_no_nudge_echo_or_internal_filename_leak(self) -> None:
        from llm_client import LLMResponse

        self.assertEqual(
            self.agent._sanitize_reply("The image photo_AQADVxJrG8Co6FR-.jpg is a cat."),
            "The image that file is a cat.",
        )

        # Simulate LLM returning "It seems I already set your profile picture." then echoing nudge text
        responses = [
            LLMResponse(text="It seems I already set your profile picture.", tool_calls=[]),
            LLMResponse(text="You must call a tool now. However, I don't see any request to call a tool.", tool_calls=[]),
        ]
        with patch.object(self.agent.llm, "generate", side_effect=responses):
            resp = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Daz set this as ur Pfp now",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertNotIn("you must call a tool", resp.text.lower())
        self.assertNotIn("already set", resp.text.lower())

if __name__ == "__main__":
    unittest.main()
