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
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp_dir = Path(self._tmp.name)
        self.cfg = _make_config(self.tmp_dir)
        self.mem = MemoryStore(self.cfg.db_path)
        self.tb = AgentToolbox(self.cfg, self.mem)
        self.agent = DazAgent(self.cfg, self.mem)

    def tearDown(self) -> None:
        if hasattr(self, "agent") and hasattr(self.agent, "_bg_executor"):
            self.agent._bg_executor.shutdown(wait=True)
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


    def test_two_layer_discovery_and_registry_persistence(self) -> None:
        from unittest.mock import MagicMock
        from telegram_layer2 import DynamicMethodRegistry

        sample_html = (
            "<html><body>"
            "<h4>createForumTopic</h4>"
            "<p>Use this method to create a topic in a forum supergroup chat.</p>"
            "<table>"
            "<tr><th>Parameter</th><th>Type</th><th>Required</th><th>Description</th></tr>"
            "<tr><td>chat_id</td><td>Integer</td><td>Yes</td><td>Unique identifier</td></tr>"
            "<tr><td>name</td><td>String</td><td>Yes</td><td>Topic name</td></tr>"
            "<tr><td>icon_color</td><td>Integer</td><td>Optional</td><td>Color</td></tr>"
            "</table>"
            "</body></html>"
        )
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.ok = True
        fake_resp.headers = {"content-type": "text/html"}
        fake_resp.text = sample_html
        fake_resp.raise_for_status = MagicMock()

        fake_sess = MagicMock()
        fake_sess.get.return_value = fake_resp

        with patch.object(self.tb.tg_layer2.registry, "_http_getter", return_value=fake_sess):
            disc = self.tb.discover_telegram_api("createForumTopic")
        self.assertTrue(disc["ok"])
        self.assertIn("docs-bot-ycm4.onrender.com", disc["docs_url"])
        self.assertTrue(any(m["name"] == "createForumTopic" for m in disc["methods"]))

        # Verify persisted in MemoryStore and loaded by a fresh registry instance
        fresh_reg = DynamicMethodRegistry(self.mem, lambda: fake_sess)
        spec = fresh_reg.get("createForumTopic")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["required"], ["chat_id", "name"])
        self.assertIn("icon_color", spec["optional"])

    def test_layer2_validation_permissions_dedup_ratelimit_and_token_security(self) -> None:
        # 1. Parameter validation blocks missing required params before network
        with patch.object(self.tb, "_tg_post_with_retry") as mock_post:
            res_missing = self.tb.telegram_api("setChatTitle", {"chat_id": -1001})
            self.assertFalse(res_missing["ok"])
            self.assertTrue(res_missing.get("validation_error"))
            self.assertIn("title", res_missing.get("missing_params", []))
            mock_post.assert_not_called()

        # 2. Permission validation blocks non-owner admin call
        with patch.object(self.tb, "_tg_post_with_retry") as mock_post:
            res_perm = self.tb.tg_layer2.execute("setChatTitle", {"chat_id": -1001, "title": "Hack"}, is_owner=False)
            self.assertFalse(res_perm["ok"])
            self.assertTrue(res_perm.get("permission_issue"))
            mock_post.assert_not_called()

        # 3. Duplicate prevention caches mutating calls
        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            r1 = self.tb.telegram_api("setChatTitle", {"chat_id": -1001, "title": "Skeld"}, request_id="req-1")
            r2 = self.tb.telegram_api("setChatTitle", {"chat_id": -1001, "title": "Skeld"}, request_id="req-1")
            self.assertTrue(r1["ok"])
            self.assertTrue(r2["ok"])
            self.assertTrue(r2.get("deduplicated"))
            self.assertEqual(mock_post.call_count, 1)

        # 4. Rate-limit 429 retry_after handling
        side_fx = [
            {"ok": False, "error_code": 429, "description": "Too Many Requests: retry after 0", "parameters": {"retry_after": 0.01}},
            {"ok": True, "result": True},
        ]
        with patch.object(self.tb, "_tg_post_with_retry", side_effect=side_fx) as mock_post:
            r_rl = self.tb.telegram_api("setChatDescription", {"chat_id": -1001, "description": "Hi"}, force=True)
            self.assertTrue(r_rl["ok"])
            self.assertEqual(mock_post.call_count, 2)

        # 5. Token redaction on error
        with patch.object(self.tb, "_tg_post_with_retry", side_effect=RuntimeError("Failed at https://api.telegram.org/bot123456:TESTTOKEN/getMe")):
            r_tok = self.tb.telegram_api("getMe", {})
            self.assertFalse(r_tok["ok"])
            self.assertNotIn("123456:TESTTOKEN", r_tok["description"])
            self.assertIn("[REDACTED_TOKEN]", r_tok["description"])

    def test_two_layer_end_to_end_agent_flow(self) -> None:
        from unittest.mock import MagicMock
        from llm_client import LLMResponse, ToolCallRequest

        sample_html = (
            "<html><body><h4>createForumTopic</h4>"
            "<table><tr><th>Parameter</th><th>Required</th></tr>"
            "<tr><td>chat_id</td><td>Yes</td></tr><tr><td>name</td><td>Yes</td></tr>"
            "</table></body></html>"
        )
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.ok = True
        fake_resp.headers = {"content-type": "text/html"}
        fake_resp.text = sample_html
        fake_resp.raise_for_status = MagicMock()
        fake_sess = MagicMock()
        fake_sess.get.return_value = fake_resp

        llm_steps = [
            LLMResponse(
                text="",
                tool_calls=[ToolCallRequest(id="t1", name="discover_telegram_api", arguments={"query": "createForumTopic"})],
            ),
            LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        id="t2",
                        name="telegram_api",
                        arguments={"method": "createForumTopic", "params": {"chat_id": -1006018475534, "name": "General"}},
                    )
                ],
            ),
            LLMResponse(text="Created the General forum topic.", tool_calls=[]),
        ]

        with (
            patch.object(self.agent.toolbox.tg_layer2.registry, "_http_getter", return_value=fake_sess),
            patch.object(self.agent.toolbox, "_tg_post_with_retry", return_value={"ok": True, "result": {"message_thread_id": 42, "name": "General"}}),
            patch.object(self.agent.llm, "generate", side_effect=llm_steps),
        ):
            resp = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Create a forum topic named General in this group",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertEqual(resp.text, "Created the General forum topic.")
        self.assertEqual(len(self.agent.last_trace), 3)
        self.assertEqual(self.agent.last_trace[0]["tool"], "discover_telegram_api")
        self.assertEqual(self.agent.last_trace[1]["tool"], "telegram_api")
        self.assertTrue(self.agent.last_trace[1]["result"]["ok"])


    def test_placeholder_tool_call_parsing_and_message_id_autofill(self) -> None:
        from llm_client import LLMResponse

        # Raw tool_call JSON with <message_id> placeholder should parse cleanly instead of leaking
        raw_json = '{"tool_call":{"name":"pinChatMessage","arguments":{"chat_id":-1006018475534,"message_id":<message_id>}}}'
        tc = _parse_prompt_tool_call(raw_json, TOOL_SCHEMAS)
        self.assertIsNotNone(tc)
        self.assertEqual(tc.name, "pinChatMessage")
        self.assertIsNone(tc.arguments["message_id"])

        # _sanitize_reply strips raw tool_call JSON
        self.assertEqual(self.agent._sanitize_reply(raw_json), "")

        # Layer 2 auto-fills reply_to_message_id when pinning
        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            self.tb.set_turn_context(chat_id=-1006018475534, is_owner=True, message_id=50, reply_to_message_id=42)
            res = self.tb.telegram_api("pinChatMessage", {"chat_id": -1006018475534, "message_id": "<message_id>"})
            self.assertTrue(res["ok"])
            sent_payload = mock_post.call_args[0][1]
            self.assertEqual(sent_payload["message_id"], 42)

        # Hallucinated "I created a new forum topic..." without tool call is blocked
        responses = [
            LLMResponse(text='I created a new forum topic named "General".', tool_calls=[]),
            LLMResponse(text='You\'ve made a call to the "create_forum_topic" tool with query "General".', tool_calls=[]),
        ]
        with patch.object(self.agent.llm, "generate", side_effect=responses):
            resp = self.agent.run_turn(
                chat_id=6879860873,
                user_message="Daz create a forum topic named General",
                chat_type="private",
                chat_ctx={"chat_id": 6879860873, "chat_type": "private", "is_owner": True},
            )
        self.assertNotIn("create_forum_topic", resp.text.lower())
        self.assertNotIn("i created a new forum topic", resp.text.lower())

    def test_fast_path_seeded_methods_caching_and_mirage_bypass(self) -> None:
        import dataclasses
        self.agent.config = dataclasses.replace(self.agent.config, fast_tg_reply=True)  # instant replies are opt-in
        from llm_client import LLMResponse

        # 1. Newly seeded methods execute directly without remote discovery
        with (
            patch.object(self.tb.tg_layer2.registry, "discover") as mock_disc,
            patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": {"message_thread_id": 7, "name": "Dev"}}),
        ):
            res = self.tb.telegram_api("createForumTopic", {"chat_id": -1006018475534, "name": "Dev"})
            self.assertTrue(res["ok"])
            mock_disc.assert_not_called()

        with (
            patch.object(self.tb.tg_layer2.registry, "discover") as mock_disc,
            patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}),
        ):
            res_react = self.tb.telegram_api("setMessageReaction", {"chat_id": -1006018475534, "message_id": 10})
            self.assertTrue(res_react["ok"])
            mock_disc.assert_not_called()

        # 2. MemoryStore read-through cache serves evaluate_access/owner_instruction without extra DB hits and invalidates on write
        self.tb.set_response_rule(scope="chat", chat_id=-10099, mode="everyone", always_reply=True)
        self.assertFalse(self.mem.should_require_wake_word(-10099))
        # Warm caches
        _ = self.mem.evaluate_access(12345, -10099, "supergroup", self.cfg.owner_ids)
        _ = self.mem.get_learnings_by_category("owner_instruction")
        with patch.object(self.mem, "_exec", side_effect=AssertionError("DB hit when cache should serve")) as _:
            allowed, _ = self.mem.evaluate_access(12345, -10099, "supergroup", self.cfg.owner_ids)
            self.assertTrue(allowed)
            self.assertFalse(self.mem.should_require_wake_word(-10099))
            _ = self.mem.get_learnings_by_category("owner_instruction")

        # Write invalidates cache properly
        self.tb.set_response_rule(scope="chat", chat_id=-10099, mode="muted", always_reply=False)
        self.assertTrue(self.mem.should_require_wake_word(-10099))
        allowed_after, _ = self.mem.evaluate_access(12345, -10099, "supergroup", self.cfg.owner_ids)
        self.assertFalse(allowed_after)

        # 3. Photo-setting phrases bypass Mirage understand_image
        img_file = self.cfg.workspace_dir / "avatar.jpg"
        img_file.write_bytes(b"fakejpg")
        with (
            patch.object(self.agent.toolbox, "understand_image") as mock_mirage,
            patch.object(self.agent.llm, "generate", return_value=LLMResponse(text="Updated!", tool_calls=[])),
        ):
            self.agent.run_turn(
                chat_id=6879860873,
                user_message="Daz set this as ur Pfp now",
                chat_type="private",
                chat_ctx={"chat_id": 6879860873, "chat_type": "private", "is_owner": True, "latest_media_path": str(img_file)},
            )
            mock_mirage.assert_not_called()


    def test_tool_schemas_module_and_expanded_fast_reply(self) -> None:
        import dataclasses
        self.agent.config = dataclasses.replace(self.agent.config, fast_tg_reply=True)  # instant replies are opt-in
        from llm_client import LLMResponse, ToolCallRequest
        import agent as agent_mod
        import tool_schemas

        self.assertIs(agent_mod.TOOL_SCHEMAS, tool_schemas.TOOL_SCHEMAS)

        # 1. createForumTopic via telegram_api returns friendly topic reply in 1 LLM round-trip
        calls = 0

        def fake_gen_topic(**_kwargs):
            nonlocal calls
            calls += 1
            return LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        name="telegram_api",
                        arguments={"method": "approveChatJoinRequest", "params": {"chat_id": -1006018475534, "user_id": 555}},
                    )
                ],
            )

        with (
            patch.object(self.agent.llm, "generate", side_effect=fake_gen_topic),
            patch.object(
                self.agent.toolbox,
                "_tg_post_with_retry",
                return_value={"ok": True, "result": {"message_thread_id": 42, "name": "Roadmap"}},
            ),
        ):
            resp = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Approve the join request",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertEqual(calls, 1)
        self.assertIn("Approved the join request", resp.text)

        # 2. Direct Telegram method call (pinChatMessage) also hits fast reply in 1 LLM round-trip
        calls_pin = 0

        def fake_gen_pin(**_kwargs):
            nonlocal calls_pin
            calls_pin += 1
            return LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        id="c2",
                        name="pinChatMessage",
                        arguments={"chat_id": -1006018475534, "message_id": 99},
                    )
                ],
            )

        with (
            patch.object(self.agent.llm, "generate", side_effect=fake_gen_pin),
            patch.object(self.agent.toolbox, "_tg_post_with_retry", return_value={"ok": True, "result": True}),
        ):
            resp_pin = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Pin message 99",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertEqual(calls_pin, 1)
        self.assertIn("Pinned the message", resp_pin.text)

        # 3. Deduplicated fast-path call returns immediately without extra LLM round-trip
        calls_dedup = 0

        def fake_gen_dedup(**_kwargs):
            nonlocal calls_dedup
            calls_dedup += 1
            return LLMResponse(
                text="",
                tool_calls=[
                    ToolCallRequest(
                        id="c3",
                        name="telegram_api",
                        arguments={"method": "pinChatMessage", "params": {"chat_id": -1006018475534, "message_id": 99}},
                    )
                ],
            )

        with (
            patch.object(self.agent.llm, "generate", side_effect=fake_gen_dedup),
            patch.object(
                self.agent.toolbox,
                "telegram_api",
                return_value={"ok": True, "method": "pinChatMessage", "deduplicated": True},
            ),
        ):
            resp_dedup = self.agent.run_turn(
                chat_id=-1006018475534,
                user_message="Pin message 99 again",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1006018475534, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertEqual(calls_dedup, 1)
        self.assertIn("Already done", resp_dedup.text)


    def test_full_seeded_catalog_save_method_and_export_file(self) -> None:
        from telegram_layer2 import DynamicMethodRegistry, SEEDED_METHODS

        self.assertGreaterEqual(len(SEEDED_METHODS), 120)

        # 1. Stringified JSON param (permissions) is auto-parsed before Telegram POST
        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            res = self.tb.telegram_api(
                "setChatPermissions",
                {"chat_id": -1001, "permissions": '{"can_send_messages": true}'},
            )
            self.assertTrue(res["ok"])
            sent_payload = mock_post.call_args[0][1]
            self.assertIsInstance(sent_payload["permissions"], dict)
            self.assertTrue(sent_payload["permissions"]["can_send_messages"])

        # 2. Owner can save a new Telegram method and it persists across registry reloads
        self.tb.set_turn_context(chat_id=6879860873, is_owner=True)
        saved = self.tb.save_telegram_method(
            method="setCustomBotBadge",
            required_params=["user_id"],
            optional_params=["badge_text"],
            description="Custom future Bot API method",
        )
        self.assertTrue(saved["ok"])
        fresh_reg = DynamicMethodRegistry(self.mem, lambda: None)
        spec = fresh_reg.get("setCustomBotBadge")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["required"], ["user_id"])
        self.assertEqual(spec["source"], "custom")

        # 3. export_telegram_methods creates catalog file and queues it for Telegram delivery
        self.tb.reset_turn_state()
        exp = self.tb.export_telegram_methods()
        self.assertTrue(exp["ok"])
        self.assertGreaterEqual(exp["count"], 121)
        out_path = Path(exp["path"])
        self.assertTrue(out_path.exists())
        content = out_path.read_text(encoding="utf-8")
        self.assertIn("setCustomBotBadge", content)
        self.assertIn("createForumTopic", content)
        self.assertEqual(len(self.tb.pending_files), 1)


    def test_intent_routing_automations_future_actions_and_anti_hallucination(self) -> None:
        from llm_client import LLMResponse

        # 1. Natural language intent routing
        self.assertIn("telegram_admin", classify_intents("Kick @Lord_60o"))
        self.assertIn("automations", classify_intents("Can u welcome whenever a new member joins here"))
        self.assertIn("automations", classify_intents("Accept the pending join request"))
        self.assertIn("telegram_api", {t["name"] for t in select_tools_for_intents(classify_intents("Accept the pending join request"), TOOL_SCHEMAS)})

        # 2. Reaction shorthand normalization & previous_message_id fallback
        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            self.tb.set_turn_context(chat_id=-1001, is_owner=True, message_id=60, reply_to_message_id=0, previous_message_id=58)
            rx_res = self.tb.telegram_api("setMessageReaction", {"chat_id": -1001, "reaction": "😁"})
            self.assertTrue(rx_res["ok"])
            sent = mock_post.call_args[0][1]
            self.assertEqual(sent["message_id"], 58)
            self.assertEqual(sent["reaction"], [{"type": "emoji", "emoji": "😁"}])

        # 3. @username resolution and clean validation error when unseen
        self.mem.remember("_seen_user_lord_60o", "123456789")
        with patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": True}) as mock_post:
            ban_res = self.tb.telegram_api("banChatMember", {"chat_id": -1001, "user_id": "@Lord_60o"})
            self.assertTrue(ban_res["ok"])
            self.assertEqual(mock_post.call_args[0][1]["user_id"], 123456789)

        with patch.object(self.tb, "_tg_post_with_retry") as mock_post:
            bad_ban = self.tb.telegram_api("banChatMember", {"chat_id": -1001, "user_id": "@UnknownUser999"})
            self.assertFalse(bad_ban["ok"])
            self.assertTrue(bad_ban.get("validation_error"))
            mock_post.assert_not_called()

        # 4. welcome_member, telegram_action automation, and scheduled future telegram_method
        w_res = self.tb.create_automation(
            trigger_type="member_join",
            action_type="welcome_member",
            chat_id=-1001,
            message_text="Welcome {name}!",
        )
        self.assertEqual(w_res["status"], "automation_created")

        ta_res = self.tb.create_automation(
            trigger_type="message",
            action_type="telegram_action",
            chat_id=-1001,
            keyword_filter="hi",
            telegram_method="setMessageReaction",
            telegram_params={"reaction": [{"type": "emoji", "emoji": "🔥"}]},
        )
        self.assertEqual(ta_res["status"], "automation_created")

        sched_act = self.tb.schedule_reminder(
            message="Unban later",
            delay_seconds=60,
            target_chat_id=-1001,
            telegram_method="unbanChatMember",
            telegram_params={"user_id": 123456789},
        )
        self.assertEqual(sched_act["status"], "scheduled")

        # 5. Fake claim without tool call is blocked for approved / kicked
        with patch.object(
            self.agent.llm,
            "generate",
            side_effect=[
                LLMResponse(text="I've kicked @Lord_60o from the group.", tool_calls=[]),
                LLMResponse(text="I've kicked @Lord_60o from the group.", tool_calls=[]),
            ],
        ):
            resp = self.agent.run_turn(
                chat_id=-1001,
                user_message="Kick @Lord_60o",
                chat_type="supergroup",
                chat_ctx={"chat_id": -1001, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertNotIn("i've kicked", resp.text.lower())

    def test_default_reply_is_written_by_the_ai_not_canned(self) -> None:
        from llm_client import LLMResponse, ToolCallRequest

        self.assertFalse(self.agent.config.fast_tg_reply)
        call = ToolCallRequest(
            id="n1", name="telegram_api",
            arguments={"method": "setChatTitle", "params": {"chat_id": -1001, "title": "Night Owls"}},
        )
        with (
            patch.object(self.agent.toolbox, "_tg_post_with_retry", return_value={"ok": True, "result": True}),
            patch.object(self.agent.toolbox.tg_layer2, "_log_activity"),
            patch.object(self.agent.llm, "generate", side_effect=[
                LLMResponse(text="", tool_calls=[call]),
                LLMResponse(text="Alright, the group is now called Night Owls.", tool_calls=[]),
            ]) as gen,
        ):
            resp = self.agent.run_turn(
                chat_id=-1001, user_message="rename this group to Night Owls",
                chat_type="supergroup", chat_ctx={"chat_id": -1001, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertEqual(gen.call_count, 2)
        self.assertEqual(resp.text, "Alright, the group is now called Night Owls.")

    def test_failed_action_is_explained_by_the_ai(self) -> None:
        from llm_client import LLMResponse, ToolCallRequest

        call = ToolCallRequest(
            id="n2", name="telegram_api",
            arguments={"method": "setChatTitle", "params": {"chat_id": -1001, "title": "X"}},
        )
        false_claim = "Done! The title has been changed successfully."
        with (
            patch.object(self.agent.toolbox, "_tg_post_with_retry", return_value={
                "ok": False, "error_code": 400, "description": "Bad Request: not enough rights to change chat title"}),
            patch.object(self.agent.toolbox.tg_layer2, "_log_activity"),
            patch.object(self.agent.llm, "generate", side_effect=[
                LLMResponse(text="", tool_calls=[call]),
                LLMResponse(text=false_claim, tool_calls=[]),
                LLMResponse(text=false_claim, tool_calls=[]),
                LLMResponse(text="I couldn't rename it because I'm missing the Change Group Info admin right.", tool_calls=[]),
            ]) as gen,
        ):
            resp = self.agent.run_turn(
                chat_id=-1001, user_message="rename this group to X",
                chat_type="supergroup", chat_ctx={"chat_id": -1001, "chat_type": "supergroup", "is_owner": True},
            )
        self.assertIn("missing the Change Group Info admin right", resp.text)
        self.assertNotIn("changed successfully", resp.text)

    def test_telegram_tools_are_never_filtered_out(self) -> None:
        import agent as agent_mod
        from tool_schemas import TOOL_SCHEMAS

        for intents in ({"automations"}, {"memory"}, {"system_code"}, {"external_apis"}, {"response_rules"}):
            names = {t["name"] for t in agent_mod.select_tools_for_intents(intents, TOOL_SCHEMAS)}
            self.assertIn("telegram_api", names, intents)
            self.assertIn("discover_telegram_api", names, intents)

    def test_official_method_index_registers_every_method_and_enables_new_ones(self) -> None:
        from unittest.mock import MagicMock

        index = (
            "- [sendMessage](/bots/api/methods/sendmessage.md): send text messages.\n"
            "- [sendRichMessage](/bots/api/methods/sendrichmessage.md): send rich messages.\n"
            "- [editGeneralForumTopic](/bots/api/methods/editgeneralforumtopic.md): edit General topic.\n"
            "- [sendWidget](/bots/api/methods/sendwidget.md): send a message with an HTML widget.\n"
            "See [Message](/bots/api/types/message.md) for the type.\n"
        )
        resp = MagicMock(); resp.ok = True; resp.text = index
        sess = MagicMock(); sess.get.return_value = resp
        reg = self.tb.tg_layer2.registry
        with patch.object(reg, "_http_getter", return_value=sess):
            reg.bootstrap_official_methods(force=True)
        self.assertEqual(reg.canonical_name("sendrichmessage"), "sendRichMessage")
        self.assertIsNone(reg.get("Message"))  # types are not methods

        # a method that only the official index knows now executes through Layer 2 with no network lookup
        fake = MagicMock()
        with (
            patch.object(reg, "_http_getter", return_value=fake),
            patch.object(self.tb.tg_layer2, "_log_activity"),
            patch.object(self.tb, "_tg_post_with_retry", return_value={"ok": True, "result": {"message_id": 7}}) as post,
        ):
            res = self.tb.telegram_api("sendRichMessage", {"chat_id": -1001, "text": "hi"})
        self.assertTrue(res["ok"])
        post.assert_called_once()
        fake.get.assert_not_called()

    def test_discover_known_method_skips_slow_search_and_returns_official_docs(self) -> None:
        from unittest.mock import MagicMock

        calls: list[str] = []

        def fake_get(url, **kwargs):
            calls.append(url)
            r = MagicMock(); r.ok = True; r.status_code = 200
            r.text = "Use this method to change the title of a chat. chat_id Yes title Yes"
            return r

        sess = MagicMock(); sess.get.side_effect = fake_get
        reg = self.tb.tg_layer2.registry
        with patch.object(reg, "_http_getter", return_value=sess):
            disc = reg.discover("setChatTitle")
        self.assertTrue(disc["ok"])
        self.assertIn("official_docs", disc)
        self.assertFalse(any("docs-bot" in u for u in calls))
        self.assertTrue(any("/bots/api/methods/setchattitle.md" in u for u in calls))


if __name__ == "__main__":
    unittest.main()
