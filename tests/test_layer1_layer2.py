import unittest
from pathlib import Path
from unittest.mock import patch

from db import Database
from layer1 import _compact_result_for_llm, format_execution_reply, markdown_to_telegram_html, parse_json_decision
from layer2 import Layer2Executor


class TestDazV2(unittest.TestCase):
    def setUp(self) -> None:
        self.db_file = Path("/tmp/test_daz_v2.db")
        if self.db_file.exists():
            self.db_file.unlink()
        self.db = Database(database_url="", sqlite_path=str(self.db_file))
        self.executor = Layer2Executor("123:FAKE_TOKEN", self.db)

    def tearDown(self) -> None:
        if self.db_file.exists():
            self.db_file.unlink()

    def test_parse_json_decision_with_fences(self) -> None:
        raw = '```json\n{"action": "tg_api", "method": "deleteChatPhoto", "params": {}}\n```'
        parsed = parse_json_decision(raw)
        self.assertEqual(parsed["action"], "tg_api")
        self.assertEqual(parsed["method"], "deleteChatPhoto")

    def test_layer2_resolves_previous_message_and_username(self) -> None:
        self.db.upsert_user(-100123, 999888, "Lord_60o", "Lord")
        ctx = {
            "chat_id": -100123,
            "previous_message_id": 42,
            "reply_message_id": None,
            "photo_file_id": "",
        }
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "pinChatMessage", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "pinChatMessage", "params": {"message_id": "PREVIOUS_MESSAGE"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("pinChatMessage", {"chat_id": -100123, "message_id": 42})

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "banChatMember", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "banChatMember", "params": {"user_id": "@Lord_60o"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("banChatMember", {"chat_id": -100123, "user_id": 999888})

    def test_layer2_refuses_missing_photo_instead_of_hallucinating(self) -> None:
        ctx = {"chat_id": -100123, "previous_message_id": 42, "reply_message_id": None, "photo_file_id": ""}
        res = self.executor.execute(
            {"action": "tg_api", "method": "setChatPhoto", "params": {"photo": "ATTACHED_PHOTO"}},
            ctx,
        )
        self.assertFalse(res["ok"])
        self.assertIn("No photo", res["error"])

    def test_save_command_and_export(self) -> None:
        ctx = {"chat_id": -100123}
        save_res = self.executor.execute(
            {"action": "save_command", "trigger": "nuke", "method": "deleteMessage", "params": {"message_id": "REPLY_MESSAGE"}, "description": "Delete replied msg"},
            ctx,
        )
        self.assertTrue(save_res["ok"])
        exp_res = self.executor.execute({"action": "export_methods"}, ctx)
        self.assertTrue(exp_res["ok"])
        self.assertIn("nuke", exp_res["file_content"])



    def test_reaction_invalid_uses_fallback_emoji(self) -> None:
        ctx = {"chat_id": -100123, "reply_message_id": 55}
        calls = []

        def fake_api(method, params):
            calls.append((method, params))
            if params["reaction"][0]["emoji"] == "😂":
                return {"ok": False, "method": method, "params": params, "error": "Bad Request: REACTION_INVALID"}
            return {"ok": True, "method": method, "params": params, "result": True}

        with patch.object(self.executor, "_call_telegram_api", side_effect=fake_api):
            res = self.executor.execute(
                {"action": "tg_api", "method": "setMessageReaction", "params": {"message_id": "REPLY_MESSAGE", "reaction": "😂"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["fallback_to"], "🤣")
            self.assertEqual(len(calls), 2)

    def test_permanent_and_temporary_memory_persistence(self) -> None:
        ctx = {"chat_id": -100123}
        r1 = self.executor.execute({"action": "remember", "key": "owner_name", "value": "Amongus"}, ctx)
        self.assertTrue(r1["ok"])
        r2 = self.executor.execute({"action": "remember", "key": "temp_note", "value": "test", "ttl_seconds": 60}, ctx)
        self.assertTrue(r2["ok"])
        mems = self.db.list_memories(-100123)
        keys = {m["mem_key"] for m in mems}
        self.assertEqual(keys, {"owner_name", "temp_note"})
        self.executor.execute({"action": "forget", "key": "temp_note"}, ctx)
        keys_after = {m["mem_key"] for m in self.db.list_memories(-100123)}
        self.assertEqual(keys_after, {"owner_name"})


    def test_record_message_deduplicates(self) -> None:
        first = self.db.record_message(-100123, 777, 111, "user1", "hello")
        second = self.db.record_message(-100123, 777, 111, "user1", "hello")
        self.assertTrue(first)
        self.assertFalse(second)

    def test_compact_result_preserves_admin_roles_and_usernames(self) -> None:
        raw = {
            "ok": True,
            "method": "getChatAdministrators",
            "result": [
                {
                    "status": "creator",
                    "user": {"id": 1, "is_bot": False, "first_name": "Amongus", "username": "Lord_60o"},
                    "can_manage_chat": True,
                    "can_delete_messages": True,
                },
                {
                    "status": "administrator",
                    "user": {"id": 2, "is_bot": True, "first_name": "Daz", "username": "DAZ_xBot"},
                    "can_manage_chat": True,
                },
            ],
        }
        compact = _compact_result_for_llm(raw)
        self.assertEqual(compact["result"][0]["status"], "creator")
        self.assertEqual(compact["result"][0]["username"], "@Lord_60o")
        self.assertNotIn("can_manage_chat", compact["result"][0])


    def test_previous_n_and_last_target_and_send_message_reply(self) -> None:
        for mid in (101, 102, 103, 104):
            self.db.record_message(-100123, mid, 111, "u", f"msg {mid}")
        ctx = {"chat_id": -100123, "current_message_id": 105}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "setMessageReaction", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "setMessageReaction", "params": {"message_id": "PREVIOUS_3", "reaction": "👍"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with(
                "setMessageReaction",
                {"chat_id": -100123, "message_id": 102, "reaction": [{"type": "emoji", "emoji": "👍"}]},
            )
        self.assertEqual(self.db.get_last_target_message(-100123), 102)

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "sendMessage", "params": {"message_id": "LAST_TARGET_MESSAGE", "text": "Hey!"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with(
                "sendMessage",
                {"chat_id": -100123, "text": "Hey!", "reply_parameters": {"message_id": 102}},
            )

    def test_compact_result_preserves_pinned_message_and_html_render(self) -> None:
        raw = {
            "ok": True,
            "method": "getChat",
            "result": {
                "id": -100123,
                "title": "Skeld",
                "type": "supergroup",
                "pinned_message": {"message_id": 50, "text": "Important rule", "from": {"first_name": "Boss", "username": "boss"}},
            },
        }
        compact = _compact_result_for_llm(raw)
        self.assertEqual(compact["result"]["pinned_message"]["text"], "Important rule")
        self.assertEqual(markdown_to_telegram_html("**Among us** & `code`"), "<b>Among us</b> &amp; <code>code</code>")


    def test_multi_step_and_multi_reaction_and_reply_links(self) -> None:
        ctx = {"chat_id": -100123, "reply_message_id": 55}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "ok", "result": True}) as mock_api:
            res = self.executor.execute(
                {
                    "action": "multi",
                    "steps": [
                        {"action": "tg_api", "method": "pinChatMessage", "params": {"message_id": "REPLY_MESSAGE"}},
                        {"action": "tg_api", "method": "setMessageReaction", "params": {"message_id": "REPLY_MESSAGE", "reaction": ["👍", "🔥"]}},
                    ],
                },
                ctx,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["all_ok"])
            self.assertEqual(mock_api.call_count, 2)
            self.assertEqual(
                mock_api.call_args_list[1][0][1]["reaction"],
                [{"type": "emoji", "emoji": "👍"}, {"type": "emoji", "emoji": "🔥"}],
            )

        self.db.record_message(-100123, 200, 111, "u", "old text")
        self.db.update_message_text(-100123, 200, "edited text")
        self.db.link_bot_reply(-100123, 200, 201)
        self.assertEqual(self.db.get_bot_reply_id(-100123, 200), 201)


    def test_get_chat_resolves_user_bio_targets(self) -> None:
        self.db.upsert_user(-100123, 777, "alice", "Alice")
        ctx = {"chat_id": -100123, "self_bot_id": 999, "sender_id": 555, "reply_user_id": 888}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "getChat", "result": {"id": 555, "bio": "hello"}}) as mock_api:
            res = self.executor.execute({"action": "tg_api", "method": "getChat", "params": {"chat_id": "SENDER"}}, ctx)
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("getChat", {"chat_id": 555})

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "getChat", "result": {"id": 888, "bio": "yo"}}) as mock_api:
            res = self.executor.execute({"action": "tg_api", "method": "getChat", "params": {"chat_id": "REPLY_USER"}}, ctx)
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("getChat", {"chat_id": 888})

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "getChat", "result": {"id": 777, "bio": "alice bio"}}) as mock_api:
            res = self.executor.execute({"action": "tg_api", "method": "getChat", "params": {"chat_id": "@alice"}}, ctx)
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("getChat", {"chat_id": 777})

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "getChat", "result": {"id": 999, "bio": "bot bio"}}) as mock_api:
            res = self.executor.execute({"action": "tg_api", "method": "getChat", "params": {"chat_id": "SELF_BOT"}}, ctx)
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("getChat", {"chat_id": 999})


    def test_my_previous_message_skips_bot_replies_and_multi_compaction(self) -> None:
        self.db.record_message(-100123, 501, 555, "user", "my first msg")
        self.db.record_message(-100123, 502, 999, "Daz", "bot reply", is_bot=True)
        ctx = {"chat_id": -100123, "sender_id": 555, "current_message_id": 503}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "setMessageReaction", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "setMessageReaction", "params": {"message_id": "MY_PREVIOUS_MESSAGE", "reaction": "🔥"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with(
                "setMessageReaction",
                {"chat_id": -100123, "message_id": 501, "reaction": [{"type": "emoji", "emoji": "🔥"}]},
            )

        multi_raw = {
            "ok": True,
            "method": "multi",
            "results": [
                {
                    "ok": True,
                    "method": "getChat",
                    "result": {"id": -100123, "title": "Skeld", "type": "supergroup", "pinned_message": {"message_id": 10, "text": "Hi"}},
                }
            ],
        }
        compacted = _compact_result_for_llm(multi_raw)
        self.assertEqual(compacted["results"][0]["result"]["pinned_message"]["text"], "Hi")
        self.assertEqual(markdown_to_telegram_html("[Docs](https://example.com)"), '<a href="https://example.com">Docs</a>')


    def test_list_and_edit_memories(self) -> None:
        ctx = {"chat_id": -100123}
        self.executor.execute({"action": "remember", "key": "owner_name", "value": "Amongus", "ttl_seconds": None}, ctx)
        self.executor.execute({"action": "remember", "key": "owner_name", "value": "Amo", "ttl_seconds": None}, ctx)
        res = self.executor.execute({"action": "list_memories"}, ctx)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["result"]), 1)
        self.assertEqual(res["result"][0]["mem_value"], "Amo")
        self.assertIsNone(res["result"][0]["expires_at"])


    def test_persistent_scheduling_and_claim_due_jobs(self) -> None:
        from datetime import datetime, timedelta, timezone
        ctx = {"chat_id": -100123, "sender_id": 555}
        # 1. One-shot reminder
        res1 = self.executor.execute(
            {
                "action": "schedule_job",
                "title": "Drink water",
                "delay_seconds": 60,
                "task": {"action": "remind", "text": "Drink water!"},
            },
            ctx,
        )
        self.assertTrue(res1["ok"])
        jid1 = res1["result"]["job_id"]

        # 2. Recurring multi-step task
        res2 = self.executor.execute(
            {
                "action": "schedule_job",
                "title": "Daily check",
                "delay_seconds": 30,
                "interval_seconds": 3600,
                "task": {"action": "multi", "steps": [{"action": "remind", "text": "Hourly ping"}]},
            },
            ctx,
        )
        self.assertTrue(res2["ok"])
        self.assertEqual(len(self.db.list_scheduled_jobs(-100123)), 2)

        # Claim in the future: one-shot becomes done, recurring advances next_run_at
        future = datetime.now(timezone.utc) + timedelta(seconds=120)
        due = self.db.claim_due_jobs(limit=10, now_utc=future)
        self.assertEqual(len(due), 2)
        remaining = self.db.list_scheduled_jobs(-100123)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["title"], "Daily check")

        # Cancel remaining job
        c_res = self.executor.execute({"action": "cancel_job", "job_id": remaining[0]["id"]}, ctx)
        self.assertTrue(c_res["ok"])
        self.assertEqual(len(self.db.list_scheduled_jobs(-100123)), 0)

    def test_persistent_event_triggers_and_placeholders(self) -> None:
        ctx = {"chat_id": -100123, "sender_id": 555}
        t_res = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Auto-approve & welcome",
                "event_type": "join_request",
                "task": {
                    "action": "multi",
                    "steps": [
                        {"action": "tg_api", "method": "approveChatJoinRequest", "params": {"user_id": "EVENT_USER_ID"}},
                        {"action": "tg_api", "method": "sendMessage", "params": {"text": "Welcome {EVENT_FULL_NAME}!"}},
                    ],
                },
            },
            ctx,
        )
        self.assertTrue(t_res["ok"])
        trigs = self.db.list_event_triggers(-100123, event_type="join_request")
        self.assertEqual(len(trigs), 1)

        ev_ctx = {"chat_id": -100123, "event_user_id": 999, "event_full_name": "Alice"}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "ok", "result": True}) as mock_api:
            exec_res = self.executor.execute(trigs[0]["task"], ev_ctx)
            self.assertTrue(exec_res["ok"])
            self.assertEqual(mock_api.call_args_list[0][0], ("approveChatJoinRequest", {"chat_id": -100123, "user_id": 999}))
            self.assertEqual(mock_api.call_args_list[1][0], ("sendMessage", {"chat_id": -100123, "text": "Welcome Alice!"}))

        d_res = self.executor.execute({"action": "delete_trigger", "trigger_id": trigs[0]["id"]}, ctx)
        self.assertTrue(d_res["ok"])
        self.assertEqual(len(self.db.list_event_triggers(-100123)), 0)

    def test_event_trigger_user_filter(self) -> None:
        self.db.upsert_user(-100123, 777, "bob", "Bob")
        ctx = {"chat_id": -100123, "sender_id": 555}
        # Create trigger scoped to @bob
        t_res = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "React to Bob",
                "event_type": "message",
                "filter_user_id": "@bob",
                "task": {"action": "tg_api", "method": "setMessageReaction", "params": {"message_id": "EVENT_MESSAGE_ID", "reaction": ["🔥"]}},
            },
            ctx,
        )
        self.assertTrue(t_res["ok"])
        self.assertEqual(t_res["result"]["filter_user_id"], 777)

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "ok", "result": True}) as mock_api:
            # Another user sends a message -> should NOT trigger
            self.executor.run_matching_triggers(-100123, "message", {"chat_id": -100123, "event_user_id": 888, "event_message_id": 10, "event_text": "hi"})
            mock_api.assert_not_called()

            # Bob sends a message -> SHOULD trigger
            self.executor.run_matching_triggers(-100123, "message", {"chat_id": -100123, "event_user_id": 777, "event_message_id": 11, "event_text": "yo"})
            mock_api.assert_called_once()
            self.assertEqual(mock_api.call_args[0][0], "setMessageReaction")
            self.assertEqual(mock_api.call_args[0][1]["message_id"], 11)

    def test_text_mention_and_tg_links(self) -> None:
        self.assertEqual(
            markdown_to_telegram_html("Hey [kuromi](tg://user?id=12345)!"),
            'Hey <a href="tg://user?id=12345">kuromi</a>!',
        )
        ev_ctx = {"chat_id": -100123, "event_user_id": 12345, "event_full_name": "kuromi"}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "sendMessage", "params": {"text": "Welcome {EVENT_MENTION}!"}},
                ev_ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with(
                "sendMessage",
                {"chat_id": -100123, "text": 'Welcome <a href="tg://user?id=12345">kuromi</a>!', "parse_mode": "HTML"},
            )


    def test_blank_message_trigger_rejected_and_chat_mode_toggles(self) -> None:
        self.db.upsert_user(-100123, 777, "bob", "Bob")
        ctx = {"chat_id": -100123, "sender_id": 555}

        # Blank message trigger (no filter_text and no filter_user_id) must be rejected
        bad = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Bad blank trigger",
                "event_type": "message",
                "filter_text": "",
                "task": {"action": "tg_api", "method": "deleteMessage", "params": {"message_id": "EVENT_MESSAGE_ID"}},
            },
            ctx,
        )
        self.assertFalse(bad["ok"])

        # Default settings watch all messages in smart mode
        defaults = self.db.get_chat_settings(-100123, is_private=False)
        self.assertTrue(defaults["watch_all_messages"])
        self.assertEqual(defaults["response_mode"], "smart")
        self.assertIsNone(defaults["allowed_user_id"])

        # Toggle to mention_only and restrict to @bob
        res1 = self.executor.execute(
            {
                "action": "set_chat_mode",
                "scope": "current",
                "watch_all_messages": False,
                "response_mode": "mention_only",
                "allowed_user_id": "@bob",
            },
            ctx,
        )
        self.assertTrue(res1["ok"])
        s1 = self.db.get_chat_settings(-100123, is_private=False)
        self.assertFalse(s1["watch_all_messages"])
        self.assertEqual(s1["response_mode"], "mention_only")
        self.assertEqual(s1["allowed_user_id"], 777)

        # Clear allowed user & re-enable smart watch_all
        res2 = self.executor.execute(
            {
                "action": "set_chat_mode",
                "scope": "current",
                "watch_all_messages": True,
                "response_mode": "smart",
                "clear_allowed_user": True,
            },
            ctx,
        )
        self.assertTrue(res2["ok"])
        s2 = self.db.get_chat_settings(-100123, is_private=False)
        self.assertTrue(s2["watch_all_messages"])
        self.assertEqual(s2["response_mode"], "smart")
        self.assertIsNone(s2["allowed_user_id"])

        # Ignore action returns cleanly
        ign = self.executor.execute({"action": "ignore"}, ctx)
        self.assertTrue(ign["ok"])
        self.assertEqual(ign["action"], "ignore")


    def test_set_chat_photo_uploads_input_file_and_recent_fallback(self) -> None:
        self.db.record_message(-100123, 801, 555, "amo", "", file_id="AgACAgUAAxkBAAI_TEST")
        ctx = {"chat_id": -100123, "photo_file_id": ""}

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
            def json(self):
                return self._payload

        with patch.object(self.executor, "_download_telegram_file", return_value=(b"JPEGDATA", "pic.jpg", None)) as mock_dl:
            with patch("layer2.requests.post", return_value=FakeResp({"ok": True, "result": True})) as mock_post:
                res = self.executor.execute(
                    {"action": "tg_api", "method": "setChatPhoto", "params": {"photo": "ATTACHED_PHOTO"}},
                    ctx,
                )
                self.assertTrue(res["ok"])
                mock_dl.assert_called_once_with("AgACAgUAAxkBAAI_TEST")
                self.assertIn("files", mock_post.call_args.kwargs)
                self.assertEqual(mock_post.call_args.kwargs["data"], {"chat_id": "-100123"})

        with patch("layer2.requests.post", return_value=FakeResp({"ok": False, "error_code": 400, "description": "Bad Request: CHAT_NOT_MODIFIED"})):
            dres = self.executor.execute({"action": "tg_api", "method": "deleteChatPhoto", "params": {}}, ctx)
            self.assertFalse(dres["ok"])
            self.assertIn("doesn't have a group photo", dres["error"])


    def test_ephemeral_messages_across_actions_and_triggers(self) -> None:
        from datetime import datetime, timedelta, timezone
        ctx = {"chat_id": -100123, "sender_id": 555}

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": {"message_id": 901}}) as mock_api:
            res = self.executor.execute(
                {"action": "remind", "text": "Temp alert!", "ephemeral_seconds": 30},
                ctx,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["ephemeral_seconds"], 30)
            # ephemeral_seconds must be stripped before calling Telegram Bot API
            mock_api.assert_called_once_with("sendMessage", {"chat_id": -100123, "text": "Temp alert!"})

        # Should not be due immediately, should be due after 35s
        self.assertEqual(len(self.db.claim_due_deletes(limit=10, now_utc=datetime.now(timezone.utc))), 0)
        due = self.db.claim_due_deletes(limit=10, now_utc=datetime.now(timezone.utc) + timedelta(seconds=35))
        self.assertEqual(len(due), 1)
        self.assertEqual(due[0]["message_id"], 901)

    def test_user_specific_targeting_by_name_and_user_message_ref(self) -> None:
        self.db.upsert_user(-100123, 777, "", "Kuromi")
        self.db.upsert_user(-100123, 555, "amo", "Amo")
        self.db.record_message(-100123, 100, 777, "", "kuromi msg")
        self.db.record_message(-100123, 101, 555, "amo", "owner msg")

        ctx = {"chat_id": -100123, "sender_id": 555, "current_message_id": 102}
        # Targeting Kuromi's message must pick 100, not owner's 101
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "deleteMessage", "result": True}) as mock_api:
            res = self.executor.execute(
                {"action": "tg_api", "method": "deleteMessage", "params": {"message_id": "USER_MESSAGE:Kuromi"}},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with("deleteMessage", {"chat_id": -100123, "message_id": 100})

        # Trigger created by owner (555) for "Kuromi" (777)
        t_res = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Watch Kuromi",
                "event_type": "chat_update",
                "filter_user_id": "Kuromi",
                "task": {"action": "tg_api", "method": "sendMessage", "params": {"text": "Updated {EVENT_FULL_NAME}", "ephemeral_seconds": 25}},
            },
            ctx,
        )
        self.assertTrue(t_res["ok"])
        self.assertEqual(t_res["result"]["filter_user_id"], 777)

        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": {"message_id": 902}}) as mock_api:
            # Owner update -> must NOT fire
            self.executor.run_matching_triggers(-100123, "chat_update", {"chat_id": -100123, "event_user_id": 555, "event_full_name": "Amo"})
            mock_api.assert_not_called()

            # Kuromi update -> MUST fire
            self.executor.run_matching_triggers(-100123, "chat_update", {"chat_id": -100123, "event_user_id": 777, "event_full_name": "Kuromi"})
            mock_api.assert_called_once_with("sendMessage", {"chat_id": -100123, "text": "Updated Kuromi"})


    def test_telegram_native_ephemeral_message_parameters(self) -> None:
        self.db.upsert_user(-100123, 777, "bob", "Bob")
        ctx = {"chat_id": -100123, "sender_id": 555}

        # 1. remind with ephemeral_user_id -> sends sendMessage with ephemeral_message_parameters
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": {"ephemeral_message_id": 11}}) as mock_api:
            res = self.executor.execute(
                {"action": "remind", "text": "Only Bob sees this", "ephemeral_user_id": "@bob"},
                ctx,
            )
            self.assertTrue(res["ok"])
            mock_api.assert_called_once_with(
                "sendMessage",
                {
                    "chat_id": -100123,
                    "text": "Only Bob sees this",
                    "ephemeral_message_parameters": {"receiver_user_id": 777},
                },
            )

        # 2. trigger with ephemeral_message_parameters.receiver_user_id = EVENT_USER_ID
        t_res = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Ephemeral welcome",
                "event_type": "join",
                "task": {
                    "action": "tg_api",
                    "method": "sendMessage",
                    "params": {
                        "text": "Secret welcome {EVENT_FULL_NAME}",
                        "ephemeral_message_parameters": {"receiver_user_id": "EVENT_USER_ID"},
                    },
                },
            },
            ctx,
        )
        self.assertTrue(t_res["ok"])
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": {"ephemeral_message_id": 12}}) as mock_api:
            self.executor.run_matching_triggers(-100123, "join", {"chat_id": -100123, "event_user_id": 777, "event_full_name": "Bob"})
            mock_api.assert_called_once_with(
                "sendMessage",
                {
                    "chat_id": -100123,
                    "text": "Secret welcome Bob",
                    "ephemeral_message_parameters": {"receiver_user_id": 777},
                },
            )


    def test_edit_trigger_and_hash_id_deletion(self) -> None:
        self.db.upsert_user(-100123, 6349073059, "Itz_kmii", "Kuromi")
        ctx = {"chat_id": -100123, "sender_id": 555}
        t_res = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Welcome @Itz_kmii on join",
                "event_type": "join",
                "filter_user_id": "@Itz_kmii",
                "task": {"action": "tg_api", "method": "sendMessage", "params": {"text": "Welcome {EVENT_MENTION}!"}},
            },
            ctx,
        )
        self.assertTrue(t_res["ok"])
        tid = t_res["result"]["trigger_id"]

        # Edit trigger #id to apply to everyone
        e_res = self.executor.execute(
            {
                "action": "edit_trigger",
                "trigger_id": f"#{tid}",
                "title": "Welcome everyone on join",
                "clear_filter_user": True,
            },
            ctx,
        )
        self.assertTrue(e_res["ok"])
        self.assertIsNone(e_res["result"]["filter_user_id"])
        self.assertEqual(e_res["result"]["title"], "Welcome everyone on join")

        # Now any joining user triggers it
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "sendMessage", "result": True}) as mock_api:
            self.executor.run_matching_triggers(-100123, "join", {"chat_id": -100123, "event_user_id": 888, "event_full_name": "NewUser"})
            mock_api.assert_called_once()

        # Delete via #id
        d_res = self.executor.execute({"action": "delete_trigger", "trigger_id": f"#{tid}"}, ctx)
        self.assertTrue(d_res["ok"])
        self.assertEqual(len(self.db.list_event_triggers(-100123)), 0)

    def test_fast_confirm_reply_skips_second_llm_and_cache_invalidation(self) -> None:
        # Fast-path actions should NOT call_llm
        with patch("layer1.call_llm") as mock_llm:
            r1 = format_execution_reply("https://fake", "pin this", {"ok": True, "method": "pinChatMessage"})
            r2 = format_execution_reply("https://fake", "delete #4", {"ok": True, "method": "delete_trigger"})
            r3 = format_execution_reply("https://fake", "react fire", {"ok": True, "method": "setMessageReaction", "params": {"reaction": [{"emoji": "🔥"}]}})
            self.assertEqual(r1, "Pinned.")
            self.assertEqual(r2, "Deleted that trigger.")
            self.assertEqual(r3, "Reacted with 🔥.")
            mock_llm.assert_not_called()

        # Info/list actions MUST still call_llm
        with patch("layer1.call_llm", return_value="Admins: Amo") as mock_llm:
            r_info = format_execution_reply("https://fake", "who are admins", {"ok": True, "method": "getChatAdministrators", "result": []})
            self.assertEqual(r_info, "Admins: Amo")
            mock_llm.assert_called_once()

        # Trigger cache invalidation check
        ctx = {"chat_id": -100123, "sender_id": 555}
        t = self.executor.execute(
            {
                "action": "create_trigger",
                "title": "Cached trigger",
                "event_type": "join",
                "task": {"action": "remind", "text": "hi"},
            },
            ctx,
        )
        self.assertEqual(len(self.db.list_event_triggers(-100123)), 1)
        self.executor.execute({"action": "delete_trigger", "trigger_id": t["result"]["trigger_id"]}, ctx)
        self.assertEqual(len(self.db.list_event_triggers(-100123)), 0)

    def test_send_then_edit_chain_and_delete_self_last_message(self) -> None:
        from docs_lookup import CORE_METHODS
        self.assertIn("editMessageText", CORE_METHODS)

        # User sent 699; Daz sends 700 and edits 700 in one multi turn
        self.db.record_message(-100123, 699, 555, "amo", "send hello then edit")
        ctx = {"chat_id": -100123, "sender_id": 555, "self_bot_id": 999, "self_bot_username": "@DAZ_xBot", "current_message_id": 699}

        def fake_api(method, params):
            if method == "sendMessage":
                return {"ok": True, "method": method, "params": params, "result": {"message_id": 700}}
            return {"ok": True, "method": method, "params": params, "result": True}

        with patch.object(self.executor, "_call_telegram_api", side_effect=fake_api) as mock_api:
            res = self.executor.execute(
                {
                    "action": "multi",
                    "steps": [
                        {"action": "tg_api", "method": "sendMessage", "params": {"text": "hello"}},
                        {"action": "tg_api", "method": "editMessageText", "params": {"message_id": "LAST_SENT_MESSAGE", "text": "hello again"}},
                    ],
                },
                ctx,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["all_ok"])
            self.assertEqual(mock_api.call_args_list[1][0], ("editMessageText", {"chat_id": -100123, "message_id": 700, "text": "hello again"}))

        # User sends 701 ("Delete your last message") -> SELF_LAST_MESSAGE must resolve to 700, not 699 or 701
        self.db.record_message(-100123, 701, 555, "amo", "Delete your last message")
        ctx2 = {"chat_id": -100123, "sender_id": 555, "self_bot_id": 999, "current_message_id": 701}
        with patch.object(self.executor, "_call_telegram_api", return_value={"ok": True, "method": "deleteMessage", "result": True}) as mock_api:
            d_res = self.executor.execute(
                {"action": "tg_api", "method": "deleteMessage", "params": {"message_id": "SELF_LAST_MESSAGE"}},
                ctx2,
            )
            self.assertTrue(d_res["ok"])
            mock_api.assert_called_once_with("deleteMessage", {"chat_id": -100123, "message_id": 700})

    def test_forget_normalized_key_and_truncation_guard(self) -> None:
        ctx = {"chat_id": -100123}
        self.executor.execute({"action": "remember", "key": "favourite_colour", "value": "green"}, ctx)
        self.assertEqual(len(self.db.list_memories(-100123)), 1)
        # Forget with space instead of underscore must still erase it
        self.executor.execute({"action": "forget", "key": "favourite colour"}, ctx)
        self.assertEqual(len(self.db.list_memories(-100123)), 0)

        # Truncated JSON or mid-word reply must not leak raw JSON or cut off mid-word
        parsed = parse_json_decision('{"action": "chat", "reply": "Looks like you are asking about something spe')
        self.assertEqual(parsed["action"], "chat")
        self.assertEqual(parsed["reply"], "Looks like you are asking about something.")


if __name__ == "__main__":
    unittest.main()
