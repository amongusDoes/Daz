import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from db import Database
from layer2 import Layer2Executor
from learning import apply_draft_to_memories, format_draft_for_review
from public_chat_reader import extract_tme_s_urls, fetch_public_telegram_preview, normalize_tme_s_url


SAMPLE_TME_HTML = """
<html><body>
  <div class="tgme_channel_info_header_title">TeleBotHost (TBH) chat</div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="update_chat/101">
      <div class="tgme_widget_message_from_author">Pov : : Dev</div>
      <div class="tgme_widget_message_reply">
        <div class="tgme_widget_message_author">KX4 UNCLE</div>
        <div class="tgme_widget_message_text">Nhi hoga to apse contect kr lunga</div>
      </div>
      <div class="tgme_widget_message_text">all time</div>
      <time datetime="2026-12-16T18:11:00+00:00"></time>
    </div>
  </div>
  <div class="tgme_widget_message_wrap">
    <div class="tgme_widget_message" data-post="update_chat/102">
      <div class="tgme_widget_message_from_author">Kurkure !</div>
      <div class="tgme_widget_message_text">Msg kro</div>
      <time datetime="2026-12-16T18:32:00+00:00"></time>
    </div>
  </div>
</body></html>
"""


class TestLearningAndPublicChat(unittest.TestCase):
    def setUp(self) -> None:
        self.db_file = Path("/tmp/test_daz_learning.db")
        if self.db_file.exists():
            self.db_file.unlink()
        self.db = Database(database_url="", sqlite_path=str(self.db_file))
        self.executor = Layer2Executor("123:FAKE", self.db)

    def tearDown(self) -> None:
        if self.db_file.exists():
            self.db_file.unlink()

    def test_extract_and_parse_public_tme_s_preview(self) -> None:
        urls = extract_tme_s_urls("check http://t.me/s/update_chat please")
        self.assertEqual(urls, ["https://t.me/s/update_chat"])
        norm, uname = normalize_tme_s_url("http://t.me/s/update_chat/55")
        self.assertEqual(norm, "https://t.me/s/update_chat")
        self.assertEqual(uname, "update_chat")

        mock_resp = MagicMock()
        mock_resp.text = SAMPLE_TME_HTML
        mock_resp.raise_for_status.return_value = None
        with patch("public_chat_reader._HTTP.get", return_value=mock_resp):
            res = fetch_public_telegram_preview("http://t.me/s/update_chat")

        self.assertTrue(res["ok"])
        self.assertEqual(res["title"], "TeleBotHost (TBH) chat")
        self.assertEqual(res["message_count"], 2)
        self.assertEqual(res["messages"][0]["author"], "Pov : : Dev")
        self.assertIn("KX4 UNCLE", res["messages"][0]["reply_to"])
        self.assertEqual(res["messages"][1]["text"], "Msg kro")

    def test_learning_mode_and_draft_review_before_saving(self) -> None:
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
                "how_to_reply": ["Keep replies short and casual"],
                "knowledge_items": [{"key": "tbh_help", "value": "Users ask Pov Dev for bot hosting help"}],
            },
        )
        self.assertEqual(self.db.list_memories(cid), [])
        review_text = format_draft_for_review(draft)
        self.assertIn(f"/learn approve {draft['id']}", review_text)

        app_res = self.executor.execute({"action": "approve_learning_draft", "draft_id": draft["id"]}, {"chat_id": cid})
        self.assertTrue(app_res["ok"])
        self.assertEqual(app_res["result"]["saved_items"], 3)

        mems = {m["mem_key"]: m["mem_value"] for m in self.db.list_memories(cid)}
        self.assertIn(f"rule_when_to_reply_{draft['id']}", mems)
        self.assertIn(f"rule_how_to_reply_{draft['id']}", mems)
        self.assertEqual(mems["kb_tbh_help"], "Users ask Pov Dev for bot hosting help")


if __name__ == "__main__":
    unittest.main()
