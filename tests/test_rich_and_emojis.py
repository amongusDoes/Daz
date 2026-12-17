import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from db import Database
from layer1 import distill_emoji_tag, markdown_to_telegram_html
from layer2 import Layer2Executor


class TestRichFormattingAndCustomEmojis(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.db = Database(sqlite_path=str(self.db_path))
        self.executor = Layer2Executor("fake-token", self.db)
        self.chat_id = -100123456

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_rich_markdown_to_telegram_html(self) -> None:
        src = (
            "**Bold** *italic* ~~old~~ ||secret||\n"
            "> quote line\n"
            ">> hidden detail\n"
            "```python\nprint(1)\n```\n"
            '<tg-emoji emoji-id="5368324170671202286">🔥</tg-emoji>'
        )
        out = markdown_to_telegram_html(src)
        self.assertIn("<b>Bold</b>", out)
        self.assertIn("<i>italic</i>", out)
        self.assertIn("<s>old</s>", out)
        self.assertIn("<tg-spoiler>secret</tg-spoiler>", out)
        self.assertIn("<blockquote>quote line</blockquote>", out)
        self.assertIn("<blockquote expandable>hidden detail</blockquote>", out)
        self.assertIn('<pre><code class="language-python">print(1)\n</code></pre>', out)
        self.assertIn('<tg-emoji emoji-id="5368324170671202286">🔥</tg-emoji>', out)

    def test_add_emoji_pack_tag_and_resolve_in_text(self) -> None:
        fake_resp = {
            "ok": True,
            "method": "getStickerSet",
            "result": {
                "stickers": [
                    {"custom_emoji_id": "5368324170671202286", "emoji": "🔥"},
                    {"custom_emoji_id": "5368324170671202287", "emoji": "😂"},
                ]
            },
        }
        with patch.object(self.executor, "_call_telegram_api", return_value=fake_resp):
            res = self.executor.execute(
                {"action": "add_emoji_pack", "pack": "https://t.me/addemoji/CoolPack"},
                {"chat_id": self.chat_id},
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"]["pack_name"], "CoolPack")
        self.assertEqual(res["result"]["saved_count"], 2)

        first_id = res["result"]["emojis"][0]["id"]
        tag_res = self.executor.execute(
            {"action": "tag_emoji", "ref": first_id, "meaning": "hype fire"},
            {"chat_id": self.chat_id},
        )
        self.assertTrue(tag_res["ok"])
        self.assertEqual(tag_res["result"]["tag"], "hype")

        resolved = self.db.resolve_custom_emojis_in_text("Nice job {{emoji:hype}} {{emoji:missing}}")
        self.assertIn('<tg-emoji emoji-id="5368324170671202286">🔥</tg-emoji>', resolved)
        self.assertNotIn("{{emoji:missing}}", resolved)

        rendered = markdown_to_telegram_html(resolved)
        self.assertIn('<tg-emoji emoji-id="5368324170671202286">🔥</tg-emoji>', rendered)

    def test_distill_emoji_tag_single_word_and_llm_fallback(self) -> None:
        self.assertEqual(distill_emoji_tag("", "Laughing"), "laughing")
        with patch("layer1.call_llm", return_value="Roast!"):
            self.assertEqual(distill_emoji_tag("https://example/v1", "when roasting someone hard"), "roast")
        with patch("layer1.call_llm", side_effect=RuntimeError("down")):
            self.assertEqual(distill_emoji_tag("https://example/v1", "when celebrating a win"), "celebrating")


if __name__ == "__main__":
    unittest.main()
