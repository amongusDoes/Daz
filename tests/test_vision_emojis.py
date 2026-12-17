import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from db import Database
from layer1 import vision_tag_emoji
from layer2 import Layer2Executor


class TestVisionEmojiTagging(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test.db"
        self.db = Database(sqlite_path=str(self.db_path))
        self.executor = Layer2Executor("fake-token", self.db)
        self.chat_id = -100123456

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_add_emoji_pack_saves_thumbnail_for_animated_and_file_id_for_static(self) -> None:
        fake_resp = {
            "ok": True,
            "method": "getStickerSet",
            "result": {
                "stickers": [
                    {
                        "custom_emoji_id": "1001",
                        "emoji": "🔥",
                        "is_animated": True,
                        "file_id": "anim-file-1",
                        "thumbnail": {"file_id": "thumb-file-1"},
                    },
                    {
                        "custom_emoji_id": "1002",
                        "emoji": "😎",
                        "is_animated": False,
                        "is_video": False,
                        "file_id": "static-file-2",
                    },
                ]
            },
        }
        with patch.object(self.executor, "_call_telegram_api", return_value=fake_resp):
            res = self.executor.execute(
                {"action": "add_emoji_pack", "pack": "https://t.me/addemoji/TestVisionPack"},
                {"chat_id": self.chat_id},
            )
        self.assertTrue(res["ok"])
        items = self.db.list_custom_emojis(pack_name="TestVisionPack", only_untagged=True)
        self.assertEqual(len(items), 2)
        by_ceid = {e["custom_emoji_id"]: e for e in items}
        self.assertEqual(by_ceid["1001"]["thumb_file_id"], "thumb-file-1")
        self.assertEqual(by_ceid["1002"]["thumb_file_id"], "static-file-2")

    def test_vision_tag_emoji_uses_local_smolvlm_and_falls_back(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"fake"
        with patch(
            "vision.describe_emoji_with_smolvlm",
            return_value='{"tag": "Smug!", "meaning": "smug grinning anime face"}',
        ):
            tag, desc = vision_tag_emoji(
                png_bytes,
                fallback_emoji="😏",
                pack_name="AnimePack",
            )
        self.assertEqual(tag, "smug")
        self.assertIn("smug grinning", desc)

        with patch(
            "vision.describe_emoji_with_smolvlm",
            side_effect=RuntimeError("torch missing"),
        ), patch("layer1.call_llm", return_value="Fire"):
            tag2, desc2 = vision_tag_emoji(
                png_bytes,
                fallback_emoji="🔥",
                pack_name="AnimePack",
                base_url="https://example.com/v1",
            )
        self.assertEqual(tag2, "fire")
        self.assertIn("🔥", desc2)

    def test_vision_tag_emoji_plain_word_output(self) -> None:
        with patch("vision.describe_emoji_with_smolvlm", return_value="Crying!"):
            tag, desc = vision_tag_emoji(b"img", fallback_emoji="😭", pack_name="MoodPack")
        self.assertEqual(tag, "crying")
        self.assertIn("smolvlm:", desc)

    def test_vision_tag_emoji_uses_remote_daz_trainer_endpoint(self) -> None:
        fake_resp = MagicMock()
        fake_resp.text = '{"status": "ok", "tag": "Wave", "meaning": "friendly waving hand"}'
        fake_resp.json.return_value = {"status": "ok", "tag": "Wave", "meaning": "friendly waving hand"}
        fake_resp.raise_for_status.return_value = None
        with patch("layer1.requests.post", return_value=fake_resp) as mock_post:
            tag, desc = vision_tag_emoji(
                b"pngdata",
                fallback_emoji="👋",
                pack_name="GreetPack",
                trainer_url="https://daz-trainer.altare.example/",
            )
        mock_post.assert_called_once()
        called_url = mock_post.call_args[0][0]
        self.assertEqual(called_url, "https://daz-trainer.altare.example/vision/tag-emoji")
        self.assertEqual(tag, "wave")
        self.assertIn("friendly waving hand", desc)


if __name__ == "__main__":
    unittest.main()
