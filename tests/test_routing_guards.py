import unittest
from routing_guards import repair_false_refusal_decision, strip_poisoned_refusals


class TestRoutingGuards(unittest.TestCase):
    def test_strip_poisoned_refusals(self):
        hist = [
            {"role": "User", "content": "Describe this video daz"},
            {"role": "Assistant", "content": "Video dekh nahi sakta Amo 😅 but screenshot bhej do"},
            {"role": "Assistant", "content": "Haan Amo, bolo"},
            {"role": "User", "content": "I can't see it either"},
        ]
        out = strip_poisoned_refusals(hist)
        self.assertEqual(len(out), 3)
        self.assertTrue(all("Video dekh nahi sakta" not in x["content"] for x in out))

    def test_video_refusal_recovers_to_analyze_image(self):
        dec = {"action": "chat", "reply": "Video dekh nahi sakta Amo"}
        ctx = {"photo_file_id": "vid_123"}
        repaired = repair_false_refusal_decision("Describe this video daz", dec, ctx)
        self.assertEqual(repaired["action"], "analyze_image")
        self.assertIn("1 short, direct sentence", repaired["prompt"])

    def test_pfp_requests_route_correctly(self):
        self.assertEqual(
            repair_false_refusal_decision("Daz what's my pfp", {"action": "chat", "reply": "I can't see profile photos"}, {}),
            {
                "action": "analyze_profile_photo",
                "target": "SENDER",
                "prompt": "Describe this profile picture in 1 short, direct sentence.",
            },
        )
        self.assertEqual(
            repair_false_refusal_decision("what's @cyberx's dp?", {"action": "chat", "reply": ""}, {})["target"],
            "@cyberx",
        )
        self.assertEqual(
            repair_false_refusal_decision("describe the group pfp", {"action": "chat", "reply": ""}, {})["target"],
            "GROUP",
        )
        self.assertEqual(
            repair_false_refusal_decision("what is your pfp", {"action": "chat", "reply": ""}, {})["target"],
            "SELF_BOT",
        )
        self.assertEqual(
            repair_false_refusal_decision(
                "what's his pfp",
                {"action": "chat", "reply": ""},
                {"reply_to_message": {"message_id": 42}},
            )["target"],
            "REPLY_USER",
        )

    def test_normal_chat_not_hijacked(self):
        dec = {"action": "chat", "reply": "Haha chill Amo!"}
        self.assertEqual(repair_false_refusal_decision("hey daz how are you", dec, {}), dec)
        self.assertEqual(repair_false_refusal_decision("nice photo bro", dec, {"photo_file_id": "img_1"}), dec)

    def test_live_group_fact_refusal_recovers(self):
        self.assertEqual(
            repair_false_refusal_decision(
                "how many members are here",
                {"action": "chat", "reply": "I don't have access to that"},
                {},
            )["method"],
            "getChatMemberCount",
        )
        self.assertEqual(
            repair_false_refusal_decision(
                "what is the group name",
                {"action": "chat", "reply": "I can't check that"},
                {},
            )["method"],
            "getChat",
        )


if __name__ == "__main__":
    unittest.main()
