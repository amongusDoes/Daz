import unittest

from retrieval import filter_dynamic_items, score_text, select_relevant_memories, select_relevant_messages


class TestRetrieval(unittest.TestCase):
    def test_select_relevant_memories_prioritizes_rules_and_query_match(self) -> None:
        memories = [
            {"mem_key": f"note_{i}", "mem_value": f"random fact {i}"}
            for i in range(15)
        ]
        memories.append({"mem_key": "rule_tone", "mem_value": "Keep replies casual"})
        memories.append({"mem_key": "kuromi_bio", "mem_value": "Kuromi likes pixel art and midnight snacks"})

        selected = select_relevant_memories("what does kuromi like", memories, max_items=6, always_recent=2)
        keys = [m["mem_key"] for m in selected]
        self.assertIn("rule_tone", keys)
        self.assertIn("kuromi_bio", keys)
        self.assertLessEqual(len(selected), 6)

    def test_select_relevant_messages_recalls_older_matches(self) -> None:
        msgs = [
            {"message_id": 1, "username": "kuromi", "text": "let's play among us at midnight"},
            {"message_id": 2, "username": "amo", "text": "bet, lobby code later"},
        ] + [
            {"message_id": i, "username": "other", "text": f"unrelated chatter {i}"}
            for i in range(3, 15)
        ]
        latest, recalled = select_relevant_messages("what did u talk with kuromi", msgs, always_recent=4, max_recalled=3)
        self.assertEqual(len(latest), 4)
        recalled_ids = [m["message_id"] for m in recalled]
        self.assertIn(1, recalled_ids)

    def test_filter_dynamic_items_hides_unrelated_when_idle(self) -> None:
        triggers = [
            {"title": "Welcome new members", "event_type": "join", "filter_text": ""},
            {"title": "Auto-approve @Itz_kmii", "event_type": "join_request", "filter_text": ""},
        ]
        idle = filter_dynamic_items(
            "wyd",
            triggers,
            text_fn=lambda t: f"{t['title']} {t['event_type']}",
            intent_keywords={"trigger", "triggers", "join", "welcome"},
            max_when_relevant=10,
            max_when_idle=2,
        )
        self.assertEqual(idle, [])

        relevant = filter_dynamic_items(
            "show my triggers",
            triggers,
            text_fn=lambda t: f"{t['title']} {t['event_type']}",
            intent_keywords={"trigger", "triggers", "join", "welcome"},
            max_when_relevant=10,
            max_when_idle=2,
        )
        self.assertEqual(len(relevant), 2)

    def test_score_text_handles_partial_usernames(self) -> None:
        self.assertGreater(score_text("kuromi", "@kuromi_x talked about games"), 0.25)


if __name__ == "__main__":
    unittest.main()
