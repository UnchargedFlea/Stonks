import unittest, json
from unittest.mock import patch
import ollama_agents

VALID = {
    "observations": ["Price is below SMA50."],
    "interpretation": ["Momentum is weak."],
    "risks": ["Volatility is elevated."],
    "missing_information": ["Recent filing not provided."],
    "self_critique": ["Provider data is unverified."],
    "claims": {
        "rsi_classification": "neutral",
        "price_vs_sma50": "below",
        "price_vs_sma200": "below",
        "sma50_vs_sma200": "below"
    }
}

class ReliableOutputTests(unittest.TestCase):
    def test_valid_schema(self):
        self.assertEqual(ollama_agents._parse_structured(json.dumps(VALID)), VALID)

    def test_truncated_json_rejected(self):
        self.assertIsNone(ollama_agents._parse_structured(json.dumps(VALID)[:-8]))

    def test_wrong_field_type_rejected(self):
        bad = dict(VALID)
        bad["risks"] = "No risks"
        self.assertIsNone(ollama_agents._parse_structured(json.dumps(bad)))

    def test_missing_claim_rejected(self):
        bad = dict(VALID)
        bad["claims"] = dict(VALID["claims"])
        bad["claims"].pop("price_vs_sma50")
        self.assertIsNone(ollama_agents._parse_structured(json.dumps(bad)))

    def test_retry_recovers(self):
        with patch.object(ollama_agents, "_chat", side_effect=[('{"observations":[', 2.0), (json.dumps(VALID), 3.0)]) as mock:
            report, elapsed = ollama_agents._generate_specialist("http://localhost:11434", "test-model", "system", "evidence", 30)
        self.assertTrue(report["structured_ok"])
        self.assertEqual(report["attempts"], 2)
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(elapsed, 5.0)

if __name__ == "__main__":
    unittest.main()
