from fca.decide.laya_client import LayaClient


class FakeAgent:
    def predict(self, state, questions):
        assert "intent" in questions and "risk" in questions
        return {
            "answers": {
                "intent": {"choice": "advance_right", "answer_confidence": 0.9,
                           "confidence": 0.8},
                "risk": {"choice": "cautious", "answer_confidence": 0.6,
                         "confidence": 0.5},
            }
        }


def test_parse_laya_result_without_loading_model():
    client = LayaClient(device="cpu")
    client._agent = FakeAgent()
    answer = client.predict("state")
    assert answer.intent == "advance_right"
    assert answer.intent_p == 0.9
    assert answer.intent_conf == 0.8
    assert answer.risk == "cautious"
    assert answer.risk_p == 0.6
    assert answer.risk_conf == 0.5
