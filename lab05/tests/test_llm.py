import asyncio
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.llm import OllamaBackend, validate_decision


class _Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": "not JSON"},
                "prompt_eval_count": 7, "eval_count": 2}


class _Client:
    def __init__(self):
        self.payload = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json):
        self.payload = (url, json)
        return _Response()


class OllamaProtocolTests(unittest.TestCase):
    def test_malformed_json_becomes_invalid_proposal_for_retry(self):
        fake = _Client()
        with patch("src.llm.httpx.AsyncClient", return_value=fake):
            reply = asyncio.run(OllamaBackend("qwen2.5:3b")._chat(
                [{"role": "user", "content": "test"}], {"type": "object"}))
        self.assertEqual(reply.prompt_eval_count, 7)
        self.assertEqual(reply.eval_count, 2)
        self.assertEqual(reply.data["raw"], "not JSON")
        with self.assertRaises(ValidationError):
            validate_decision(reply.data)
        url, payload = fake.payload
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], {"type": "object"})
        self.assertEqual(payload["options"], {
            "temperature": 0, "seed": 42, "num_ctx": 4096,
            "num_predict": 256})


if __name__ == "__main__":
    unittest.main()
