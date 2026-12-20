"""Offline tests, no GPU, API key or model server required."""
import json
import unittest
from pathlib import Path
from pydantic import ValidationError
from src.schemas import Response, ENUM_FIELDS, OPTIONAL_FIELDS
from src.evaluator import scores,unanimity
from src.client import UnifiedLLMClient,ModelConfig
from run_experiment import read_dataset,select_stability_cases

GOOD={f:getattr(values[0],"value",values[0]) for f,values in ENUM_FIELDS.items()}
GOOD.update({f:None for f in OPTIONAL_FIELDS})
GOOD["summary"]="Короткий коректний опис."
def envelope(content):
    return {"choices":[{"message":{"content":content},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":10,"completion_tokens":5}}

class StarterTests(unittest.TestCase):
    def test_active_dataset(self):
        self.assertEqual(len(read_dataset(Path("data/dev_dataset.json"))),5)
        self.assertIn(len(read_dataset(Path("data/test_dataset.json"))),(15,20))
    def test_required_nullable_and_extra(self):
        for bad in ({k:v for k,v in GOOD.items() if k!=OPTIONAL_FIELDS[0]},
                    {**GOOD,"extra":5},{**GOOD,OPTIONAL_FIELDS[0]:[]},
                    {**GOOD,"summary":"                    "}):
            with self.assertRaises(ValidationError):
                Response.model_validate_json(json.dumps(bad))
    def test_retry(self):
        responses=iter([envelope("not json"),envelope(json.dumps(GOOD))])
        client=UnifiedLLMClient(ModelConfig("A","fake","http://localhost/v1","fake"),
                                transport=lambda payload:next(responses))
        r=client.call_structured("system","user",Response)
        self.assertFalse(r.valid_pass1);self.assertEqual(r.parsed,GOOD)
        self.assertEqual(r.prompt_tokens,20);self.assertEqual(len(r.attempts),2)
    def test_no_retry_transport_error(self):
        def fail(payload): raise TimeoutError()
        r=UnifiedLLMClient(ModelConfig("A","fake","http://localhost/v1","fake"),
                            transport=fail).call_structured("s","u",Response)
        self.assertIsNone(r.parsed);self.assertEqual(len(r.attempts),1)
    def test_metrics_invalid_is_not_null(self):
        expected={k:v for k,v in GOOD.items() if k!="summary"}
        rows=[{"expected":expected,"predicted":GOOD,"valid_pass1":True,"latency_sec":1},
              {"expected":expected,"predicted":None,"valid_pass1":False,"latency_sec":3}]
        r=scores(rows)
        self.assertEqual(r["svr_final"],.5);self.assertEqual(r["accuracy"],.5)
        self.assertEqual(r["optional_field_accuracy"],.5);self.assertEqual(r["median_latency_sec"],2)
        self.assertEqual(unanimity([[GOOD,GOOD,GOOD],[None,None,None]]),.5)
    def test_stability_selects_student_edge_cases_regardless_of_order(self):
        base=[{"id":f"base_{i}","source":"base","difficulty":"edge_case"} for i in range(5)]
        student=[{"id":f"student_{i}","source":"student","difficulty":"edge_case"} for i in range(5)]
        rows=base+student
        expected={r["id"] for r in student}
        self.assertEqual({r["id"] for r in select_stability_cases(rows,final=True)},expected)
        self.assertEqual({r["id"] for r in select_stability_cases(rows[::-1],final=True)},expected)
        self.assertEqual({r["id"] for r in select_stability_cases(rows[::2]+rows[1::2],final=True)},expected)
        self.assertEqual(len(select_stability_cases(rows,final=True)),5)
        incomplete=base+student[:-1]
        with self.assertRaisesRegex(SystemExit,"exactly 5 student edge_case cases; found 4"):
            select_stability_cases(incomplete,final=True)
        self.assertEqual(len(select_stability_cases(incomplete,final=False)),4)

if __name__=="__main__": unittest.main()
