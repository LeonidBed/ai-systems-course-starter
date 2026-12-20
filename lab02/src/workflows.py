import json
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter
from pydantic import (
    BaseModel, ConfigDict, Field, ValidationError, create_model
)
from src.schemas import Response, ENUM_FIELDS, OPTIONAL_FIELDS
from src.prompts import TASK_RULES

FIRST, SECOND = tuple(ENUM_FIELDS)
DETAILS = (*OPTIONAL_FIELDS, "summary")

def partial_schema(name, fields):
    definitions = {
        f: (Response.model_fields[f].annotation,
            deepcopy(Response.model_fields[f]))
        for f in fields
    }
    return create_model(
        name, __config__=Response.model_config, **definitions
    )

Classes = partial_schema("Classes", (FIRST, SECOND))
Details = partial_schema("Details", DETAILS)
Route = partial_schema("Route", (FIRST,))
Branch = partial_schema("Branch", (SECOND, *DETAILS))
Expected = partial_schema("Expected", (FIRST, SECOND, *OPTIONAL_FIELDS))

class Review(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True
    )
    approve: bool
    feedback: str = Field(min_length=1)

# TODO: адаптуйте гілки до свого варіанта.
ROUTE_HINTS = {
    "billing": "Уточни втрату коштів і наявність обходу.",
    "technical_bug": "Уточни недоступну функцію та її вплив.",
    "account_access": "Уточни проблему входу й альтернативи.",
    "feature_request": "Відрізни нову функцію від дефекту.",
}

# TODO: адаптуйте критерії оцінювача до свого варіанта.
REVIEW_RULES = (
    "Перевір категорію та пріоритет за предметними правилами, "
    "точність коду помилки й назви модуля, відсутність вигадок "
    "та відповідність summary початковому тексту. "
    "approve=true тільки для правильної відповіді. "
    "У feedback коротко поясни прийняття або вкажи виправлення."
)

def stage_prompt(instructions):
    return (
        TASK_RULES + "\nЗавдання поточного етапу: " + instructions +
        "\nПоверни один JSON лише за схемою поточного етапу, "
        "без Markdown. Інші поля задачі не повертай."
    )

WORKFLOWS = (
    "direct", "chaining", "routing",
    "parallel", "evaluator_optimizer"
)

def pack(text, **context):
    return json.dumps(
        {"input_text": text, **context}, ensure_ascii=False
    )

class StageError(Exception):
    pass

class ApiStageError(StageError):
    pass

def run_workflow(name, text, client):
    events = []
    lock = Lock()
    started = perf_counter()

    def call(stage, instructions, payload, schema):
        system = stage_prompt(instructions)
        started_at = perf_counter() - started
        r = client.call_structured(
            system, payload, schema, max_retries=1
        )
        ended_at = perf_counter() - started
        event = {
            "stage": stage,
            "started_at": started_at,
            "ended_at": ended_at,
            "parsed": r.parsed,
            "valid_pass1": r.valid_pass1,
            "latency_sec": r.latency_sec,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "attempts": r.attempts,
        }
        with lock:
            events.append(event)
        api_error = next((a["api_error"] for a in r.attempts
                          if a.get("api_error")), None)
        if api_error:
            raise ApiStageError(f"{stage}: {api_error}")
        if r.parsed is None:
            raise StageError(stage)
        return r.parsed

    def classify():
        return call("classify", "Визнач обидва категоріальні поля.",
                    pack(text), Classes)

    def extract(classes=None):
        payload = pack(text) if classes is None else pack(
            text, predicted_classes=classes
        )
        return call(
            "extract",
            "Видобудь усі деталі та сформуй короткий опис. "
            "Джерело фактів - початковий текст. "
            "Прогнозовані класи лише допоміжний контекст.",
            payload, Details
        )

    def direct():
        return call("direct", "Розв’яжи задачу повністю.",
                    pack(text), Response)

    def chaining():
        a = classify()
        b = extract(a)
        return {**a, **b}

    def routing():
        route = call("route", "Визнач лише першу категорію.",
                     pack(text), Route)[FIRST]
        hint = (
            ROUTE_HINTS[route] +
            " Поверни всі поля поточної схеми. "
            "Маршрут лише допоміжний контекст; "
            "джерело фактів - початковий текст."
        )
        b = call("branch:" + route, hint,
                 pack(text, predicted_route=route), Branch)
        return {FIRST: route, **b}

    def parallel():
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(classify)
            fb = pool.submit(extract)
            a, b = fa.result(), fb.result()
        return {**a, **b}

    def evaluator_optimizer():
        draft = direct()
        review = call(
            "review",
            REVIEW_RULES,
            pack(text, candidate=draft), Review
        )
        if review["approve"]:
            return draft
        return call(
            "revise",
            "Виправ відповідь з урахуванням зауважень. "
            "Перевір факти за початковим текстом.",
            pack(text, candidate=draft,
                 feedback=review["feedback"]), Response
        )

    implementations = {
        "direct": direct, "chaining": chaining,
        "routing": routing, "parallel": parallel,
        "evaluator_optimizer": evaluator_optimizer
    }
    predicted, error, failed_api = None, None, False
    try:
        obj = implementations[name]()
        predicted = Response.model_validate_json(
            json.dumps(obj, ensure_ascii=False)
        ).model_dump(mode="json")
    except ApiStageError as exc:
        error = str(exc)
        failed_api = True
    except (StageError, ValidationError) as exc:
        error = str(exc)

    # Both parallel stages finish even if one fails. Preserve an API failure
    # reported by either stage when the other stage also fails validation.
    api_errors = [f"{e['stage']}: {a['api_error']}" for e in events
                  for a in e["attempts"] if a.get("api_error")]
    if api_errors:
        error = api_errors[0]
        failed_api = True

    elapsed = perf_counter() - started

    def total(key):
        values = [e[key] for e in events]
        return (sum(values) if values and
                all(v is not None for v in values) else None)

    return {
        "predicted": predicted,
        "valid_pass1": (
            predicted is not None and
            all(e["valid_pass1"] for e in events)
        ),
        "latency_sec": elapsed,
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "calls": sum(len(e["attempts"]) for e in events),
        "events": events,
        "error": error,
        "api_error": failed_api,
    }
