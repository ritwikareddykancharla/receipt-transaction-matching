# HTTP API

The service is a FastAPI app (`src/receipt_match/api.py`). Start it with

```bash
uv run uvicorn receipt_match.api:app_factory --factory --port 8000
RTM_LLM=bedrock AWS_PROFILE=<profile> AWS_REGION=us-west-2 \
  uv run uvicorn receipt_match.api:app_factory --factory --port 8000   # with model adjudication
```

OpenAPI is served at `/docs`. No authentication is implemented; put the service behind your own gateway.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RTM_LLM` | unset | `bedrock` enables the model for the `llm` and `combined` matchers and for `/v1/extract` with `method: llm`. Unset: no model; close calls come back as `needs_review`. |
| `BEDROCK_MODEL_ID` | `us.anthropic.claude-haiku-5-5` | Bedrock model or inference profile. |
| `RTM_RULES_CONFIG` | `bench/results/rules_config.json` | Weights and thresholds tuned on the dev split. Falls back to built-in defaults if missing. |
| `RTM_UI_DIR` | `ui/` | Static results page served at `/`. |

## `GET /healthz`

```json
{"ok": true, "llm": "us.anthropic.claude-haiku-5-5"}
```

## `POST /v1/extract`

Reads merchant, date and total from receipt OCR text.

Request

| Field | Type | Notes |
| --- | --- | --- |
| `ocr_text` | string, 1 to 50,000 chars | Lines of OCR text in reading order. |
| `method` | `rules` (default) or `llm` | `llm` needs `RTM_LLM=bedrock`, otherwise 503. |

Response: `{"merchant": "BOOK TA .K(TAMAN DAYA) SDN BHD", "date": "2018-12-25", "total": 9.0}`. Any field may be `null`.

## `POST /v1/match`

Chooses the card charge a receipt paid for, or says there is none.

Request

| Field | Type | Notes |
| --- | --- | --- |
| `ocr_text` | string | Needed by `llm` and by the model step of `combined`. If `fields` is absent, the rules extractor reads the fields from it. |
| `fields` | object, optional | `merchant`, `date` (ISO), `total`. Overrides extraction, for callers that already have structured data. |
| `candidates` | list, 1 to 200 | Each `{id, descriptor, amount, posted}`; ids must be unique (422 otherwise). |
| `matcher` | `rules`, `llm`, `combined` (default) | See the README for what each does. |

Response

```json
{
  "match": "T1",
  "status": "matched",
  "confidence": 1.0,
  "decided_by": "rules",
  "fields_used": {"merchant": "BOOK TA .K(TAMAN DAYA) SDN BHD", "date": "2018-12-25", "total": 9.0},
  "candidates": [
    {"id": "T1", "amount_score": 1.0, "date_score": 0.96, "merchant_score": 0.95, "total_score": 0.97},
    {"id": "T3", "amount_score": 1.0, "date_score": 0.92, "merchant_score": 0.31, "total_score": 0.66}
  ],
  "llm_calls": 0,
  "cost_usd": 0.0,
  "latency_ms": 0.41,
  "reason": ""
}
```

| Field | Meaning |
| --- | --- |
| `status` | `matched`, `no_match`, or `needs_review` (combined matcher without a configured model, for a receipt in the middle band). |
| `decided_by` | `rules` (accepted by the scorer), `rules_no_match` (nothing plausible), `llm` (model decided), `llm_error` (Bedrock failed after retries or the reply could not be parsed; treated as no match), `needs_review`. |
| `confidence` | For `rules`: the top weighted score, lowered when the margin over the runner-up is short. For `llm`: the model's own 0 to 100 confidence divided by 100. The combined matcher reports 1.0 for auto-accepted receipts. Not calibrated; use it only to rank. |
| `candidates` | Every candidate's feature scores, best first. |

Errors: 422 for validation failures (no `ocr_text` and no `fields`, duplicate ids, empty candidate list, `llm` matcher without `ocr_text`); 503 when the request needs a model and none is configured.
