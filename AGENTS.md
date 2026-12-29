# EA_LMStudio — agent notes

A single ComfyUI custom node (`EA_LMStudio`, displayed as **EA LM Studio**) that
runs text and vision generation against a local [LM Studio](https://lmstudio.ai/)
server through the official `lmstudio` Python SDK. It returns three STRING
outputs — `response`, `reasoning`, `troubleshooting` — and renders the response
inside the node.

## Current state

_Last verified: 2026-12-28_

- **Status:** v2.4.6 (reasoning
  split: closing tags repeated after the answer are dropped, everything before
  the last other one is thinking, and XML answers survive after
  `<reasoning>`). Published to the Comfy
  Registry from `main` on every `pyproject.toml` version change.
- **Works:** model discovery + refresh (background-thread startup fetch, a
  live refresh API route with a same-origin guard, and a GET status route
  the frontend uses to warn when LM Studio was unreachable at startup),
  text generation, multi-image VLM input, reasoning extraction (LM Studio's
  own split, then the format list in `lms_reasoning.py`), structured JSON output, stop strings,
  context-overflow policy, speculative decoding with acceptance stats,
  cancellable streaming (including during prompt processing, via the SDK's
  `on_prompt_processing_progress` callback; model load is not cancellable)
  that preserves partial output if the stream dies,
  confirmed VRAM unload of the LLM, the draft model and ComfyUI's own
  models, an `enabled` toggle that skips LM Studio and passes `prompt`
  through, silent migration of workflows saved by 1.x and 2.0-2.3, and an optional
  `api_token` for authenticated servers (config file or env; REST always,
  SDK generation needs lmstudio>=1.6).
- **In progress:** the CI `audit` job is red for CVE-2026-137940 in Pillow
  13.0.0 (the node never uses the affected ImageMath). Raise the floor when
  13.1.0 is out, due 2027-01-02.
- **Known gaps:** after LM Studio's own reasoning split,
  `extract_reasoning_auto` is not told that the thinking is already out, so an
  answer starting with `<reason>` loses that field and `fox</think>` counts as
  thinking (comfyui-ea-llm solves this with `already_split`); `</think:`
  repeated thousands of times takes quadratic time in the `_THINK` pattern;
  uploaded image/file handles cannot be deleted through the
  SDK (`FileHandle` has no delete in 1.5.0 - LM Studio retains uploads until
  its own cleanup); tool/function calling (`.act()`), GBNF grammars and
  load-time `seed` are supported by the SDK and not exposed; the SDK's load
  config has no `ttl` field in 1.5.0. LM Studio's REST `/api/v1/models` now
  reports a per-model reasoning on/off capability, but SDK 1.5.0 (latest on
  PyPI as of 2026-10-23) has no prediction key for it, and MCP servers are
  reachable only through LM Studio's REST chat API, not the SDK - neither is
  exposed. There is no automated frontend test -
  `web/ea_lmstudio.js` is verified by hand in a browser, though the
  JS/Python `CUSTOM_MODEL_OPTION` sync and route paths ARE unit-tested.
  Vision generation is exercised end-to-end only by hand against a real VLM;
  the suite covers `_prepare_images` (in-memory JPEG bytes uploaded)
  but stops at the SDK boundary.
- **Recheck when a new `lmstudio` SDK ships** (`pip index versions lmstudio`;
  last checked 2026-12-24, newest 1.5.0,
  prerelease 1.6.0b1). The dependency is capped `<2`: a
  2.x release needs a live run before the cap moves, because the node relies
  on stream cancel, `reasoning_type` fragments and the progress callback.
  Also check: (1) a reasoning on/off key in
  `LlmPredictionConfigDict` - if present, expose it as a widget; (2) MCP or
  integrations support in the SDK; (3) whether `to_builtins(order=
  "deterministic")` in `lmstudio/schemas.py` still sorts schema keys - if
  not, `reorder_json_to_schema` becomes a harmless no-op and the "generates
  alphabetically" tooltip/README note should go. Moving generation to LM
  Studio's REST API would get (1) and (2) today, but loses the SDK's typed
  reasoning fragments, cancel, applied-config check and unload helpers -
  rejected 2026-10-23 for that reason.
- **Deep docs:** user-facing behaviour lives in `README.md`; nothing is
  duplicated here.

## Build / test / run

```bash
pip install -r requirements-dev.txt   # pulls requirements.txt too
pyflakes .                             # undefined names / duplicate imports
pytest -q                              # whole suite; no LM Studio needed
```

The suite is dependency-light by design. `tests/conftest.py` stubs `lmstudio`
and `comfy.model_management` **only when they are genuinely missing**, so a real
install is never shadowed, and registers the repo root as a synthetic package so
`LMStudio.py` (which uses relative imports) is importable without the checkout
having to be named `EA_LMStudio`.

CI runs both commands on Python 3.11 and 3.13 (`.github/workflows/test.yml`).
The same workflow has an `audit` job (pip-audit on the resolved versions and on
each `>=` floor pinned exactly), and a weekly schedule that runs only that job:
a Monday failure with no new commits means a new advisory against a floor.
Raise the floor in both `requirements.txt` and `pyproject.toml`, and check the
fixed version's `requires_python` first (Pillow 13 is why 3.10 was dropped).
The `pyflakes` step is not decoration: 2.1.0 development deleted
`from tempfile import NamedTemporaryFile` while leaving the call in place, and
the whole suite stayed green because nothing reached the image-upload path.
An undefined name only raises on the branch that uses it — tests alone cannot
be relied on to find that class.

To exercise the node for real, point a scratch script at a running LM Studio and
stub `comfy.model_management` / `comfy.utils` — the node only needs
`unload_all_models`, `soft_empty_cache`, `processing_interrupted`,
`throw_exception_if_processing_interrupted`, `InterruptProcessingException` and
`ProgressBar`.

## Layout

| File | Responsibility |
|------|----------------|
| `LMStudio.py` | The node: INPUT_TYPES, streaming, diagnostics, reasoning split |
| `lms_params.py` | Pure widget-string → SDK-value helpers (stop strings, schema, fences) |
| `lms_reasoning.py` | Reasoning formats and the auto/custom split |
| `lms_image.py` | ComfyUI IMAGE tensor → JPEG-safe PIL |
| `lms_unload.py` | Match loaded instances, unload, wait for LM Studio to confirm |
| `model_fetcher.py` | `/v1/models` discovery, validation, cache |
| `lms_config/` | `default_config.json` + gitignored `user_config.json` |
| `web/ea_lmstudio.js` | Refresh toggle, in-node preview, 1.x workflow migration |
| `example_workflows/` | Shipped examples, loadable by drag-and-drop |

Everything except `LMStudio.py` is deliberately free of the `lmstudio` SDK and
`comfy` imports so it stays unit-testable.

## Things that will bite you

**The SDK silently discards unknown prediction-config keys.** `LlmPredictionConfig`
is built with msgspec and drops anything not in `LlmPredictionConfigDict` rather
than raising, so a wrong or wished-for key becomes a no-op that looks like it
worked. v1.x shipped `presencePenalty` and `enableThinking` this way for
releases. Before adding a parameter, check it exists in `LlmPredictionConfigDict`
in the installed SDK, then confirm it round-trips in
`PredictionResult.prediction_config`. `generate()` performs that diff on every
run and warns — do not remove it.

**LM Studio has no presence penalty, no frequency penalty, no inference-time
seed, and no thinking on/off flag.** `seed` exists only in the *load* config.
The `seed` widget is a ComfyUI cache-buster and nothing more.

**Removing or reordering a widget corrupts saved workflows.** ComfyUI serialises
`widgets_values` positionally, so a removal or a regroup shifts every later
value. The migration in `web/ea_lmstudio.js` keys the old array by the v1.5.x
widget-name order (two variants, with and without the `control_after_generate`
widget ComfyUI inserts after an INT named `seed`) and writes values onto current
widgets **by name**, which is why v2.0.0 could both drop two widgets and regroup
the rest. Any future removal or reorder needs the same treatment, and the legacy
order table must be kept.

**`prompt` must stay the first STRING input (2.4.0).** A bypassed node feeds
each output from an input: same slot index if the type fits, else the first
input of the target's type (frontend `_getBypassSlotIndex`, checked in 1.57).
Socket-only inputs (the four IMAGEs) sit at slots 0-3 ahead of every widget
input, so `response` reaches a STRING target such as CLIP Text Encode through
the first STRING input - which was `system_message` before 2.4.0. A `*`
target (Preview Any) resolves to slot 0 = `image1` and gets nothing; that
cannot be fixed from here, hence the `enabled` toggle. 2.4.0 also had to
reorder widgets, so `migratePromptFirst` remaps saves lacking the
`ea_prompt_first` property by name from the `V2_ORDER` table. Keep that table.
Saved `inputs` arrays in the old order are re-sorted by the frontend on load
(verified in a browser), so old workflows bypass correctly too. `enabled` is
optional, not required, so old API-format prompts still validate.

**The main model dropdown must never contain the "Custom" sentinel (2.2.0).**
Users step or randomise it with `control_after_generate`, and landing on the
sentinel produced an empty run. A non-empty `custom_model_name` overrides the
dropdown instead; the draft dropdown keeps the sentinel because there it means
"off". `VALIDATE_INPUTS(model_selection)` skips ComfyUI's value-in-list check so
pre-2.2.0 saves (and API-format prompts) holding the sentinel still validate.
`migrateCustomOverride` in the frontend runs once per node lacking the
`ea_custom_overrides_dropdown` property: it clears custom text that sat beside a
real selection (it was ignored before and would now win) and moves a saved
sentinel to the first real model. It is silent on purpose - no toast.

**A stored node size is restored verbatim and is not re-checked against the
widgets.** Adding a widget therefore leaves every previously saved workflow too
short, and the overflow draws outside the node frame. `growToFitWidgets` in the
frontend extension grows (never shrinks) the node on configure and after
execution. Note that a stock ComfyUI `Note` node's textarea overhangs its own
frame by ~13 units at any size — that is upstream behaviour, not a symptom of
this, so don't chase it.

**A streamed prediction must be drained, not broken out of.** Breaking the `for`
loop closes the generator and `stream.result()` then raises `GeneratorExit`.
Call `stream.cancel()` and keep iterating; it ends promptly with
`stop_reason == "userStopped"`.

**Every `LlmPredictionStats` field except `stop_reason` is Optional.** Formatting
one with `:.2f` without a None check raised `TypeError` *after* a successful
generation, which the outer handler then reported as a failure — throwing away
text the model had already produced.

**LM Studio frees VRAM asynchronously, and a model answers to two names.**
`handle.unload()` returns as soon as the request is *accepted*, so a node that
returns immediately hands the next node a VRAM figure that is still shrinking —
which defeats the point of the `unload_llm` toggle. `lms_unload` polls
`client.llm.list_loaded()` until the model is gone. That listing is also the
only safe way to find the model: it is loaded under both a serving identifier
(`lms load --identifier`) and a model key (`publisher/repo`), and resolving
either through `client.llm.model(id)` would JIT-load a model purely in order to
unload it. Note that an identifier stops resolving once unloaded, so a workflow
pinned to one cannot JIT-load on its next run — the node warns about this.

**An SDK handle has only `.identifier`, and names are ambiguous.** Measured
2026-12-24 with SDK 1.5.0: there is no `model_key`, `path` or `info` attribute,
only `get_info()`. Up to 2.4.3 the code read those attributes and its test fakes
supplied them, so the suite was green while the feature never worked. Keep the
fakes shaped like the real handle. LM Studio also matches a name against model
keys, oldest instance first: with `prompt-gen` (alias) and `qwen3-4b` both
loaded from one model, unloading `qwen3-4b` frees `prompt-gen`. REST
`/api/v1/models/unload` does the same and instance references are refused, so
there is no exact unload; `unload_llm_instances` asks again when it sees a
bystander vanish. `get_info()` by key describes the oldest instance too.

**The startup model fetch is a daemon thread, so `INPUT_TYPES` races it.**
`/object_info` is what fills both model dropdowns, and it is served whenever the
browser asks — in principle before the fetch returns, which would render an
empty dropdown against a perfectly healthy LM Studio. Measured 2026-08-24
against a live local server with 14 models: the fetch takes **~5 ms**, while
ComfyUI still has the rest of its custom nodes to load and a server to start, so
the thread always wins. Do not add a join to "fix" this without measuring first
— a join at import time would reinstate exactly the startup stall the thread
removed. If LM Studio is genuinely slow or unreachable the dropdown is empty
*correctly*, and the `/ea_lmstudio/models` status route tells the frontend why.

**A stream failure is not the same as a pre-flight failure, and both need
hints.** `_error_hints` is called from two places: the outer `except` (errors
raised before or around generation) and the `stream_error` branch (the stream
died mid-flight). It also takes `has_images`, because LM Studio's most common
vision failure does not always mention images — sending a picture to a text-only
model can surface as `No engine protocol runtime is registered for '<id>'`,
which reads like an internal fault. Both spellings are covered; the observed
alternative is `image input is not supported ... you may need to provide the
mmproj`.

**The SDK sorts the JSON schema's keys, so the model writes fields
alphabetically.** Every outbound message goes through msgspec
`to_builtins(order="deterministic")` (`lmstudio/schemas.py`), which sorts all
dict keys, `properties` included. Measured 2026-10-23: the same schema over
LM Studio's REST `/v1/chat/completions` keeps schema order, over the SDK it
comes back sorted. `reorder_json_to_schema` restores schema order after the
reasoning split; it cannot change the order the model *decided* fields in.

**An id ending `@?` is a companion file, not a broken model.** LM Studio
lists an MTP/draft head beside its main model with quantization `?` (arch
e.g. `gemma4-assistant`); `/api/v1/models` omits it entirely. It fails
`validate_model_identifier` and is reported as normal, not as a problem.

**The reasoning split runs even after LM Studio's own parser fired.** That
parser splits off one block, so harmony markers and further blocks can stay in
the "answer" fragments. The format list is shared with comfyui-ea-llm
(`split_thinking`): a new format belongs in both. Tags that are ordinary words
(`<reason>`, `<reasoning>`, `<thought>`) count only at the very start of the
output, and not at all once other thinking was found, or XML answers lose
fields. Keep the looping-model speed test: models do get stuck repeating one
tag until max_tokens, and a careless regex then hangs ComfyUI. Also,
`result.content` includes the raw delimiter tags; the fragments do not.

**`{"type": "json"}` without a schema does not constrain decoding.** Models
routinely answer with a ```` ```json ```` fence. Only `jsonSchema` constrains the
sampler.

## Conventions

- Registry publishing is driven by the `version` in `pyproject.toml`; the
  workflow compares it against `HEAD^` and skips when unchanged. Bump it in the
  same commit as any change worth shipping. **Check the Registry actually
  received it** — `https://api.comfy.org/nodes/EA_LMStudio` reports
  `latest_version`. A green "Publish to Comfy registry" run does not mean a
  publish happened: the version check is a separate step and a skip looks
  identical to a success from the runs list. That is not hypothetical — the
  guard's `sed 's/.*"//'` was greedy, parsed every version to an empty string,
  and silently skipped **every** publish from 2.0.0 through 2.1.0, leaving the
  Registry on 1.5.0 for the whole 2.x line — 2.0.0 and 2.0.1 do not exist there
  at all. It now fails loudly instead of parsing to nothing.
- A just-published version lands as `NodeVersionStatusPending` and is **not**
  `latest_version` until the Registry's own review marks it Active. So check
  `/nodes/EA_LMStudio/versions` (the full list) rather than `latest_version`
  right after a publish, or a correct publish looks like a failed one.
- To publish a version the push path missed, run the workflow manually
  (`gh workflow run "Publish to Comfy registry" --ref main`). A
  `workflow_dispatch` run publishes unconditionally, because in that situation
  `HEAD^` already carries the same version and the change check can never pass.
- `lms_config/user_config.json` and `worklogs/` are gitignored. Never commit
  either, and never put a server address or token in a tracked file.
- Keep the `CUSTOM_MODEL_OPTION` literal in `web/ea_lmstudio.js` in sync with
  `model_fetcher.py`, which is the source of truth.
