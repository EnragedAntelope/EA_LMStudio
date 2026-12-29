"""
Reasoning / thinking extraction for EA_LMStudio.

Pure text-processing helpers with no heavy dependencies (only ``re`` and
``typing``). Kept in a standalone module — separate from ``LMStudio.py``, which
imports the lmstudio SDK and ComfyUI and starts a background model fetch at
import time — so this logic stays importable and unit-testable on its own.
"""
import re
from typing import List, Optional, Tuple

# Separator between several thinking blocks in the reasoning output.
_JOINER = "\n---\n"

# Seed, MiniMax, K2 and Hunyuan put a prefix or suffix on the usual tag name.
# The suffix stops at "<", or a model repeating "</think:" takes quadratic time.
_THINK = r"(?:seed:|mm:|ifm\|)?think(?:ing|_fast|_faster)?(?::[^\s<>]+)?"


def _format(opening: str, closing: str, start_only: bool = False):
    """Compile one format: (start_only, open, close, whole block)."""
    def rx(pattern):
        return re.compile(pattern, re.IGNORECASE | re.DOTALL)

    block = f"(?:{opening})(.*?)(?:{closing})"
    return start_only, rx(opening), rx(closing), rx(rf"\A{block}" if start_only else block)


# Shared with comfyui-ea-llm (split_thinking), whose list follows the reasoning
# parsers of vLLM and llama.cpp; look there first when a new model leaks.
_FORMATS = [
    _format(rf"<{_THINK}>", rf"</{_THINK}>"),  # DeepSeek, Qwen, GLM, Nemotron and most others
    _format(r"\[THINK\]", r"\[/THINK\]"),  # Mistral
    _format(r"<\|channel>(?:thought\b)?", r"<channel\|>"),  # Gemma 4
    _format(r"<\|START_THINKING\|>", r"<\|END_THINKING\|>"),  # Cohere
    _format(r"<\|begin_of_thought\|>", r"<\|end_of_thought\|>"),  # OpenThinker, Sky-T1
    _format("\u25c1think\u25b7", "\u25c1/think\u25b7"),  # Kimi VL
    _format(r"<\|open\|>\s*think\s*<\|sep\|>", r"<\|close\|>\s*think\s*<\|sep\|>"),  # Kimi K3
    _format(r"<\|channel\|>(?:analysis|commentary)<\|message\|>", r"<\|end\|>"),  # gpt-oss, headers lost
    # Apriel. Its opening line is ordinary English, so only the end marker counts.
    _format(r"(?!)", r"\[BEGIN FINAL RESPONSE\]"),
    # Ordinary words, which an XML answer may use too: these count only at the very start.
    _format(r"<(?:thought|reasoning|reason)>", r"</(?:thought|reasoning|reason)>", start_only=True),
]

# IBM Granite. Both sentences are required: the first alone is ordinary English.
_GRANITE_RE = re.compile(
    r"Here(?:'s| is) my thought process:(.*?)Here(?:'s| is) my response:(.*)", re.DOTALL
)
# gpt-oss "harmony" writes <|channel|>analysis<|message|>..., Muse writes
# to=self<|message|>.... LM Studio usually parses harmony itself, but partial
# leaks are common: a final block with its markers attached, or a missing <|end|>.
_MESSAGE_RE = re.compile(
    r"(?:<\|channel\|>\s*(\w+)\b[^<]*(?:<\|constrain\|>[^<]*)?|\b(to=\w+)\s*)?<\|message\|>(.*?)"
    r"(?=<\|(?:end|eom|eot|return|call|start|channel)\|>|\bto=\w+\s*<\|message\|>|\Z)",
    re.DOTALL,
)
_ANSWER_CHANNELS = {"final", "to=user", "to=commentary", ""}
# Harmony with its special tokens stripped: "analysisUser wants...assistantfinalAnswer".
_STRIPPED_HARMONY_RE = re.compile(r"analysis(.*?)assistantfinal(.*)", re.DOTALL)
_END_TOKEN_RE = re.compile(
    r"(?:<\|(?:end|eom|eot|eot_id|return|call|im_end|endoftext)\|>|<turn\|>|<eos>)\s*\Z"
)
# Markers left around the answer once the thinking is out. None occur in prose.
_MARKER_RE = re.compile(
    r"<\|start\|>(?:assistant|user|system|tool)?"
    r"|<\|channel\|>(?:analysis|commentary|final)?"
    r"|<\|(?:message|end|return|constrain)\|>"
    r"|<\|(?:START_RESPONSE|END_RESPONSE|begin_of_box|end_of_box|begin_of_solution|end_of_solution)\|>"
    r"|<\|(?:open|close)\|>\s*(?:response|message)\s*<\|sep\|>"
    r"|\[END FINAL RESPONSE\]"
)
_WRAPPED_ANSWER_RE = re.compile(r"<(answer|response)>(.*?)(?:</\1>)?", re.DOTALL)  # Hunyuan, Ernie

# Plain-text headings that some models (often community finetunes/merges) emit when
# they "think" without wrapping it in tags. We only use these to DETECT likely leaked
# thinking for a better troubleshooting hint -- we never strip them from the response.
LEAKED_THINKING_MARKERS = (
    "thinking process",
    "thought process",
    "reasoning process",
    "let me think",
    "let's think",
    "step 1:",
    "step 1.",
)


def looks_like_leaked_thinking(text: str) -> bool:
    """Heuristically detect tagless reasoning that leaked into the response.

    Checks only the start of the response (first ~200 chars) so that a marker
    appearing mid-answer in a legitimate reply doesn't trigger a false positive.
    Detection only -- callers must not strip anything based on this.
    """
    if not text:
        return False
    head = text[:200].lower()
    return any(marker in head for marker in LEAKED_THINKING_MARKERS)


def _strip_end_tokens(text: str) -> str:
    """Drop leaked end-of-turn tokens from the end, without copying the text per token."""
    end = len(text)
    while token := _END_TOKEN_RE.search(text, max(0, end - 20), end):
        end = token.start()
    return text[:end].strip()


def _split_messages(text: str) -> Optional[Tuple[str, List[str], str]]:
    """Split formats that label whole messages. Returns (answer, thoughts, pattern) or None."""
    if messages := list(_MESSAGE_RE.finditer(text)):
        answer = []
        thoughts = [_MARKER_RE.sub("", text[:messages[0].start()])]
        for m in messages:
            channel = m.group(1) or m.group(2) or ""
            (answer if channel in _ANSWER_CHANNELS else thoughts).append(m.group(3))
        return "".join(answer).strip(), thoughts, "<|channel|> (GPT-OSS harmony)"
    if m := _STRIPPED_HARMONY_RE.fullmatch(text):
        return m.group(2).strip(), [m.group(1)], "analysis...assistantfinal (stripped special tokens)"
    if m := _GRANITE_RE.fullmatch(text):
        return m.group(2).strip(), [m.group(1)], "Here is my thought process: (Granite)"
    return None


def extract_reasoning_auto(text: str, already_split: bool = False) -> Tuple[str, str, Optional[str]]:
    """
    Auto-detect and extract reasoning in any of the known formats.

    Args:
        text: Full response text
        already_split: LM Studio took the thinking out itself, so only leftovers can be in the text

    Returns:
        Tuple of (response_without_reasoning, reasoning_content, detected_pattern)
        detected_pattern is None if no pattern matched. The response is empty
        when the model never got past thinking.
    """
    body = _strip_end_tokens(text)
    thoughts: List[str] = []
    detected: Optional[str] = None
    if messages := _split_messages(body):
        body, thoughts, detected = messages

    for start_only, opening, closing, block in _FORMATS:
        if start_only and (already_split or detected):
            continue  # the thinking is out already, so these tags are the answer's own
        if closers := list(closing.finditer(body)):
            # Search only up to the last closing tag: every opening tag after it
            # would scan to the end of the text for nothing.
            last = closers[-1].end()
            head, tail = body[:last], body[last:]
            if blocks := block.findall(head):
                detected = detected or opening.search(head).group()
                thoughts += blocks
                body = (block.sub("", head) + tail).strip()
            # Closing tags on their own: the chat template had already opened the
            # block, or the model nested or repeated its tags. One after an
            # opening tag that is still there belongs to the answer.
            still_open = opening.search(body)
            closers = list(closing.finditer(body, 0, still_open.start() if still_open else len(body)))
        if closers:
            tag = closers[0].group()
            stop = len(body)
            while closers and not body[closers[-1].end():stop].strip():
                stop = closers.pop().start()  # repeated after the answer, so it means nothing
            # Everything before the last one left is thinking.
            cut = closers[-1].end() if closers else 0 if already_split or detected else stop
            thoughts += closing.split(body[:cut])
            body = body[cut:stop].strip()
            label = "missing open tag" if body else "missing open tag, response truncated"
            detected = detected or f"{tag} ({label})"

        # Never closed: the model ran out of tokens mid-thought. Passing it on
        # would hand raw thinking to the next node as the answer.
        if (start := opening.match(body)) and not closing.search(body, start.end()):
            thoughts.append(body[start.end():])
            body = ""
            detected = detected or f"{start.group()} (no close tag, response truncated)"

    body = _MARKER_RE.sub("", body).strip()
    if detected and (wrapped := _WRAPPED_ANSWER_RE.fullmatch(body)):
        body = wrapped.group(2).strip()
    # Gemma 4 with its markers stripped leaves the bare channel name behind.
    body = body.removeprefix("thought\n").strip()
    thoughts = [t.strip().removeprefix("thought\n").strip() for t in thoughts]
    if detected is None and body == text.strip():
        return text, "", None  # untouched, outer whitespace included
    return body, _JOINER.join(t for t in thoughts if t), detected


def extract_reasoning_custom(text: str, open_tag: str, close_tag: str) -> Tuple[str, str]:
    """
    Extract reasoning using custom tags.

    Args:
        text: Full response text
        open_tag: Opening tag
        close_tag: Closing tag

    Returns:
        Tuple of (response_without_reasoning, reasoning_content)
    """
    if not open_tag:
        return text, ""
    if open_tag not in text:
        # Chat templates that prefill the opening tag leave only the closing one.
        reasoning, sep, answer = text.partition(close_tag) if close_tag else (text, "", "")
        return (answer.strip(), reasoning.strip()) if sep else (text, "")

    reasoning_parts = []
    response_text = text

    # Extract all reasoning blocks
    while open_tag in response_text:
        start_idx = response_text.find(open_tag)
        end_idx = response_text.find(close_tag, start_idx + len(open_tag))

        if end_idx == -1:
            # No closing tag - take rest as reasoning
            reasoning_parts.append(response_text[start_idx + len(open_tag):])
            response_text = response_text[:start_idx]
            break

        # Extract reasoning content
        reasoning_content = response_text[start_idx + len(open_tag):end_idx]
        reasoning_parts.append(reasoning_content)

        # Remove from response
        response_text = response_text[:start_idx] + response_text[end_idx + len(close_tag):]

    return response_text.strip(), _JOINER.join(reasoning_parts).strip()
