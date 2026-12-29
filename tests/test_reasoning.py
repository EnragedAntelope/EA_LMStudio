"""Tests for lms_reasoning: reasoning/thinking extraction."""
import time

import pytest

from lms_reasoning import (
    extract_reasoning_auto,
    extract_reasoning_custom,
    looks_like_leaked_thinking,
)


# --- Standard tag-based extraction --------------------------------------

def test_think_tag_basic():
    resp, reasoning, pattern = extract_reasoning_auto("<think>pondering</think>answer")
    assert resp == "answer"
    assert reasoning == "pondering"
    assert pattern == "<think>"


def test_multiple_think_blocks_joined():
    resp, reasoning, pattern = extract_reasoning_auto("<think>a</think>X<think>b</think>Y")
    assert resp == "XY"
    assert reasoning == "a\n---\nb"
    assert pattern == "<think>"


def test_thinking_variant():
    resp, reasoning, pattern = extract_reasoning_auto("<thinking>t</thinking>ans")
    assert (resp, reasoning, pattern) == ("ans", "t", "<thinking>")


def test_reasoning_variant():
    resp, reasoning, pattern = extract_reasoning_auto("<reasoning>r</reasoning>done")
    assert (resp, reasoning, pattern) == ("done", "r", "<reasoning>")


def test_reason_variant():
    resp, reasoning, pattern = extract_reasoning_auto("<reason>r</reason>done")
    assert (resp, reasoning, pattern) == ("done", "r", "<reason>")


def test_no_reasoning_passthrough():
    resp, reasoning, pattern = extract_reasoning_auto("just a plain answer")
    assert resp == "just a plain answer"
    assert reasoning == ""
    assert pattern is None


# --- Missing-open-tag fallbacks -----------------------------------------

def test_missing_open_tag_with_answer():
    resp, reasoning, pattern = extract_reasoning_auto("leaked reasoning</think>the answer")
    assert resp == "the answer"
    assert reasoning == "leaked reasoning"
    assert pattern == "</think> (missing open tag)"


def test_missing_open_tag_truncated_response():
    resp, reasoning, pattern = extract_reasoning_auto("all thinking no answer</think>")
    assert resp == ""
    assert reasoning == "all thinking no answer"
    assert pattern == "</think> (missing open tag, response truncated)"


# --- GPT-OSS harmony format ---------------------------------------------

def test_harmony_full():
    text = (
        "<|channel|>analysis<|message|>thinking<|end|>"
        "<|channel|>final<|message|>answer<|return|>"
    )
    resp, reasoning, pattern = extract_reasoning_auto(text)
    assert resp == "answer"
    assert reasoning == "thinking"
    assert pattern == "<|channel|> (GPT-OSS harmony)"


def test_harmony_analysis_only():
    resp, reasoning, pattern = extract_reasoning_auto(
        "<|channel|>analysis<|message|>thinking only"
    )
    assert reasoning == "thinking only"
    assert pattern == "<|channel|> (GPT-OSS harmony)"


def test_harmony_stray_terminator():
    resp, reasoning, pattern = extract_reasoning_auto("some reasoning<|end|>the answer")
    assert resp == "the answer"
    assert reasoning == "some reasoning"
    assert pattern == "<|end|> (missing open tag)"


def test_harmony_stripped_special_tokens():
    resp, reasoning, pattern = extract_reasoning_auto(
        "analysisUser wants a cat.assistantfinalHere is a cat."
    )
    assert resp == "Here is a cat."
    assert reasoning == "User wants a cat."
    assert pattern == "analysis...assistantfinal (stripped special tokens)"


# --- Custom tag extraction ----------------------------------------------

def test_custom_tags_basic():
    resp, reasoning = extract_reasoning_custom("<x>r</x>ans", "<x>", "</x>")
    assert resp == "ans"
    assert reasoning == "r"


def test_custom_tags_no_open_tag():
    resp, reasoning = extract_reasoning_custom("plain", "<x>", "</x>")
    assert resp == "plain"
    assert reasoning == ""


def test_custom_tags_prefilled_open_tag():
    """Templates that prefill the opening tag leave only the closing one."""
    assert extract_reasoning_custom("r</x>ans", "<x>", "</x>") == ("ans", "r")
    assert extract_reasoning_custom("plain", "<x>", "") == ("plain", "")


def test_custom_tags_no_close_tag_takes_rest():
    resp, reasoning = extract_reasoning_custom("<x>rest of text", "<x>", "</x>")
    assert resp == ""
    assert reasoning == "rest of text"


# --- Leaked-thinking heuristic ------------------------------------------

def test_leaked_thinking_detected_at_head():
    assert looks_like_leaked_thinking("Thinking process: let's work this out")


def test_leaked_thinking_not_in_normal_answer():
    assert not looks_like_leaked_thinking("The answer is 42.")


def test_leaked_thinking_only_checks_head():
    # Marker appears well past the first 200 chars -> not flagged.
    text = ("x" * 300) + " let me think"
    assert not looks_like_leaked_thinking(text)


def test_leaked_thinking_empty():
    assert not looks_like_leaked_thinking("")


def test_plain_english_mentioning_response_is_not_split():
    """Regression guard: the missing-open-tag fallback must key off real
    closing tags only. An audit once claimed a " response" substring could
    split ordinary sentences - it cannot, and this pins that."""
    text = "I will provide a response now. The answer is 42."
    resp, reasoning, pattern = extract_reasoning_auto(text)
    assert resp == text
    assert reasoning == ""
    assert pattern is None


def test_unclosed_open_tag_is_reasoning_not_response():
    """Out of tokens mid-thought: no close tag, so nothing matched and the raw
    thinking went downstream as the answer (e.g. into CLIP Text Encode)."""
    resp, reasoning, pattern = extract_reasoning_auto("  <think>still thinking when tokens ran out")
    assert resp == ""
    assert reasoning == "still thinking when tokens ran out"
    assert pattern is not None and "no close tag" in pattern


def test_open_tag_mid_answer_without_close_is_left_alone():
    text = "Use the <think> tag to mark reasoning."
    assert extract_reasoning_auto(text) == (text, "", None)


# --- Formats shared with comfyui-ea-llm ---------------------------------

HARMONY = "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant<|channel|>final<|message|>fox"


@pytest.mark.parametrize("text", [
    "<think>hmm</think>fox", "hmm</think>\n\nfox", "<THINK>hmm</THINK>fox", "<thought>hmm</thought>fox",
    "<seed:think>hmm</seed:think>fox", "<mm:think>hmm</mm:think>fox", "<ifm|think_fast>hmm</ifm|think_fast>fox",
    "<think:x1>hmm</think:x1>fox", "[THINK]hmm[/THINK]fox", "hmm[/THINK]fox", "hmm</reasoning>fox",
    "<|channel>thought\nhmm<channel|>fox<turn|>", "thought\nhmm<channel|>fox",
    "<|START_THINKING|>hmm<|END_THINKING|><|START_RESPONSE|>fox<|END_RESPONSE|>",
    "<|begin_of_thought|>hmm<|end_of_thought|>\n<|begin_of_solution|>fox<|end_of_solution|>",
    "\u25c1think\u25b7hmm\u25c1/think\u25b7fox",
    "<|open|>think<|sep|>hmm<|close|>think<|sep|><|open|>response<|sep|>fox<|close|>response<|sep|>",
    "hmm\n[BEGIN FINAL RESPONSE]\nfox\n[END FINAL RESPONSE]",
    "<think>\nhmm\n</think>\n<answer>\nfox\n</answer>", "<think>hmm</think><response>fox</response>",
    "<think>hmm</think><|begin_of_box|>fox<|end_of_box|>",
    "Here's my thought process: hmm Here is my response: fox",
    HARMONY, HARMONY + "<|return|>", "<|start|>assistant" + HARMONY, HARMONY.replace("<|end|>", ""),
    "hmm<|end|><|start|>assistant<|channel|>final<|message|>fox", "hmm<|end|>fox<|return|>",
    "to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>fox<|eot|>",
    # Closing tags the model repeated.
    "<think>hmm</think>\n</think>\nfox", "hmm</think></think>fox", "hmm</think>fox</think>",
    "<think>hmm</think>fox</think>", "<think>hmm</think>fox<|im_end|>\n",
])
def test_every_known_thinking_format_is_split(text):
    response, reasoning, pattern = extract_reasoning_auto(text)
    assert (response, reasoning) == ("fox", "hmm")
    assert pattern


def test_nested_blocks_do_not_leak():
    response, reasoning, _ = extract_reasoning_auto("<think>a<think>b</think>c</think>fox")
    assert response == "fox"
    assert "c" in reasoning


@pytest.mark.parametrize("text, expected", [
    ("<think>hmm</think>fox</think></think>", ("fox", "hmm", "<think>")),
    ("hmm</think>fox</think></think>", ("fox", "hmm", "</think> (missing open tag)")),
    ("hmm</think>more</think>fox", ("fox", "hmm\n---\nmore", "</think> (missing open tag)")),
    ("hmm</think></think>", ("", "hmm", "</think> (missing open tag, response truncated)")),
])
def test_only_text_after_the_last_real_closing_tag_is_the_answer(text, expected):
    assert extract_reasoning_auto(text) == expected


@pytest.mark.parametrize("text", [
    "a red fox", "  spaced out \n", '{"reason": "it is a fox"}', "A final analysis of the fox",
    "<answer>fox</answer>", "<item><reason>red</reason></item>", "Here is my response: a fox",
    "Here are my reasoning steps: first, a fox", "Here's my thought process: a fox is red",
    "<response><thought>x</thought></response>", "Write to=self in the header", "1 < 2 and [THINK] big",
])
def test_ordinary_answers_are_left_alone(text):
    assert extract_reasoning_auto(text) == (text, "", None)


@pytest.mark.parametrize("thinking, pattern", [
    ("<think>hmm</think>", "<think>"), ("<reasoning>hmm</reasoning>", "<reasoning>"),
    ("hmm</reasoning>", "</reasoning> (missing open tag)"),
])
def test_xml_answer_after_thinking_keeps_its_own_tags(thinking, pattern):
    answer = "<reason>red</reason><score>5</score>"
    assert extract_reasoning_auto(thinking + answer) == (answer, "hmm", pattern)


@pytest.mark.parametrize("text", [
    "<think>hmm", "[THINK]hmm", "<|channel>thought\nhmm", "<|channel|>analysis<|message|>hmm", "<reasoning>hmm",
    "to=self<|message|>hmm", "hmm</think>",
])
def test_cut_off_thoughts_are_never_the_answer(text):
    assert extract_reasoning_auto(text)[:2] == ("", "hmm")


N = 100_000  # about max_tokens' upper limit


@pytest.mark.parametrize("text", [
    "<think>a</think>" + "<think>" * N, "[THINK]a[/THINK]b" + "[THINK]" * N, "<think>" * N, "x" + "</think>" * N,
    "<|end|>" * N + "x", "x" + "<|end|>" * N, "to=self " * N, "<|message|>" * N, "<|channel|>" * N,
    "<|message|><|channel|>" + "a" * N, "[/THINK]" + " " * N + "x", "</think:" * N, "a</think>" + "<think:" * N,
], ids=range(13))
def test_a_model_stuck_in_a_loop_cannot_hang_comfyui(text):
    started = time.monotonic()
    extract_reasoning_auto(text)
    assert time.monotonic() - started < 3
