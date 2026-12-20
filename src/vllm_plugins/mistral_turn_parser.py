"""vLLM reasoning parser for Ministral 3 Reasoning: vLLM's own mistral parser, with the
prompt scan limited to the current turn.

The problem (vLLM 0.31; still on vLLM main in 2026-12): Mistral's reasoning system prompt
(SYSTEM_PROMPT.txt, appended to every study prompt) contains an example
"[THINK]...[/THINK]", which the tokenizer turns into the real think tokens. When a
streamed reply starts, vLLM scans the prompt backwards for the newest think token to see
whether the model is already thinking. The mistral parser sets no turn boundary, so the
scan reaches the example's [/THINK], decides thinking has ended, and streams the whole
reply, thinking included, as answer text. The thinking budget has its own scan and still
works.

vLLM added turn_boundary_tokens for this bug (PR #54089) but set them only for
Qwen3/Nemotron. The boundaries here are the ones Mistral proposed for its parser (vLLM PR
#47775, closed unmerged): end of system prompt, end of tool results, end of sequence. The
scan stops at the [/SYSTEM_PROMPT] after the example. Nothing else changes: same think
tokens, same split, same forced [/THINK].

Load:  vllm serve ... --reasoning-parser-plugin /vllm_plugins/mistral_turn_parser.py \
                      --reasoning-parser mistral_turn
run_vllm_sweep.sh does this for *ministral*reasoning* models.
"""

import dataclasses

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.mistral import _THINK_START_SPECIAL, MistralParser, mistral_config
from vllm.reasoning import ReasoningParserManager

TURN_BOUNDARY_TOKENS = frozenset({"[/SYSTEM_PROMPT]", "[/TOOL_RESULTS]", "</s>"})


class MistralTurnParser(MistralParser):
    def __init__(self, tokenizer, tools=None, **kwargs):
        if "parser_engine_config" not in kwargs:
            # the reasoning encoding MistralParser.__init__ picks, plus the boundaries
            if _THINK_START_SPECIAL in tokenizer.get_vocab():
                encoding = "special_token"
            elif getattr(tokenizer, "supports_grammar", False):
                encoding = "text"
            else:
                encoding = "none"
            kwargs["parser_engine_config"] = dataclasses.replace(
                mistral_config(reasoning_encoding=encoding),
                turn_boundary_tokens=TURN_BOUNDARY_TOKENS,
            )
        super().__init__(tokenizer, tools, **kwargs)


MistralTurnReasoningParser, _ = make_adapters(MistralTurnParser)
ReasoningParserManager.register_module("mistral_turn", module=MistralTurnReasoningParser)
