# Copyright 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from ctypes import POINTER, byref, c_char_p, c_float, c_int32, c_void_p, cast, create_string_buffer, pointer, string_at

from ._ffi._api import GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH, _check, _str_list_to_c, load_library
from ._ffi._types import (
    GENIEX_SAMPLER_FIELDS,
    geniex_ChatTemplateGrammar,
    geniex_DecideInput,
    geniex_DecideOption,
    geniex_DecideOutput,
    geniex_DecideQuestion,
    geniex_GenerationConfig,
    geniex_GrammarTrigger,
    geniex_KvCacheLoadInput,
    geniex_KvCacheLoadOutput,
    geniex_KvCacheSaveInput,
    geniex_KvCacheSaveOutput,
    geniex_LlmApplyChatTemplateInput,
    geniex_LlmApplyChatTemplateOutput,
    geniex_LlmChatMessage,
    geniex_LlmForwardLogitsInput,
    geniex_LlmForwardLogitsOutput,
    geniex_LlmGenerateInput,
    geniex_LlmGenerateOutput,
    geniex_LlmModelInfo,
    geniex_SamplerConfig,
    geniex_token_callback,
    geniex_ToolCall,
    geniex_VlmApplyChatTemplateInput,
    geniex_VlmApplyChatTemplateOutput,
    geniex_VlmCapabilities,
    geniex_VlmChatMessage,
    geniex_VlmContent,
    geniex_VlmGenerateInput,
    geniex_VlmGenerateOutput,
)
from .chat_template import ChatTemplateGrammar, ChatTemplateOutput, GrammarTrigger
from .decision import DecideInput, DecideOutput
from .generation.output import GenerateOutput, ProfileData
from .generation.streamer import TextIteratorStreamer
from .tokenizer import ModelTokenizer


def _enc(s: str | None) -> bytes | None:
    return s.encode() if s else None


def _decode_utf8(p) -> str:
    # Lenient UTF-8 decode for C-string outputs. The SDK can hand back a buffer
    # whose tail is a partial multibyte sequence — e.g. when generation stops
    # at max_new_tokens mid-character — and a strict decode would raise.
    return string_at(p).decode('utf-8', errors='replace') if p else ''


def _tool_fields(msg: dict, keepalive: list) -> dict:
    """Extract the OpenAI tool-calling fields of one message as chat-message
    struct kwargs. Chat templates render a ``tool`` message only from the
    ``tool_calls`` of the assistant turn before it, so both halves must cross
    the FFI. Allocated arrays are appended to ``keepalive``, which the caller
    must hold until the SDK call returns."""
    calls = msg.get('tool_calls') or []
    fields = {
        'tool_call_id': _enc(msg.get('tool_call_id')),
        # `name` means the function on a tool response, but a participant label
        # on user/system turns — only the former belongs in tool_name.
        'tool_name': _enc(msg.get('name')) if msg.get('role') == 'tool' else None,
    }
    if not calls:
        return fields
    CallArray = geniex_ToolCall * len(calls)
    c_calls = CallArray(
        *[
            geniex_ToolCall(
                id=_enc(tc.get('id')),
                name=_enc(tc.get('function', {}).get('name')),
                arguments=_enc(tc.get('function', {}).get('arguments')),
            )
            for tc in calls
        ]
    )
    keepalive.append(c_calls)
    fields['tool_calls'] = c_calls
    fields['tool_call_count'] = len(calls)
    return fields


def _decode_optional_utf8(p) -> str | None:
    return string_at(p).decode('utf-8', errors='replace') if p else None


def _build_decide_input(value: DecideInput) -> tuple[geniex_DecideInput, list[object]]:
    """Build one caller-owned C decision request and its keepalive graph."""
    keepalive: list[object] = []
    c_questions = []
    for question in value.questions:
        OptionArray = geniex_DecideOption * len(question.options)
        options = OptionArray(
            *[
                geniex_DecideOption(
                    key=option.key.encode(),
                    key_is_bool=option.key_is_bool,
                    description=_enc(option.description),
                )
                for option in question.options
            ]
        )
        keepalive.append(options)
        c_questions.append(
            geniex_DecideQuestion(
                id=_enc(question.id),
                question_type=question.question_type.encode(),
                instructions=question.instructions.encode(),
                options=options,
                option_count=len(options),
            )
        )
    QuestionArray = geniex_DecideQuestion * len(c_questions)
    questions = QuestionArray(*c_questions)
    images, image_count = _str_list_to_c(value.image_paths)
    audios, audio_count = _str_list_to_c(value.audio_paths)
    keepalive.extend((questions, images, audios))
    return (
        geniex_DecideInput(
            state=value.state.encode(),
            questions=questions,
            question_count=len(questions),
            question_index=value.question_index,
            image_paths=images,
            image_count=image_count,
            audio_paths=audios,
            audio_count=audio_count,
        ),
        keepalive,
    )


def _run_decide(handle: c_void_p, value: DecideInput, function_name: str, allow_media: bool) -> DecideOutput:
    if not handle:
        raise ValueError('model is not initialized')
    if not value.questions or not 0 <= value.question_index < len(value.questions):
        raise ValueError('decision requires a valid question index')
    if not allow_media and (value.image_paths or value.audio_paths):
        raise ValueError('text decisions cannot include media')
    c_input, _keepalive = _build_decide_input(value)
    c_output = geniex_DecideOutput()
    lib = load_library()
    try:
        _check(getattr(lib, function_name)(handle, byref(c_input), byref(c_output)))
        count = int(c_output.option_count)
        logits = list(c_output.logits[:count]) if c_output.logits else []
        probabilities = list(c_output.probabilities[:count]) if c_output.probabilities else []
        return DecideOutput(
            logits=logits,
            probabilities=probabilities,
            input_tokens=int(c_output.input_tokens),
            temperature=float(c_output.temperature),
            decision_type=_decode_utf8(c_output.decision_type),
        )
    finally:
        if c_output.logits:
            lib.geniex_free(c_output.logits)
        if c_output.probabilities:
            lib.geniex_free(c_output.probabilities)
        if c_output.decision_type:
            lib.geniex_free(c_output.decision_type)


def _copy_chat_template_grammar(grammar: geniex_ChatTemplateGrammar) -> ChatTemplateGrammar:
    triggers = (
        tuple(
            GrammarTrigger(
                trigger_type=int(trigger.trigger_type),
                value=_decode_optional_utf8(trigger.value),
                token=int(trigger.token),
            )
            for trigger in grammar.triggers[: grammar.trigger_count]
        )
        if grammar.triggers
        else ()
    )
    preserved_tokens = (
        tuple(grammar.preserved_tokens[: grammar.preserved_token_count]) if grammar.preserved_tokens else ()
    )
    return ChatTemplateGrammar(
        grammar_type=int(grammar.grammar_type),
        grammar=_decode_optional_utf8(grammar.grammar),
        lazy=bool(grammar.lazy),
        generation_prompt=_decode_optional_utf8(grammar.generation_prompt),
        triggers=triggers,
        preserved_tokens=preserved_tokens,
    )


def _free_chat_template_grammar(lib, grammar: geniex_ChatTemplateGrammar) -> None:
    if grammar.grammar:
        lib.geniex_free(grammar.grammar)
    if grammar.generation_prompt:
        lib.geniex_free(grammar.generation_prompt)
    if grammar.triggers:
        for trigger in grammar.triggers[: grammar.trigger_count]:
            if trigger.value:
                lib.geniex_free(trigger.value)
        lib.geniex_free(cast(grammar.triggers, c_void_p))
    if grammar.preserved_tokens:
        lib.geniex_free(cast(grammar.preserved_tokens, c_void_p))


def _build_sampler(
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    min_p: float | None,
    repetition_penalty: float | None,
    presence_penalty: float | None,
    frequency_penalty: float | None,
    seed: int | None,
    grammar: str | None,
    chat_template_grammar: ChatTemplateGrammar | None = None,
) -> geniex_SamplerConfig:
    c_grammar = geniex_ChatTemplateGrammar()
    keepalive = []
    if chat_template_grammar and chat_template_grammar.grammar_type != 0:
        c_grammar.grammar_type = chat_template_grammar.grammar_type
        c_grammar.lazy = chat_template_grammar.lazy
        for field, value in (
            ('grammar', chat_template_grammar.grammar),
            ('generation_prompt', chat_template_grammar.generation_prompt),
        ):
            if value is not None:
                buffer = create_string_buffer(value.encode())
                keepalive.append(buffer)
                setattr(c_grammar, field, cast(buffer, c_void_p))
        if chat_template_grammar.triggers:
            trigger_array = (geniex_GrammarTrigger * len(chat_template_grammar.triggers))()
            for index, trigger in enumerate(chat_template_grammar.triggers):
                trigger_array[index].trigger_type = trigger.trigger_type
                trigger_array[index].token = trigger.token
                if trigger.value is not None:
                    value_buffer = create_string_buffer(trigger.value.encode())
                    keepalive.append(value_buffer)
                    trigger_array[index].value = cast(value_buffer, c_void_p)
            c_grammar.triggers = trigger_array
            c_grammar.trigger_count = len(chat_template_grammar.triggers)
            keepalive.append(trigger_array)
        if chat_template_grammar.preserved_tokens:
            preserved_array = (c_int32 * len(chat_template_grammar.preserved_tokens))(
                *chat_template_grammar.preserved_tokens
            )
            c_grammar.preserved_tokens = cast(preserved_array, POINTER(c_int32))
            c_grammar.preserved_token_count = len(chat_template_grammar.preserved_tokens)
            keepalive.append(preserved_array)

    values = {
        'temperature': temperature,
        'top_p': top_p,
        'top_k': top_k,
        'min_p': min_p,
        'repetition_penalty': repetition_penalty,
        'presence_penalty': presence_penalty,
        'frequency_penalty': frequency_penalty,
        'seed': seed,
    }
    sampler = geniex_SamplerConfig(
        **{name: value or 0 for name, value in values.items()},
        grammar_string=_enc(grammar),
        chat_template_grammar=c_grammar,
        set_fields=sum(GENIEX_SAMPLER_FIELDS[name] for name, value in values.items() if value is not None),
    )
    sampler._chat_template_grammar_keepalive = keepalive
    return sampler


def _build_gen_config(
    max_new_tokens: int,
    stop: list[str],
    sampler: geniex_SamplerConfig,
    images: list[str],
    audios: list[str],
    sliding_window: bool = False,
    sliding_window_n_keep: int = 0,
) -> tuple[geniex_GenerationConfig, object, object, object]:
    # Callers must keep the returned arrays alive until after the C call
    # returns — ctypes does not retain a reference through cast().
    stop_arr, stop_count = _str_list_to_c(stop)
    img_arr, img_count = _str_list_to_c(images)
    aud_arr, aud_count = _str_list_to_c(audios)

    cfg = geniex_GenerationConfig(
        max_tokens=max_new_tokens,
        stop_count=stop_count,
        sampler_config=pointer(sampler),
        image_count=img_count,
        audio_count=aud_count,
        sliding_window=sliding_window,
        sliding_window_n_keep=sliding_window_n_keep,
    )
    if stop_arr is not None:
        cfg.stop = cast(stop_arr, POINTER(c_char_p))
    if img_arr is not None:
        cfg.image_paths = cast(img_arr, POINTER(c_char_p))
    if aud_arr is not None:
        cfg.audio_paths = cast(aud_arr, POINTER(c_char_p))

    return cfg, stop_arr, img_arr, aud_arr


def _apply_meta(profile: ProfileData, meta: dict | None) -> ProfileData:
    if meta:
        profile.backend = meta.get('backend')
        profile.device = meta.get('device')
        profile.quant = meta.get('quant')
        profile.model_path = meta.get('model_path')
    return profile


class GenieXLLM:
    """LLM handle returned by :meth:`AutoModelForCausalLM.from_pretrained`."""

    def __init__(self, handle: c_void_p, meta: dict | None = None) -> None:
        self._handle = handle
        self._meta = meta
        self.tokenizer = ModelTokenizer(self)

    def __repr__(self) -> str:
        lines = []
        if self._meta:
            if self._meta.get('model_name'):
                lines.append(f"  model='{self._meta['model_name']}'")
            if self._meta.get('backend'):
                lines.append(f"  backend='{self._meta['backend']}'")
            if self._meta.get('device'):
                lines.append(f"  device='{self._meta['device']}'")
            if self._meta.get('quant'):
                lines.append(f"  quant='{self._meta['quant']}'")
        if lines:
            inner = ',\n'.join(lines)
            return f'GenieXLLM(\n{inner},\n)'
        return 'GenieXLLM()'

    @property
    def supports_thinking(self) -> bool:
        """Whether the loaded model has a thinking mode (parsed once at load
        time from the model's own chat template). Drives the default value of
        ``apply_chat_template(enable_thinking=...)``. Falls back to ``True``
        when the bundle ships no on-disk ``tokenizer_config.json`` (e.g. GGUF
        models embed the template inside the file)."""
        if self._meta is None:
            return True
        detected = self._meta.get('supports_thinking')
        return True if detected is None else bool(detected)

    @property
    def embd_dim(self) -> int:
        """Expected row width for ``generate(input_embd=..., input_embd_dim=...)``,
        or 0 if this backend cannot report it / doesn't support embedding input."""
        lib = load_library()
        info = geniex_LlmModelInfo()
        _check(lib.geniex_llm_get_model_info(self._handle, byref(info)))
        return int(info.embd_dim)

    def _apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool,
        enable_thinking: bool,
        tools: str | None,
        include_grammar: bool = False,
        parallel_tool_calls: bool = True,
    ) -> str | ChatTemplateOutput:
        lib = load_library()
        count = len(messages)
        keepalive: list = []
        MsgArray = geniex_LlmChatMessage * count
        c_msgs = MsgArray(
            *[
                geniex_LlmChatMessage(
                    role=msg['role'].encode(),
                    content=(msg['content'] if isinstance(msg.get('content'), str) else '').encode(),
                    reasoning_content=_enc(msg.get('reasoning_content')),
                    **_tool_fields(msg, keepalive),
                )
                for msg in messages
            ]
        )
        inp = geniex_LlmApplyChatTemplateInput(
            messages=c_msgs,
            message_count=count,
            tools=_enc(tools),
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
            parallel_tool_calls=parallel_tool_calls,
        )
        out = geniex_LlmApplyChatTemplateOutput()
        try:
            _check(lib.geniex_llm_apply_chat_template(self._handle, byref(inp), byref(out)))
            result = _decode_utf8(out.formatted_text)
            grammar = _copy_chat_template_grammar(out.chat_template_grammar) if include_grammar else None
        finally:
            if out.formatted_text:
                lib.geniex_free(out.formatted_text)
            _free_chat_template_grammar(lib, out.chat_template_grammar)
        if include_grammar:
            return ChatTemplateOutput(result, grammar or ChatTemplateGrammar())
        return result

    def generate(
        self,
        prompt: str | None = None,
        *,
        max_new_tokens: int = 512,
        # None = bundle/plugin default; 0 is used as given (temperature 0 = greedy).
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        grammar: str | None = None,
        chat_template_grammar: ChatTemplateGrammar | None = None,
        stream: bool = False,
        # Opt-in ring-buffer context eviction (qairt only).
        sliding_window: bool = False,
        sliding_window_n_keep: int = 0,
        # Caller-supplied embedding input, alternative to prompt (llama_cpp; qairt input_embeds bundles).
        # input_embd is a flat row-major [n_rows, input_embd_dim] float list; n_rows
        # is inferred from len(input_embd) // input_embd_dim. input_embd_dim must
        # match the model's expected width (see forward_logits' sibling metadata,
        # geniex_LlmModelInfo.embd_dim). Special tokens are the caller's responsibility.
        input_embd: list[float] | None = None,
        input_embd_dim: int = 0,
        **_kwargs,
    ) -> GenerateOutput | TextIteratorStreamer:
        """Generate text from ``prompt``, or from ``input_embd`` (llama_cpp; qairt input_embeds bundles).

        Returns a :class:`GenerateOutput` when ``stream=False`` (default),
        or a :class:`TextIteratorStreamer` that yields token chunks and
        exposes ``.output`` once the generation thread finishes.
        """
        if input_embd is not None:
            if not input_embd:
                raise ValueError('input_embd must be non-empty')
            if input_embd_dim <= 0:
                raise ValueError('input_embd_dim must be > 0 when input_embd is provided')
            if len(input_embd) % input_embd_dim != 0:
                raise ValueError('len(input_embd) must be a multiple of input_embd_dim')
        elif prompt is None:
            raise ValueError('either prompt or input_embd must be provided')

        stop = stop or []
        sampler = _build_sampler(
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            grammar,
            chat_template_grammar,
        )
        cfg, _sa, _ia, _aa = _build_gen_config(
            max_new_tokens, stop, sampler, [], [], sliding_window, sliding_window_n_keep
        )

        if stream:
            return self._generate_stream(
                prompt, cfg, sampler, _sa, _ia, _aa, input_embd=input_embd, input_embd_dim=input_embd_dim
            )
        return self._generate_blocking(
            prompt, cfg, sampler, _sa, _ia, _aa, input_embd=input_embd, input_embd_dim=input_embd_dim
        )

    def _build_generate_input(self, prompt, cfg, on_token, input_embd, input_embd_dim):
        kwargs: dict = dict(config=pointer(cfg), on_token=on_token, user_data=None)
        if input_embd is not None:
            n = len(input_embd)
            EmbdArray = c_float * n
            embd = EmbdArray(*[float(v) for v in input_embd])
            kwargs['input_embd'] = cast(embd, POINTER(c_float))
            kwargs['input_embd_count'] = n // input_embd_dim
            kwargs['input_embd_dim'] = input_embd_dim
        else:
            kwargs['prompt_utf8'] = prompt.encode()
        return geniex_LlmGenerateInput(**kwargs)

    def _generate_blocking(self, prompt, cfg, sampler, *_keep, input_embd=None, input_embd_dim=0) -> GenerateOutput:
        lib = load_library()

        @geniex_token_callback
        def _noop(token, _ud):
            return True

        inp = self._build_generate_input(prompt, cfg, _noop, input_embd, input_embd_dim)
        out = geniex_LlmGenerateOutput()
        rc = lib.geniex_llm_generate(self._handle, byref(inp), byref(out))
        full = _decode_utf8(out.full_text)
        profile = _apply_meta(ProfileData.from_c(out.profile_data), self._meta)
        if out.full_text:
            lib.geniex_free(out.full_text)
        if rc == GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH:
            # Absorb the C error: surface truncation as a normal return with a
            # synthesized discriminator on the profile. The C plugin reports
            # 'length' for both max_tokens and context-length truncation; we
            # promote the latter to its own value so callers can distinguish.
            profile.stop_reason = 'context_length'
            return GenerateOutput.from_raw(full, profile)
        _check(rc)
        return GenerateOutput.from_raw(full, profile)

    def _generate_stream(self, prompt, cfg, sampler, *_keep, input_embd=None, input_embd_dim=0) -> TextIteratorStreamer:
        streamer = TextIteratorStreamer()
        cb = streamer._make_callback()

        def _run() -> GenerateOutput:
            lib = load_library()
            inp = self._build_generate_input(prompt, cfg, cb, input_embd, input_embd_dim)
            out = geniex_LlmGenerateOutput()
            rc = lib.geniex_llm_generate(self._handle, byref(inp), byref(out))
            full = _decode_utf8(out.full_text)
            profile = _apply_meta(ProfileData.from_c(out.profile_data), self._meta)
            if out.full_text:
                lib.geniex_free(out.full_text)
            if rc == GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH:
                profile.stop_reason = 'context_length'
                return GenerateOutput.from_raw(full, profile)
            _check(rc)
            return GenerateOutput.from_raw(full, profile)

        streamer.start(_run)
        return streamer

    def reset(self) -> None:
        """Clear KV cache and reset sampler state."""
        lib = load_library()
        _check(lib.geniex_llm_reset(self._handle))

    def decide(self, value: DecideInput) -> DecideOutput:
        """Run one SDK logits-based decision over the selected question."""
        return _run_decide(self._handle, value, 'geniex_llm_decide', allow_media=False)

    def forward_logits(
        self,
        input_ids: list[int] | None = None,
        *,
        prompt: str | None = None,
        all_positions: bool = False,
        top_n: int = 0,
    ) -> list[list[float]] | list[list[tuple[int, float]]]:
        """Run a single forward pass over ``input_ids`` (or ``prompt``) and return raw logits.

        Pass either pre-tokenized ``input_ids`` or a ``prompt`` string; when both
        are given ``input_ids`` wins. A ``prompt`` is tokenized by the plugin the
        same way ``generate`` does, including the model's special tokens.

        With ``all_positions=False`` (default) there is one row (the last
        token's logits); with ``all_positions=True`` there is one row per input
        token. ``top_n=0`` (default) returns each row as ``vocab_size`` floats
        (column index is the token id). ``top_n>0`` returns each row as a list
        of ``(token_id, logit)`` pairs sorted by descending logit. With
        ``input_ids`` the caller owns any special tokens; none are added.
        Intended for on-target accuracy metrics (perplexity, MMLU, MMMU) and
        classification or routing.
        """
        if not input_ids and prompt is None:
            raise ValueError('input_ids or prompt must be provided')
        if top_n < 0:
            raise ValueError('top_n must be >= 0')
        lib = load_library()

        n = len(input_ids) if input_ids else 0
        ids = (c_int32 * n)(*[int(t) for t in input_ids or []])
        inp = geniex_LlmForwardLogitsInput(
            input_ids=cast(ids, POINTER(c_int32)) if n else None,
            input_ids_count=n,
            all_positions=all_positions,
            top_n=top_n,
            prompt_utf8=None if prompt is None else prompt.encode(),
        )
        out = geniex_LlmForwardLogitsOutput()
        _check(lib.geniex_llm_forward_logits(self._handle, byref(inp), byref(out)))

        n_rows = int(out.n_rows)
        row_width = int(out.row_width)
        try:
            flat = out.logits[: n_rows * row_width]
            rows_logits = [flat[r * row_width : (r + 1) * row_width] for r in range(n_rows)]
            if not out.token_ids:
                return rows_logits
            flat_ids = out.token_ids[: n_rows * row_width]
            return [list(zip(flat_ids[r * row_width : (r + 1) * row_width], rows_logits[r])) for r in range(n_rows)]
        finally:
            if out.logits:
                lib.geniex_free(cast(out.logits, c_void_p))
            if out.token_ids:
                lib.geniex_free(cast(out.token_ids, c_void_p))

    def save_kv_cache(self, path: str) -> None:
        """Save the current KV cache to ``path``."""
        lib = load_library()
        inp = geniex_KvCacheSaveInput(path=path.encode())
        out = geniex_KvCacheSaveOutput()
        _check(lib.geniex_llm_save_kv_cache(self._handle, byref(inp), byref(out)))

    def load_kv_cache(self, path: str) -> None:
        """Restore a previously saved KV cache from ``path``."""
        lib = load_library()
        inp = geniex_KvCacheLoadInput(path=path.encode())
        out = geniex_KvCacheLoadOutput()
        _check(lib.geniex_llm_load_kv_cache(self._handle, byref(inp), byref(out)))

    def close(self) -> None:
        """Release the C handle. Idempotent."""
        if self._handle:
            lib = load_library()
            lib.geniex_llm_destroy(self._handle)
            self._handle = None  # type: ignore[assignment]

    def __enter__(self) -> 'GenieXLLM':
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _messages_have_modality(messages: list[dict], modality: str) -> bool:
    # True if the last user message contains a content block with the given
    # ``type`` (e.g. 'image' / 'audio'). Only the current turn is checked:
    # prior-turn media is already in the KV cache and must not be re-supplied.
    for msg in reversed(messages):
        if msg.get('role') != 'user':
            continue
        content = msg.get('content')
        if isinstance(content, list):
            return any(isinstance(item, dict) and item.get('type') == modality for item in content)
        return False
    return False


def _build_vlm_messages(messages: list[dict]):
    count = len(messages)
    MsgArray = geniex_VlmChatMessage * count
    c_msgs_list = []
    _content_refs: list = []  # keep content / tool-call arrays alive

    for msg in messages:
        role = msg['role'].encode()
        content = msg.get('content', '')
        tools = _tool_fields(msg, _content_refs)
        tools['reasoning_content'] = _enc(msg.get('reasoning_content'))

        if isinstance(content, str):
            ContentArray = geniex_VlmContent * 1
            contents = ContentArray(geniex_VlmContent(type=b'text', text=content.encode()))
            _content_refs.append(contents)
            c_msgs_list.append(geniex_VlmChatMessage(role=role, contents=contents, content_count=1, **tools))
        elif isinstance(content, list):
            n = len(content)
            ContentArray = geniex_VlmContent * n
            items = []
            for item in content:
                ctype = item.get('type', 'text').encode()
                text_val = (item.get('text') or item.get('image') or item.get('audio') or '').encode()
                items.append(geniex_VlmContent(type=ctype, text=text_val))
            contents = ContentArray(*items)
            _content_refs.append(contents)
            c_msgs_list.append(geniex_VlmChatMessage(role=role, contents=contents, content_count=n, **tools))
        else:
            c_msgs_list.append(geniex_VlmChatMessage(role=role, content_count=0, **tools))

    arr = MsgArray(*c_msgs_list)
    return arr, count, _content_refs


class GenieXVLM:
    """VLM handle returned by :meth:`AutoModelForVision2Seq.from_pretrained`."""

    def __init__(self, handle: c_void_p, meta: dict | None = None) -> None:
        self._handle = handle
        self._meta = meta
        # Track whether the most recent apply_chat_template saw any
        # multimodal content blocks — used by generate() to detect callers
        # who built a messages payload with image/audio refs but forgot to
        # pass images=[...] / audios=[...].
        self._last_template_has_image = False
        self._last_template_has_audio = False
        self.tokenizer = ModelTokenizer(self)

    def __repr__(self) -> str:
        lines = []
        if self._meta:
            if self._meta.get('model_name'):
                lines.append(f"  model='{self._meta['model_name']}'")
            if self._meta.get('backend'):
                lines.append(f"  backend='{self._meta['backend']}'")
            if self._meta.get('device'):
                lines.append(f"  device='{self._meta['device']}'")
            if self._meta.get('quant'):
                lines.append(f"  quant='{self._meta['quant']}'")
        if lines:
            inner = ',\n'.join(lines)
            return f'GenieXVLM(\n{inner},\n)'
        return 'GenieXVLM()'

    @property
    def supports_thinking(self) -> bool:
        """See :attr:`GeniexLLM.supports_thinking`."""
        if self._meta is None:
            return True
        detected = self._meta.get('supports_thinking')
        return True if detected is None else bool(detected)

    def _apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool,
        enable_thinking: bool,
        tools: str | None,
        include_grammar: bool = False,
        parallel_tool_calls: bool = True,
    ) -> str | ChatTemplateOutput:
        lib = load_library()
        self._last_template_has_image = _messages_have_modality(messages, 'image')
        self._last_template_has_audio = _messages_have_modality(messages, 'audio')
        c_msgs, count, _refs = _build_vlm_messages(messages)
        inp = geniex_VlmApplyChatTemplateInput(
            messages=c_msgs,
            message_count=count,
            tools=_enc(tools),
            enable_thinking=enable_thinking,
            parallel_tool_calls=parallel_tool_calls,
        )
        out = geniex_VlmApplyChatTemplateOutput()
        try:
            _check(lib.geniex_vlm_apply_chat_template(self._handle, byref(inp), byref(out)))
            result = _decode_utf8(out.formatted_text)
            grammar = _copy_chat_template_grammar(out.chat_template_grammar) if include_grammar else None
        finally:
            if out.formatted_text:
                lib.geniex_free(out.formatted_text)
            _free_chat_template_grammar(lib, out.chat_template_grammar)
        if include_grammar:
            return ChatTemplateOutput(result, grammar or ChatTemplateGrammar())
        return result

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        # None = bundle/plugin default; 0 is used as given (temperature 0 = greedy).
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        grammar: str | None = None,
        chat_template_grammar: ChatTemplateGrammar | None = None,
        images: list[str] | None = None,
        audios: list[str] | None = None,
        stream: bool = False,
        **_kwargs,
    ) -> GenerateOutput | TextIteratorStreamer:
        """Generate text from ``prompt`` with optional ``images`` / ``audios`` file paths.

        Returns a :class:`GenerateOutput` when ``stream=False`` (default),
        or a :class:`TextIteratorStreamer` when ``stream=True``.
        """
        stop = stop or []
        images = images or []
        audios = audios or []
        if not images and self._last_template_has_image:
            raise ValueError(
                'messages reference image content but generate(images=[...]) '
                'is empty. Pass image paths via images=[...].'
            )
        if not audios and self._last_template_has_audio:
            raise ValueError(
                'messages reference audio content but generate(audios=[...]) '
                'is empty. Pass audio paths via audios=[...].'
            )
        for path in images:
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Image file not found: {path}')
        for path in audios:
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Audio file not found: {path}')
        sampler = _build_sampler(
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            grammar,
            chat_template_grammar,
        )
        cfg, _sa, _ia, _aa = _build_gen_config(max_new_tokens, stop, sampler, images, audios)

        if stream:
            return self._generate_stream(prompt, cfg, sampler, _sa, _ia, _aa)
        return self._generate_blocking(prompt, cfg, sampler, _sa, _ia, _aa)

    def _generate_blocking(self, prompt: str, cfg, sampler, *_keep) -> GenerateOutput:
        lib = load_library()

        @geniex_token_callback
        def _noop(token, _ud):
            return True

        inp = geniex_VlmGenerateInput(
            prompt_utf8=prompt.encode(),
            config=pointer(cfg),
            on_token=_noop,
            user_data=None,
        )
        out = geniex_VlmGenerateOutput()
        rc = lib.geniex_vlm_generate(self._handle, byref(inp), byref(out))
        full = _decode_utf8(out.full_text)
        profile = _apply_meta(ProfileData.from_c(out.profile_data), self._meta)
        if out.full_text:
            lib.geniex_free(out.full_text)
        if rc == GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH:
            profile.stop_reason = 'context_length'
            return GenerateOutput.from_raw(full, profile)
        _check(rc)
        return GenerateOutput.from_raw(full, profile)

    def _generate_stream(self, prompt: str, cfg, sampler, *_keep) -> TextIteratorStreamer:
        streamer = TextIteratorStreamer()
        cb = streamer._make_callback()

        def _run() -> GenerateOutput:
            lib = load_library()
            inp = geniex_VlmGenerateInput(
                prompt_utf8=prompt.encode(),
                config=pointer(cfg),
                on_token=cb,
                user_data=None,
            )
            out = geniex_VlmGenerateOutput()
            rc = lib.geniex_vlm_generate(self._handle, byref(inp), byref(out))
            full = _decode_utf8(out.full_text)
            profile = _apply_meta(ProfileData.from_c(out.profile_data), self._meta)
            if out.full_text:
                lib.geniex_free(out.full_text)
            if rc == GENIEX_ERROR_LLM_TOKENIZATION_CONTEXT_LENGTH:
                profile.stop_reason = 'context_length'
                return GenerateOutput.from_raw(full, profile)
            _check(rc)
            return GenerateOutput.from_raw(full, profile)

        streamer.start(_run)
        return streamer

    def capabilities(self) -> dict[str, bool]:
        """Return which input modalities (``vision`` / ``audio``) the loaded mmproj supports.

        Plugins without modality probes (e.g. QAIRT) return both as ``False``.
        """
        lib = load_library()
        out = geniex_VlmCapabilities()
        _check(lib.geniex_vlm_get_capabilities(self._handle, byref(out)))
        return {'vision': bool(out.supports_vision), 'audio': bool(out.supports_audio)}

    def reset(self) -> None:
        """Clear KV cache and reset sampler state."""
        lib = load_library()
        _check(lib.geniex_vlm_reset(self._handle))

    def decide(self, value: DecideInput) -> DecideOutput:
        """Run one SDK logits-based multimodal decision over the selected question."""
        return _run_decide(self._handle, value, 'geniex_vlm_decide', allow_media=True)

    def close(self) -> None:
        """Release the C handle. Idempotent."""
        if self._handle:
            lib = load_library()
            lib.geniex_vlm_destroy(self._handle)
            self._handle = None  # type: ignore[assignment]

    def __enter__(self) -> 'GenieXVLM':
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
