# ruff: noqa - a verbatim excerpt, not a module
# Excerpt of SGLang daba845f (2026-12-02) python/sglang/srt/entrypoints/openai/protocol.py,
# lines 1199-1253 (ChatCompletionRequest.normalize_reasoning_inputs), for ../test_patches_cpu.py.
class ChatCompletionRequest:
    @model_validator(mode="before")
    @classmethod
    def normalize_reasoning_inputs(cls, values: Dict):
        r = values.get("reasoning")
        thinking = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if effort is not None:
                values["reasoning_effort"] = _parse_effort(effort, "reasoning effort")

            enabled = (
                r.get("enabled")
                if r.get("enabled") is not None
                else r.get("enable", False)
            )
            if isinstance(enabled, str):
                enabled = enabled.strip().lower() in {"1", "true", "yes", "y", "on"}
            if enabled:
                thinking = True

        # thinking.effort outranks reasoning.effort and reasoning_effort;
        # chat_template_kwargs still wins, since renderers only fill unset keys.
        thinking_type = None
        thinking_config = values.get("thinking")
        if isinstance(thinking_config, dict):
            thinking_effort = thinking_config.get("effort")
            if thinking_effort is not None:
                values["reasoning_effort"] = _parse_effort(
                    thinking_effort, "thinking effort"
                )
            thinking_type = thinking_config.get("type")

        effort = values.get("reasoning_effort")
        if effort is not None:
            thinking = effort != "none"
        if thinking_type is not None:
            thinking = thinking_type != "disabled"
        elif isinstance(thinking_config, dict) and thinking is None:
            thinking = True

        if thinking is not None:
            ctk = values.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            # different models check different keys:
            # - "thinking" for deepseek-v3, kimi_k2
            # - "enable_thinking" for qwen3, glm45, nemotron_3, interns1
            ctk.setdefault("thinking", thinking)
            ctk.setdefault("enable_thinking", thinking)
            values["chat_template_kwargs"] = ctk

        return values
