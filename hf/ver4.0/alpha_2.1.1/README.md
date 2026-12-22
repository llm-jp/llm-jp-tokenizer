# ver4.0 alpha_2.1.1: `reasoning_history` defaults to `toolloop`

alpha_2.1 with one change: the default of the chat-template option `reasoning_history` is `toolloop`
(interleaved) instead of `none` (drop-all). Tokenizer files are identical to alpha_2.1.

The tokenizer files are the ones shipped with
[llm-jp-4.1-8b-thinking-interleaved-sft](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking-interleaved-sft)
(revision `9197df6cc0`), and `chat_template.jinja` renders identically to the one of that model.

| Version | Default | Use for |
|---|---|---|
| alpha_2.0 | drop-all (no option) | models trained with drop-all |
| alpha_2.1 | `none` (drop-all) | choosing the mode explicitly |
| alpha_2.1.1 | `toolloop` (interleaved) | models trained with `toolloop` |

With an explicit `reasoning_history`, alpha_2.1 and alpha_2.1.1 render byte-identically. See the
[alpha_2.1 README](../alpha_2.1/README.md) for the modes and how to switch them.

In a tool loop, send each assistant tool-call message back with its reasoning (`thinking`,
`reasoning_content` or `reasoning`). Without it there is no earlier reasoning to render.
