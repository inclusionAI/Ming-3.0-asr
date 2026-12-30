# Serving Ming-3.0-asr-tiny

For standard transcription, follow the [SGLang-Omni quickstart](../README.md#51-sglang-omni) or [start vLLM](#transcription-with-vllm). Both servers achieved transcription accuracy consistent with our internal evaluation results on AISHELL-1 and LibriSpeech.

## Context ASR with SGLang-Omni

With the server from the quickstart running, send this request from the repository root. SGLang-Omni adds the transcription instruction, so use only the single-line topic and hotword suffix from [the context example](../examples/cases/context.jsonl).

```bash
curl -fsS http://127.0.0.1:31847/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@examples/cases/audio/context_same_sentence_pcm16.wav \
  -F response_format=json -F language=zh \
  --form-string 'prompt=This is an audio about 同囚.This audio may contains the following words or phrases:同囚,黄国权,游学修,关楚耀,赵永洪,赵咏瑶,狱警,长镜头,吞玻璃戏,糖化玻璃,真实案例数据.'
```

With SGLang-Omni 0.2.0, the transcript contained the film title `同囚`. Removing the `prompt` field while keeping `language=zh` gave `铜球`.

## Transcription with vLLM

The [vLLM 0.35.0 transcription model list](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/models/supported_models.md#transcription) includes Ming-3.0-asr-tiny. In a separate CUDA environment, run `python -m pip install "vllm[audio]==0.35.0"` to include the audio decoders. Use the local checkpoint from [Step 2](../README.md#2-download-the-model). The custom tokenizer requires `--trust-remote-code`, which allows Python code from the checkpoint to run. Review the code and use a trusted revision.

From the repository root, start the server on one GPU:

```bash
export MODEL_DIR="$(pwd)/Ming-3.0-asr-tiny-model"
vllm serve "$MODEL_DIR" \
  --served-model-name inclusionAI/Ming-3.0-asr-tiny \
  --host 127.0.0.1 --port 31947 \
  --max-model-len 8192 --max-num-seqs 32 --trust-remote-code
```

In another terminal, send a WAV file from the repository root:

```bash
curl -fsS http://127.0.0.1:31947/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@examples/cases/audio/chinese_common_voice.wav \
  -F response_format=json -F temperature=0
```

The expected transcript is `漓江和湘江有秦代开凿的灵渠沟通`. For the [Context ASR example](#context-asr-with-sglang-omni), change the port from `31847` to `31947` and keep the same prompt and language hint.

## Beam search with vLLM

Use the standard vLLM 0.35.0 server [started above](#transcription-with-vllm). This example does not use the vLLM-Omni `--omni` pipeline or SGLang-Omni.

From the repository root, request a beam width of 3:

```bash
curl -fsS http://127.0.0.1:31947/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@examples/cases/audio/chinese_common_voice.wav \
  -F response_format=json -F temperature=0 \
  -F use_beam_search=true -F n=3 -F max_completion_tokens=64
```

- For a beam width of 8, change `n=3` to `n=8`. The response contains only the top transcript. Streaming is unsupported with beam search.
- The 64-token limit bounds decoding time for this short clip. Increase it for longer utterances to avoid truncation.
- For greedy decoding, omit both `use_beam_search` and `n` and keep `temperature=0`.
- For Context ASR, use the [context request](#context-asr-with-sglang-omni) on port `31947` with the same `language` and `prompt` fields and add `-F use_beam_search=true -F n=3 -F temperature=0 -F max_completion_tokens=64`.

## Original SGLang setup

For the pinned Ming-3.0-asr-tiny SGLang adapter, audio-only checkpoint compatibility patch, startup scripts, client examples, and quality results, see the [English serving guide](sglang/README.en.md).

The standard transcription endpoint and the dataset evaluation request use different prompts and decoding settings. Both are covered in the serving guide.

[Back to Cookbook](README.md)
