# SGLang Serving

For standard transcription, follow the [SGLang-Omni quickstart](../README.md#5-sglang-accelerated-serving).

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

## Original SGLang setup

For the pinned Ming-3.0-asr-tiny SGLang adapter, audio-only checkpoint compatibility patch, startup scripts, client examples, and quality results, see the [English serving guide](sglang/README.en.md).

The standard transcription endpoint and the dataset evaluation request use different prompts and decoding settings. Both are covered in the serving guide.

[Back to Cookbook](README.md)
