# Serving Ming-3.0-asr-tiny

For standard transcription, follow the [SGLang-Omni quickstart](../README.md#5-sglang-accelerated-serving) or [start vLLM](#transcription-with-vllm).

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

## SGLang-Omni benchmark results

SGLang-Omni 0.2.0 closely matched the [original SGLang results](sglang/README.en.md#7-asr-quality) on all three test sets. Error rates differed by less than 0.03 percentage points on each set.

| Test set | Utterances | Metric | Original SGLang | SGLang-Omni |
| --- | ---: | --- | ---: | ---: |
| AISHELL-1 | 7,176 | CER | 1.0586% | 1.0605% |
| LibriSpeech test-clean | 2,620 | WER | 1.1692% | 1.1428% |
| LibriSpeech test-other | 2,939 | WER | 2.4054% | 2.3921% |

We tested [Ming-3.0-asr-tiny](https://huggingface.co/inclusionAI/Ming-3.0-asr-tiny/tree/ac95e7b1678c08ea6f4a2581a051e432ed63e9b7) through `/v1/audio/transcriptions` with `temperature=0`, no language hint and no prompt. For English, we applied Whisper's English text normalizer directly to references and transcripts. The original scores are published results from `/generate`. Decoding and text normalization can affect small differences.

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

## Original SGLang setup

For the pinned Ming-3.0-asr-tiny SGLang adapter, audio-only checkpoint compatibility patch, startup scripts, client examples, and quality results, see the [English serving guide](sglang/README.en.md).

The standard transcription endpoint and the dataset evaluation request use different prompts and decoding settings. Both are covered in the serving guide.

[Back to Cookbook](README.md)
