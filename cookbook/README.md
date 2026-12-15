# Cookbook

[Model README](../README.md)

Run commands from the repository root unless stated otherwise. Download the complete model package, then choose a guide for your use case.

| Use case | Guide | Contents |
| --- | --- | --- |
| Local transcription | [Transformers inference](hf-inference.md) | Environment, model loading, audio format, and precision |
| GPU serving | [SGLang-Omni](serving.md) · [vLLM](serving.md#transcription-with-vllm) · [Benchmarks](serving.md#sglang-omni-benchmark-results) · [Original SGLang](sglang/README.en.md) | Installation, single-GPU serving, transcription, and evaluation |
| Context-aware transcription | [Context ASR](context-asr.en.md) | Hotwords and dialogue context |
| Dataset evaluation | [Evaluation](evaluation.md) | Manifests, WER/CER, RTF, and scoring |
