# M5 量化融合内核与跨精度实测报告

## 1. 解码吞吐、内存占用与有效带宽对比

| 模型 | 权重模式 | 内核 | 线程 | Decode (ms/tok) | Decode (tok/s) | Prefill (tok/s) | 堆权重 (MiB) | mmap 权重 (MiB) | 有效带宽 (GB/s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen2.5-0.5b-instruct-q8_0.gguf | f32 | avx2 | 4 | 52.12 | **19.19** | 26.39 | 2403.9 | 0.0 | 37.92 |
| qwen2.5-0.5b-instruct-q8_0.gguf | native | avx2 | 4 | 27.37 | **36.54** | 45.05 | 0.3 | 638.5 | 19.19 |
| qwen2.5-0.5b-instruct-q8_0.gguf | native | avx2-int8 | 4 | 24.09 | **41.52** | 50.75 | 0.3 | 638.5 | 21.80 |
| qwen2.5-0.5b-instruct-q4_0.gguf | native | avx2 | 4 | 22.85 | **43.76** | 53.61 | 0.3 | 402.9 | 15.15 |
| qwen2.5-0.5b-instruct-q4_0.gguf | native | avx2-int8 | 4 | 21.13 | **47.33** | 58.99 | 0.3 | 402.9 | 16.39 |
| qwen2.5-0.5b-instruct-q4_0.gguf | native | avx2-int8 | 8 | 23.32 | **42.88** | 54.43 | 0.3 | 402.9 | 14.85 |

## 2. 跨精度困惑度（Perplexity）退化实测

| 模型 | 权重模式 | 内核 | 评测 Token 数 | Mean NLL | Perplexity (↓) | 峰值 RSS (MiB) |
|---|---|---|---:|---:|---:|---:|
| qwen2.5-0.5b-instruct-fp16.gguf | f32 | avx2 | 255 | 3.9796 | **53.4976** | 3714.0 |
| qwen2.5-0.5b-instruct-q8_0.gguf | native | avx2 | 255 | 3.9786 | **53.4436** | 609.4 |
| qwen2.5-0.5b-instruct-q8_0.gguf | native | avx2-int8 | 255 | 3.9827 | **53.6617** | 609.4 |
| qwen2.5-0.5b-instruct-q4_0.gguf | native | avx2 | 255 | 4.1058 | **60.6887** | 438.7 |
| qwen2.5-0.5b-instruct-q4_0.gguf | native | avx2-int8 | 255 | 4.1089 | **60.8776** | 438.7 |
