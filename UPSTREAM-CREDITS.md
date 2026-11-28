# Upstream Credits and Acknowledgements

This repository is the bot.dev Labs unified fork of [ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve) (`v26.11.4`, commit `e80d4baa`), sponsored by [bot.dev](https://bot.dev) and [Chatlio](https://chatlio.com).

## Key Upstream Work

- **David Dalcu (`@ddalcu`) and the mlx-serve contributors:** The [mlx-serve](https://github.com/ddalcu/mlx-serve) engine, server, Metal/CUDA kernels, and Mac/iOS apps (MIT).
- **David Tai (`@TheDavidTai`):** Lossless DeepSeek-V4.1 prompt prefill optimizations from `ddalcu/mlx-serve` PR #1256 (commit `505081c6`) and [davidtai/mlx-stream](https://github.com/davidtai/mlx-stream) (MIT).
- **Inco AI (`@inco_ai`) and Z Lab:** DFlash2 speculative drafting and [z-lab/dflash](https://github.com/z-lab/dflash) (MIT).
- **Apple MLX contributors:** [ml-explore/mlx](https://github.com/ml-explore/mlx), [ml-explore/mlx-c](https://github.com/ml-explore/mlx-c), and [ml-explore/mlx#4802](https://github.com/ml-explore/mlx/pull/4802) (`c9108083`, Metal INT8 NAX affine quantized matmul, MIT).
- **DeepSeek:** DeepSeek-V4.1-Flash model architecture and weights (MIT notice in [LICENSE-DeepSeek](LICENSE-DeepSeek)).
- **Z.ai:** Full 744B GLM-5.3 model architecture and weights (MIT).

## Core Libraries

`mlx-serve` also builds on [mlx-lm](https://github.com/ml-explore/mlx-lm), [llama.cpp](https://github.com/ggerganov/llama.cpp), [antirez/ds4](https://github.com/antirez/ds4), [Sushi](https://github.com/beamivalice/sushi), [jinja.cpp](https://github.com/wangzhaode/jinja.cpp), [nlohmann/json](https://github.com/nlohmann/json), [stb_image](https://github.com/nothings/stb), [libwebp](https://chromium.googlesource.com/webm/libwebp), [Hugging Face tokenizers](https://github.com/huggingface/tokenizers), and [Zig](https://ziglang.org). The app uses the [Anthropic](https://github.com/anthropics/swift-sdk) and [MCP](https://github.com/modelcontextprotocol/swift-sdk) Swift SDKs.

All bundled third-party licenses and required attributions are in [NOTICE](NOTICE) and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0). If we missed an attribution, please open a PR.
