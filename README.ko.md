# nextain/vllm-omni-for-minicpm4.5o — MiniCPM-o 4.5 Contribution Fork

> 🌐 [English](./README.md) · **한국어**

> **Fork notice (한국어)**
>
> 이 저장소는 [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni)
> 의 *contribution staging fork* 입니다. 별도 release 가 아니고, *upstream PR
> 발송 전 검토용*. local 만, upstream 으로 push 안 됨.
>
> - **Upstream base**: `b50fe1d8` (2026-04-28)
> - **Local commits**: 10 ahead, push 안 됨
> - **Status**: under review (사용자 검토 → Phase E 발송 결정)
>
> **목적 (두 가지 병행)**:
>
> 1. **upstream 기여** — MiniCPM-o 4.5 omni model (Thinker / Talker /
>    Code2Wav 3-stage + full-duplex `/v1/realtime` + audio reference
>    voice clone) 을 upstream `vllm-project/vllm-omni` 에 contribution.
> 2. **AI 의 오픈소스 참여 실험** — *전체 contribution workflow* (코드,
>    테스트, 갭 분석, 적대적 리뷰, PR readiness 보고서) 를 *AI coding agent
>    (Claude Code)* 가 `.agents/progress/` 의 progress doc 기반 으로 수행.
>    *외부 git action 은 모두 사용자 명시 권한 단위*; AI 가 upstream/외부
>    repo 에 직접 발송 안 함.
>
> **리뷰 도구**: `.claude/skills/upstream-pr-review-vllm-omni/` 는 *Layer-2
> review skill* (alpha-adk 의 Layer-1 generic skill 위 vllm-omni 전용 lens).
> 이전 PR #2487 의 reject 사유 (`hsliuustc0106` + codex bot 의 verbatim
> quote) 와 `adding_omni_model.md` 의 contract 를 *9-ID rubric* 으로
> encode. 발송 전 self-audit 으로 사용. *fork-internal* 으로 keep,
> `.gitignore` 으로 *upstream PR scope 외*. rubric matrix 와 live audit
> 결과는 `.agents/progress/2026-04-29-pr-readiness-report.md` Section 2 참고.
>
> **컨텍스트 구성**:
>
> - `.agents/progress/` (gitignored, fork-internal): baseline recovery,
>   upstream gap 분석, cache-based streaming issue, ref_audio milestone,
>   PR readiness report, development journey (한국어 + 영어 dual), issues plan
> - `.claude/skills/upstream-pr-review-vllm-omni/` (gitignored,
>   fork-internal): Layer-2 review skill (PR #2487 의 reject 사유 + 9-ID
>   rubric)
> - `.gitignore`: `.agents/`, `.users/`, `.claude/skills/upstream-pr-review-vllm-omni/`
>   — upstream PR scope 으로는 안 가게 막음
>
> **upstream `b50fe1d8` 대비 무엇이 바뀌었나** (10 commits, ~9,700 lines
> 추가, 36 files):
>
> - `vllm_omni/model_executor/models/minicpm_o/` — Thinker/Talker/Code2Wav
>   3-stage 모델 + bundled default speaker embedding
> - `vllm_omni/model_executor/stage_configs/minicpmo*.yaml` — 24GB sync
>   default, 48GB 2-gpu sync, 2-gpu streaming
> - `vllm_omni/model_executor/stage_input_processors/minicpm_o.py` —
>   Talker→Code2Wav data flow, OmniPayload nested-schema, ref_audio
>   추출, cache-based streaming meta key
> - `vllm_omni/model_executor/models/registry.py` — +5 model entry
> - `vllm_omni/data_entry_keys.py` — `OmniPayload.ref_audio` +
>   `Embeddings.trailing_conditioning`
> - `vllm_omni/utils/ref_audio.py` — base64 WAV validator
> - `vllm_omni/entrypoints/openai/realtime/{omni_connection,protocol}.py` —
>   `OmniRealtimeConnection` (response.create/cancel events,
>   session.update.ref_audio, 256-sample fade-in transient mask)
> - `vllm_omni/entrypoints/openai/api_server.py` — `/v1/realtime` route
>   handler 의 omni connection swap + async_chunk gate carve-out
> - `vllm_omni/entrypoints/openai/serving_chat.py` —
>   `chat_template_kwargs["ref_audio"]` sidechannel
> - `docs/models/minicpm_o.md` — model docs
> - `examples/online_serving/minicpm_o/` — demo + e2e + voice clone +
>   conversation benchmark
> - `tests/model_executor/models/minicpm_o/` — unit test 3 개
> - `tests/e2e/offline_inference/test_minicpm_o.py` — e2e smoke
> - `tests/e2e/stage_configs/minicpmo_ci.yaml` — single-GPU dummy CI config
>
> **End-to-end 검증**: 2× RTX 3090, vllm 0.19.1 (CUDA 12.8). 서버 시동 ~110초,
> `/v1/realtime` first event = `session.created`, `realtime_e2e_test.py`
> RESULT SUCCESS, `realtime_voice_clone.py` 가 cloned voice WAV 생성 (default
> 와 SHA 다름). 공식 minicpm demo (`MiniCPM-o-Demo-forvLLM-omni`,
> `backend=vllm_omni` mode) 가 full-duplex audio + voice cloning 으로 작동.

> **Lessons learned (한국어)**
>
> 이전 fork (`nextain/vllm-omni-old-works`, fork-only ~119 commits) +
> 이번 fresh contribution staging 을 거치면서 정착된 두 가지 패턴:
>
> 1. **upstream 의 사전 허락 / coordination 없이 작업 하면 *upstream 버전업
>    대응* 이 어려워짐**. Parallel fork 에 수백 commit 가 *합의 없이* 쌓인
>    뒤 upstream version bump (vllm 0.17 → 0.18 entrypoints 재구성, OmniPayload
>    nested-schema migration) 가 들어오면, *partial migration* / *우리가
>    신규 라 했지만 upstream 에 이미 있던 것들 재구현* (voice_cache.py /
>    audio.py / realtime_connection.py / ref_audio request field /
>    OmniPayload base 등 5+ 영역) / *venv version drift* 등 *broken-state
>    재정비 작업* 이 줄줄이 따라옴. *처음부터* parallel work (#1182) 와
>    *coordination* 또는 *scoping issue* 로 의향 받았으면 그 비용 대부분
>    피할 수 있었음.
> 2. **dirty fork 에서 많이 삽질해서 *작동 버전* 만든 후, PR 발송 단계에서는
>    *최신 upstream 을 새로 clone + 최소 delta 만 port* 가 가장 깨끗.**
>    fork 의 ai-slop 을 *제자리에서 cleanup* 하는 것보다, *fresh upstream
>    위 minimum 코드 이식* 이 *PR scope 가 작아지고 review 가 쉬워짐*. 우리
>    119 fork-only commits + 인접 변경들이 *fresh `b50fe1d8` 위 10 commits /
>    ~9,700 lines* 로 줄었음. dirty fork 는 *baseline reference* 으로 keep
>    (여기서는 `nextain/vllm-omni-old-works` 으로 rename).

---

이하 upstream `vllm-project/vllm-omni` 의 표준 README 본문 (영어 원문 그대로 보존):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/logos/vllm-omni-logo.png">
    <img alt="vllm-omni" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/logos/vllm-omni-logo.png" width=55%>
  </picture>
</p>
<h3 align="center">
Easy, fast, and cheap omni-modality model serving for everyone
</h3>

<p align="center">
| <a href="https://vllm-omni.readthedocs.io/en/latest/"><b>Documentation</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> | <a href="docs/assets/WeChat.jpg"><b>WeChat</b></a> | <a href="https://arxiv.org/abs/2602.02204"><b>Paper</b></a> | <a href="https://docs.google.com/presentation/d/1XJWgv79lORl8rbaVvp2d5Sqs6ZEBgAgj/edit?slide=id.p1#slide=id.p1"><b>Slides</b></a> |
</p>


---

*Latest News* 🔥
- [2026/03] We released [0.18.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.18.0) - strengthens the core runtime through a large entrypoint refactor and scheduler/runtime cleanups, expands unified quantization and diffusion execution, broadens multimodal model coverage, and improves production readiness across audio, omni, image, video, RL, and multi-platform deployments.
- [2026/03] Check out our first public [project deepdive](https://youtu.be/sgwNfsNnR9I) at the vLLM Hong Kong Meetup!
- [2026/03] **[vllm-omni-skills](https://github.com/hsliuustc0106/vllm-omni-skills)** is a community-driven collection of AI assistant skills that help developers work with vLLM-Omni more effectively. These skills can be used with popular agentic AI coding assistants like **Cursor IDE**, **Claude**, **Codex**, and more.
- [2026/02] We released [0.16.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.16.0) - A major alignment + capability release that rebases onto **upstream vLLM v0.16.0** and significantly expands performance, distributed execution, and production readiness across **Qwen3-Omni / Qwen3-TTS**, **Bagel**, **MiMo-Audio**, **GLM-Image** and the **Diffusion (DiT) image/video stack**—while also improving platform coverage (CUDA / ROCm / NPU / XPU), CI quality, and documentation.
- [2026/02] We released [0.14.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.14.0) - This is the first **stable release** of vLLM-Omni that expands Omni's diffusion / image-video generation and audio / TTS stack, improves distributed execution and memory efficiency, and broadens platform/backend coverage (GPU/ROCm/NPU/XPU). It also brings meaningful upgrades to serving APIs, profiling & benchmarking, and overall stability. Please check our latest [paper](https://arxiv.org/abs/2602.02204) for architecture design and performance results.
- [2026/01] We released [0.12.0rc1](https://github.com/vllm-project/vllm-omni/releases/tag/v0.12.0rc1) - a major RC milestone focused on maturing the diffusion stack, strengthening OpenAI-compatible serving, expanding omni-model coverage, and improving stability across platforms (GPU/NPU/ROCm).
- [2025/11] vLLM community officially released [vllm-project/vllm-omni](https://github.com/vllm-project/vllm-omni) in order to support omni-modality models serving.

---

## About

[vLLM](https://github.com/vllm-project/vllm) was originally designed to support large language models for text-based autoregressive generation tasks. vLLM-Omni is a framework that extends its support for omni-modality model inference and serving:

- **Omni-modality**: Text, image, video, and audio data processing
- **Non-autoregressive Architectures**: extend the AR support of vLLM to Diffusion Transformers (DiT) and other parallel generation models
- **Heterogeneous outputs**: from traditional text generation to multimodal outputs

<p align="center">
  <picture>
    <img alt="vllm-omni" src="https://raw.githubusercontent.com/vllm-project/vllm-omni/refs/heads/main/docs/source/architecture/omni-modality-model-architecture.png" width=55%>
  </picture>
</p>

vLLM-Omni is fast with:

- State-of-the-art AR support by leveraging efficient KV cache management from vLLM
- Pipelined stage execution overlapping for high throughput performance
- Fully disaggregation based on OmniConnector and dynamic resource allocation across stages

vLLM-Omni is flexible and easy to use with:

- Heterogeneous pipeline abstraction to manage complex model workflows
- Seamless integration with popular Hugging Face models
- Tensor, pipeline, data and expert parallelism support for distributed inference
- Streaming outputs
- OpenAI-compatible API server

vLLM-Omni seamlessly supports most popular open-source models on HuggingFace, including:

- Omni-modality models (e.g. Qwen-Omni)
- Multi-modality generation models (e.g. Qwen-Image)

## Getting Started

Visit our [documentation](https://vllm-omni.readthedocs.io/en/latest/) to learn more.

- [Installation](https://vllm-omni.readthedocs.io/en/latest/getting_started/installation/)
- [Quickstart](https://vllm-omni.readthedocs.io/en/latest/getting_started/quickstart/)
- [List of Supported Models](https://vllm-omni.readthedocs.io/en/latest/models/supported_models/)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM-Omni](https://vllm-omni.readthedocs.io/en/latest/contributing/) for how to get involved.

## Citation

If you use vLLM-Omni for your research, please cite our [paper](https://arxiv.org/abs/2602.02204):

```bibtex
@article{yin2026vllmomni,
  title={vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models},
  author={Peiqi Yin, Jiangyun Zhu, Han Gao, Chenguang Zheng, Yongxiang Huang, Taichang Zhou, Ruirui Yang, Weizhi Liu, Weiqing Chen, Canlin Guo, Didan Deng, Zifeng Mo, Cong Wang, James Cheng, Roger Wang, Hongsheng Liu},
  journal={arXiv preprint arXiv:2602.02204},
  year={2026}
}
```

## Join the Community
Feel free to ask questions, provide feedbacks and discuss with fellow users of vLLM-Omni in `#sig-omni` slack channel at [slack.vllm.ai](https://slack.vllm.ai) or vLLM user forum at [discuss.vllm.ai](https://discuss.vllm.ai).

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=vllm-project/vllm-omni&type=date&legend=top-left)](https://www.star-history.com/#vllm-project/vllm-omni&type=date&legend=top-left)

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.
