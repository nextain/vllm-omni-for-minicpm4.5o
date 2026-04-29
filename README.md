# nextain/vllm-omni-for-minicpm4.5o — MiniCPM-o 4.5 Contribution Fork

> 🌐 **English** · [한국어](./README.ko.md)

> **Fork notice**
>
> This is a contribution-staging fork of [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni).
> It is not a maintained release of vllm-omni; it carries one work-in-progress
> contribution and is meant to be reviewed before opening a PR.
>
> - **Upstream base**: commit `b50fe1d8` (2026-04-28, *[Bugfix][CI] fix file name too long error in Omni · Doc Test with H100* #3209)
> - **Local commits**: 10 ahead of `b50fe1d8`, none pushed back to upstream yet
> - **Status**: under review, not yet sent to `vllm-project/vllm-omni`
>
> **Purpose** (two parallel goals):
>
> 1. **Upstream contribution** — add MiniCPM-o 4.5 omni model support
>    (Thinker / Talker / Code2Wav 3-stage architecture, full-duplex
>    `/v1/realtime`, audio reference voice cloning) to upstream vllm-omni.
> 2. **AI-driven open-source contribution experiment** — the entire
>    contribution workflow (code, tests, gap analysis, adversarial review,
>    PR-readiness reporting) is driven by an AI coding agent (Claude Code)
>    operating from progress documents in `.agents/`. Each external git
>    action is gated on explicit user approval; the AI never sends to
>    upstream/external repos on its own.
>
> **Review tooling**: `.claude/skills/upstream-pr-review-vllm-omni/` is a
> Layer-2 review skill (extends the alpha-adk-level Layer-1 generic
> upstream-pr-review skill). It encodes the verbatim reject signals from
> previous PR #2487 (`hsliuustc0106` and the codex bot) and the
> `adding_omni_model.md` contract into a 9-ID rubric, used to self-audit
> our PR scope before submission. Defensively kept on disk but
> `.gitignore`d so it never reaches the upstream PR. See
> `.agents/progress/2026-04-29-pr-readiness-report.md` Section 2 for the
> rubric matrix and the live audit result.
>
> **Context layout**:
>
> ```
> .agents/progress/         (gitignored, fork-internal AI work surface)
>   2026-04-29-baseline-recovery.md          working baseline + how it was
>                                            re-pinned (9ec365a2 + vllm 0.18.0)
>   2026-04-29-upstream-gap-analysis.md      upstream gap (304 commits,
>                                            +121,800 / −27,498 lines)
>                                            and our 119 fork-only commits
>                                            classified by port form
>   2026-04-29-issue-cache-based-streaming.md cache-based Code2Wav streaming
>                                            patch plan (commits 2d46ae14 +
>                                            7da448da)
>   2026-04-29-phase-c-ref-audio-milestone.md voice-clone milestone + click
>                                            fix milestone
>   2026-04-29-pr-readiness-report.md        PR scope, adversarial-review
>                                            matrix, e2e evidence, submit
>                                            strategy, open questions for
>                                            maintainers
>   2026-04-29-development-journey.md        development history (Korean +
>                                            English dual)
>   2026-04-29-issues-plan.md                #1182 coordination plan
> .claude/skills/upstream-pr-review-vllm-omni/  (gitignored, fork-internal
>                                                Layer-2 review skill)
> .gitignore: .agents/, .users/, .claude/skills/upstream-pr-review-vllm-omni/
> ```
>
> **What changed vs upstream `b50fe1d8`** (10 commits, ~9,700 net lines added
> across 36 files):
>
> ```
>  vllm_omni/model_executor/models/minicpm_o/         Thinker/Talker/
>    __init__.py, configuration_minicpmo.py,           Code2Wav 3-stage
>    minicpm_o.py, minicpm_o_thinker.py,               model + bundled
>    minicpm_o_talker.py, minicpm_o_code2wav.py,       default speaker
>    female_spk_embedding.npy                          embedding
>  vllm_omni/model_executor/stage_configs/            24GB sync default,
>    minicpmo.yaml, minicpmo_48gb_2gpu.yaml,           48GB-2gpu sync,
>    minicpmo_async_chunk.yaml                         2-gpu streaming
>  vllm_omni/model_executor/stage_input_processors/   Talker→Code2Wav data
>    minicpm_o.py                                      flow, OmniPayload
>                                                      nested-schema, ref_audio
>                                                      extraction, cache-based
>                                                      streaming meta keys
>  vllm_omni/model_executor/models/registry.py        +5 model entries
>  vllm_omni/data_entry_keys.py                        OmniPayload.ref_audio +
>                                                      Embeddings.trailing_conditioning
>  vllm_omni/utils/ref_audio.py                        base64 WAV validator
>  vllm_omni/entrypoints/openai/realtime/              OmniRealtimeConnection
>    omni_connection.py, protocol.py                   (response.create/cancel,
>                                                      session.update.ref_audio,
>                                                      256-sample fade-in
>                                                      transient mask)
>  vllm_omni/entrypoints/openai/api_server.py          /v1/realtime route
>                                                      handler swap +
>                                                      async_chunk gate
>                                                      carve-out for omni chat
>  vllm_omni/entrypoints/openai/serving_chat.py        ref_audio sidechannel
>                                                      via chat_template_kwargs
>  docs/models/minicpm_o.md                            Model docs
>  examples/online_serving/minicpm_o/                  demo + e2e + voice
>                                                      clone + benchmarks
>  tests/model_executor/models/minicpm_o/              unit tests (3)
>  tests/e2e/offline_inference/test_minicpm_o.py       e2e smoke
>  tests/e2e/stage_configs/minicpmo_ci.yaml            single-GPU dummy CI
> ```
>
> **End-to-end verification**: 2× RTX 3090, vllm 0.19.1 (CUDA 12.8). Server
> starts in ~110s, `/v1/realtime` first event = `session.created`,
> `realtime_e2e_test.py` returns SUCCESS, `realtime_voice_clone.py`
> produces a cloned-voice WAV with a different SHA from the default voice,
> and the official MiniCPM-o demo (`MiniCPM-o-Demo-forvLLM-omni`,
> `backend=vllm_omni` mode) runs full-duplex audio with audible voice
> cloning.

> **Lessons learned**
>
> Two patterns that crystallised across the previous fork
> (`nextain/vllm-omni-old-works`, ~119 fork-only commits) and this fresh
> contribution staging:
>
> 1. **Working without explicit upstream coordination makes it hard to keep
>    pace with upstream version bumps.** Once the parallel fork accumulates
>    a few hundred commits without buy-in, an upstream version bump
>    (vllm 0.17 → 0.18 entrypoints refactor; the OmniPayload nested-schema
>    migration) cascades into broken-state maintenance work — partial
>    migration, hidden dual-feature reimplementations (we re-did
>    `voice_cache.py`, `audio.py`, `realtime_connection.py`, the `ref_audio`
>    request field, the OmniPayload base — all already present upstream),
>    venv version drift, etc. Coordinating with the parallel work (#1182)
>    or filing scoping issues from day one would have removed most of that
>    re-work cost.
> 2. **After many iterations on a dirty fork to land a working version,
>    re-clone fresh upstream and port the minimum delta.** Rather than
>    cleaning a fork that grew through many false starts, the cheaper path
>    is: pull the latest upstream into a brand-new clone, port only the
>    code the contribution genuinely needs (what shrunk our 119 fork-only
>    commits + many adjacencies down to 10 well-named commits and ~9,700
>    net lines on top of `b50fe1d8`), and use that as the PR submission
>    surface. The dirty fork stays as a baseline reference (here renamed
>    to `nextain/vllm-omni-old-works`).

---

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
- [2026/02] We released [0.14.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.14.0) - This is the first **stable release** of vLLM-Omni that expands Omni’s diffusion / image-video generation and audio / TTS stack, improves distributed execution and memory efficiency, and broadens platform/backend coverage (GPU/ROCm/NPU/XPU). It also brings meaningful upgrades to serving APIs, profiling & benchmarking, and overall stability. Please check our latest [paper](https://arxiv.org/abs/2602.02204) for architecture design and performance results.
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
