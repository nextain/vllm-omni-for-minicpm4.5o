# vllm-omni — project understanding

vllm-omni 의 *공식 contract* 추출. 이 file 의 source 가 변경되면 (upstream contributing doc 업데이트) 재 bootstrap.

**Bootstrap date**: 2026-04-28
**Upstream HEAD reference**: vllm-project/vllm-omni main (대조 시점 기록)

---

## 1. PR Template (`.github/PULL_REQUEST_TEMPLATE.md`)

필수 섹션 (PR description 에 포함되어야):
- **Purpose**
- **Test Plan**
- **Test Result**

Checklist (체크 또는 명시):
- [ ] PR purpose with linked issue
- [ ] Test plan + scripts/commands (또는 *no test 사유 명시*)
- [ ] Test results (before/after, e2e)
- [ ] Documentation update (e.g., `supported_models.md` for new model)
- [ ] Release notes (optional)

명시 instruction: *"BEFORE SUBMITTING, PLEASE READ https://github.com/vllm-project/vllm-omni/blob/main/CONTRIBUTING.md"*

---

## 2. Model 추가 가이드 (`docs/contributing/model/adding_omni_model.md`) 핵심

### 2.1 Directory Structure (필수)

```
vllm_omni/model_executor/models/
└── <model_name>/
    ├── __init__.py               # Exports main model class
    ├── <model>.py                # Main unified model class (orchestrator)
    ├── <model>_<stage1>.py       # Stage 1 (e.g., thinker)
    ├── <model>_<stage2>.py       # Stage 2 (e.g., talker)
    └── <model>_<stage3>.py       # Stage 3 (e.g., code2wav)

vllm_omni/model_executor/stage_input_processors/
└── <model_name>.py               # Stage transition processors

vllm_omni/model_executor/stage_configs/
└── <model_name>.yaml             # Stage configuration
```

### 2.2 3-Stage Pipeline 표준

대표 예 (Qwen3-Omni):
- **Thinker**: multimodal understanding → text generation
- **Talker**: text embeddings → RVQ codec codes
- **Code2Wav**: RVQ codes → audio waveform

### 2.3 Stage Config (YAML) Key Fields

- `model_stage` — "thinker" / "talker" / "code2wav"
- `model_arch` — registry 의 architecture 이름과 일치 must
- `engine_input_source` — 이전 stage 의 ID list
- `custom_process_input_func` — stage_input_processors 의 transition 함수
- `final_output` / `final_output_type`

### 2.4 Model Registration

`vllm_omni/model_executor/models/registry.py` 에 추가:

```python
"YourModelForConditionalGeneration": (
    "your_model_name",        # directory
    "your_model",             # module file
    "YourModelForConditionalGeneration",  # class
),
```

Registry = lazy loading. 모델은 필요시 import.

### 2.5 Stage Input Processors

Output 에서 Input 으로 변환하는 함수. orchestrator 가 stage 완료 시 자동 호출.

Inputs:
- `stage_list` — 모든 stage 객체
- `engine_input_source` — 소스 stage IDs
- `prompt` — 원래 prompt
- `requires_multimodal_data`

Output: `list[OmniTokensPrompt]`

`OmniTokensPrompt` 구성:
- `prompt_token_ids` — token IDs
- `additional_information` — Dict[str, Any] — embeddings/hidden states 등 metadata
- `multi_modal_data`

### 2.6 Testing

테스트 위치 패턴:
- `tests/e2e/offline_inference/test_<model>.py`
- `tests/model_executor/models/<model>/`

CI 용 stage config (load_format: dummy 등) 별도 권장.

### 2.7 Recipe (별도 repo)

vllm-project/recipes 에 model recipe 추가. 본 PR scope 외 (post-merge 별도 PR).

---

## 3. Commit / PR title convention

최근 closed PR titles 의 prefix 패턴:
- `[Model]` — 새 model 추가
- `[Bugfix]` — bug fix
- `[Refactor]` — refactor
- `[Feature]` — 새 기능
- `[Docs]` — 문서
- `[Chore]` — 잡일
- `[CI]` — CI fix
- `[NPU]`, `[XPU]`, `[MUSA]` — hardware-specific
- `[Config Refactor]`, `[Perf]`, `[BugFix]` 등

명시 패턴 예:
- `[Model] Cheers UMM model support`
- `[Bugfix] qwen3_tts: build speaker_encoder in __init__ so load_format: dummy works`
- `[Refactor] Centralize stage sampling params resolution`

**우리 fork 의 commit message 형식**: `feat(minicpm-o):`, `refactor(minicpm-o):` 같은 conventional-commits — vllm-omni 의 `[TAG]` 형식과 *다름*. PR 발송 시 변환 필요.

---

## 4. Sibling Model Reference

### 4.1 Qwen3-Omni (가장 가까운 reference)

- 3-stage: Thinker / Talker / Code2Wav
- Multi-RVQ codec (num_vq=8) — *우리 MiniCPM-o 는 num_vq=1*
- `vllm_omni/model_executor/models/qwen3_omni/`
- Stage config: `vllm_omni/model_executor/stage_configs/qwen3_omni_moe.yaml`

### 4.2 MIMO-Audio

- 3-stage similar
- `vllm_omni/model_executor/models/mimo_audio/`

### 4.3 Stage transition 차이점

- MiniCPM-o 의 `_find_tts_bound()` — TTS token boundary 별도. *우리만의 helper*. Qwen3-Omni 는 full sequence 사용.
- num_vq=1 (MiniCPM-o) vs num_vq=8 (Qwen3-Omni) — codec token shape 차이.

---

## 5. CONTRIBUTING.md

`/var/home/luke/alpha-adk/projects/vllm-omni/CONTRIBUTING.md` 가 3 lines 만 — link only:
> You may find information about contributing to vLLM-Omni on [Contributing](https://vllm-omni.readthedocs.io/en/latest/contributing/)

→ readthedocs 링크가 실제 contribution 가이드. `docs/contributing/README.md` 가 그 mirror.

---

## 6. CI / Test 기대

`docs/contributing/ci/tests_style/` (검증 필요) — test file 의 style/위치 가이드.

CI bot 자동 review:
- **codex bot** (chatgpt-codex-connector) — 자동 P1/P2 등급 review. *PR 발송 즉시 reaction*.
- 우리가 받은 codex P1 사례:
  - `left_context_size` pass-through 누락 (async_chunk overlap)
  - `minicpmo.yaml` single-GPU 호환 안됨
  - `OmniVoiceModel` registry 누락

---

## 7. Maintainer / Reviewer 정보

PR #2487 review 한 사람들:
- `hsliuustc0106` (collaborator) — direct technical review
- `chatgpt-codex-connector[bot]` — automated review
- `ZeldaHuang` (Ziming Huang) — *requested reviewer (responded 안함)*
- `linyueqian` (Yueqian Lin) — *requested reviewer (responded 안함)*

Issue #1182 (Allyyi assigned) 코멘트한 사람:
- `david6666666` (collaborator) — 일반 가이드
- `wtomin` (collaborator) — diffusion 관련
- `Allyyi` — main contributor (issue assignee)

---

## 8. 우리 fork 가 알아야 하는 *project-stage* 컨텍스트

- vllm-omni 는 *active development* (~30+ closed PRs / 4-5일)
- *multiple model additions in flight* (UMM, DreamID-Omni, hunyuanvideo, MiMo-V2.5-ASR 등)
- maintainer 용량 한정 — short, decisive review (PR #2487 의 `hsliuustc0106` 도 두 줄)
- **AI-tooled PR 에 대한 community sensitivity** — 명시 정책 없음, 그러나 review tone 에서 detect 가능
- Allyyi 가 #1182 main, 우리는 contribute partner. 별도 PR 시 *parallel duplicate* 위험.
