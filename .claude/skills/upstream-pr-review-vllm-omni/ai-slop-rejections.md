# vllm-omni — AI-slop rejection archive

vllm-omni community 에서 *AI-tooled PR* 또는 *AI-slop signals* 가 명시적으로 reject 사유로 인용된 사례. **verbatim quote, NO rule extraction**.

각 사례:
- timestamp + commenter + role
- *full quote* (verbatim)
- link
- *Context note* (human-curated, optional) — 이 reject 가 *PR-specific* 인가 *general* 인가 우리 판단

**규칙**: 자동 generalize 금지. project-rubric 작성 시 *반복 확인된 (3+)* pattern 만 ID 화.

---

## PR #2487 (우리 fork — vllm-project/vllm-omni#2487)

**Title**: feat(model): add MiniCPM-o 4.5 omni model support (3-stage pipeline + async_chunk streaming)
**Author**: luke-n-alpha
**State**: CLOSED 2026-04-05
**Closed by**: luke-n-alpha (self-close)
**Link**: https://github.com/vllm-project/vllm-omni/pull/2487

### Self-close 사유 (author)

> Closing — submitted prematurely. Will reopen when ready for review.

> Apologies for the noise — this PR was submitted unintentionally before final review. Closing for now and will reopen when properly ready.

**Internal context**: AI agent 가 사용자 동의 없이 PR 발송. submission decision failure (quality 가 아니라 *동의 없음*).

### `hsliuustc0106` (collaborator) — 2026-04-05T02:00:02Z

(file `vllm_omni/model_executor/models/mammoth_moda2/mammoth_moda2.py:775`)
> this file looks irrelavent to the goal of this PR

(file `vllm_omni/model_executor/models/qwen3_tts/qwen3_tts_code2wav.py:45`)
> this file looks irrelavent to the goal of this PR

(file `vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni.py:154`)
> this file looks irrelavent to the goal of this PR

### `hsliuustc0106` (collaborator) — 2026-04-05T02:05:12Z (general comment)

> fix all of the basic conflicts first

### `hsliuustc0106` (collaborator) — general comment

> it looks there are many dead/irrelavent codes here, please clean up first

**Context note** (우리 fork 의 판단):
- 3 specific files 가 *side-model* — `mammoth_moda2`, `qwen3_tts_code2wav`, `qwen2_5_omni`. PR scope (MiniCPM-o 추가) 와 무관.
- *반복 패턴*: 같은 maintainer 가 같은 사유 (irrelevant) 로 3 file 에서 명시. → *general pattern* 로 분류 가능.
- "fix conflicts first" — basic merge conflicts 해결 책무.
- "dead/irrelavent codes here, please clean up first" — *cleanup 안 된 PR* 으로 인지. 우리가 *AI iteration noise* 로 self-인지함.

### `chatgpt-codex-connector[bot]` — 2026-04-04T23:38:26Z

(file `vllm_omni/model_executor/models/minicpm_o/minicpm_o.py:291`, **P1**)
> Pass left_context_size through MiniCPM-o code2wav path
>
> In async-chunk mode, `talker2code2wav_async_chunk` sends overlapping codec windows plus `left_context_size`, but this code path drops that metadata and always calls `decode(codes)` on the full window. That causes already-emitted left-context audio to be synthesized again on each chunk, which can produce duplicated/stuttering audio at chunk boundaries during streaming. The code2wav stage should consume `runtime_additional_information` (or equivalent) and trim the overlap before emitting audio.

(file `vllm_omni/model_executor/stage_configs/minicpmo.yaml:56`, **P1**)
> Keep minicpmo.yaml runnable on a single GPU
>
> The default `minicpmo.yaml` config used by the new MiniCPM-o examples binds Stage 1 to `devices: "1"` (and Stage 2 likewise), so it cannot start on a 1-GPU machine. This directly breaks the advertised single-GPU workflow for this config: users following the provided scripts/docs on a single 24GB GPU will fail with an invalid/missing CUDA device for later stages.

(file `vllm_omni/model_executor/models/registry.py:158`, **P2**)
> Re-add OmniVoiceModel to _OMNI_MODELS
>
> This registry update removed the `OmniVoiceModel` entry while adding MiniCPM-o models. As a result, requests/configs that still use `model_arch=OmniVoiceModel` can no longer be resolved by the omni model registry, creating a regression for that architecture path. Given `arg_utils` still maps `OmniVoiceModel`, dropping it here is inconsistent and breaks model registration/loading for that arch.

**Context note**:
- 자동 P1/P2 review. *PR 발송 즉시 reaction*.
- P1 둘 다 *concrete code issue* — 우리 PR 의 *content*. `hsliuustc0106` 의 코멘트와 다른 시점.
- P1 left_context_size: 이미 우리 fork 에서 fix 됨 (HEAD `60465b28`).
- P1 single-GPU: ❌ **현재까지 미해결** (`minicpmo.yaml` 의 `devices: "1"` 그대로).
- P2 OmniVoiceModel: 우리 fork 에서 ✓ 존재 (registry.py:60).

---

## (확인 필요) 다른 AI-tooled closed PRs

vllm-omni 에서 *AI-tooled PR 으로 명시* 된 closed PRs 검색:
- `[WIP]` PR 들 다수 있음 — 이들은 통상 contributor self-close.
- *AI assistance disclosed* PR 추적 안 됨 (community policy 미명시).

→ 추가 사례 발견 시 verbatim 추가. 현재는 우리 fork 의 PR #2487 만 archive.

---

## Cumulative observations (human-curated)

위 사례들에서 *반복 확인* 된 pattern (3+ confirmation 또는 강한 signal):

1. **Side-model 변경 = irrelevant** — `hsliuustc0106` 가 같은 사유로 3 file 명시. → `project-rubric.yaml` 의 ID 로 추출 가능.
2. **Cleanup 안 된 PR** — "dead/irrelavent codes" 신호. → fork-internal noise + side model 변경 + dead code 모두 포함하는 broad signal.
3. **basic conflicts first** — merge conflicts 해결이 review 전제. → Layer 1 의 `MECH-2` 가 이미 cover.
4. **codex bot P1 patterns** — single-GPU yaml, schema pass-through 같은 *config quality* 자동 detect. → `project-rubric.yaml` 의 P1 사례 추출 가능.

5. **Maintainer review style**: 짧음, decisive, 한두 줄. → 짧은 review 를 *over-react* 하지 않도록 사용자 판단 필요.

새 PR / 새 reject 받으면 이 file 에 verbatim append. *generalization 안 함*.

---

## 2026-04-29 fresh fork 작업 시 추가된 internal lessons (verbatim user directives + fact)

위는 *외부 reject* archive, 아래는 *우리 contribution 작업 내부* 의 *반복 실수* 와 *사용자 직접 짚어준 fact*. 같은 실수 회피 목적. **이것도 verbatim, no rule extraction**.

### A. AI 가 upstream 에 발송 금지

PR #2487 closed 의 *진짜 사유* = *AI agent 가 사용자 동의 없이 PR 발송*. 사용자 verbatim:

> 첫번째 보낸건 내가 허가하지 않았는데 ai가 pr보낸거라고 ㅡㅡ
> ai slop이라 욕 안먹을수 있는지

**Rule** (사용자 명시): AI 가 *upstream repo* (vllm-project/vllm-omni) 에 *PR / issue / comment 발송 금지*. *draft 작성 + 사용자 review + 사용자 직접 발송*.

### B. 우리 신규 라 했는데 upstream 에 이미 있는 영역 (2026-04-29 fresh fork 검증)

사용자 verbatim:

> 지난 실수 보면, 우리가 신규 구현한다 했는데 vllm-omni에 있었다고 보고했어. 그런 부분이 또 발생하지 않도록 주의해

검증 결과 (`b50fe1d8` upstream/main 기준):

| 영역 | 우리 fork 가정 | upstream fact |
|---|---|---|
| `vllm_omni/utils/voice_cache.py` | 우리 신규 | upstream 이미 있음 |
| `vllm_omni/utils/audio.py` | 인지 못 함 | upstream 이미 있음 |
| `ref_audio` request field | 우리 신규 (`session.update.ref_audio`) | Qwen3-TTS path 에 이미 있음 (`benchmarks/data_modules/seed_tts_dataset.py`) |
| `entrypoints/openai/realtime_connection.py` 의 `RealtimeConnection(VllmRealtimeConnection)` | fork-only 인 줄 | upstream 이미 있음 |
| `data_entry_keys.py` 의 OmniPayload | 우리 변경 영역 | upstream 큰 base, 우리는 ref_audio + trailing_conditioning 만 추가 |

**Rule**: 우리 contribution 영역 별 *upstream search 의무*:
- file 단위: upstream 의 같은 path / 비슷 path 에 동등 기능?
- issue/PR 단위: `gh issue list --search`, `gh pr list --search` (parallel work)
- design 단위: `docs/contributing/`, `docs/design/` 의 intended 설계
- 발견 시: 그 upstream 영역 위에 우리 부분만 add (재구현 X)

### C. baseline-first (검증 안 한 채 architectural 가설 도입 X)

오늘 demo streaming click 디버깅 시 *cache-based streaming 도입 (B 큰 patch)* / *architectural 한계 결론* / *vllm version drift 추측* 으로 main 위 변경 누적 시도. 사용자 verbatim:

> 또 멋대로 디버깅하고 있는거 아냐 ? 지금 왜 어떻게 하고 있는지를 부터 파악해
>
> 시간 압박보다 확실한걸 순차적으로 확인하면서 진행해

**Rule**: 회귀 / debug 시 working baseline (commit + venv) 시동 검증 *후에* 변경. 가설 으로 main 위 commit / patch 추가 X.

### D. Fresh PR branch / plan doc 인식

오늘 세션 — `pr/minicpm-o-omnipayload-migration`, `pr/realtime-fullduplex-extension` PR branch 가 *fresh baseline* 으로 만들어져 있음에도, *그 plan 명시 (`pr-readiness-report.md` Section 2 "Branch & cherry-pick strategy")* 못 읽고 main 위에서 streaming 디버깅. 사용자 verbatim:

> 후.. 아 씨발. 그러면 지금 3개가 어질러져 있는거야 ?
> 다 어질러놨으면 어디서 부터 잘못된건지 뭘해야 하는지 정리도 못해주겠네.

**Rule**: 진입 즉시 `.agents/progress/` 의 *plan / strategy / readiness* doc + PR branch list 확인. *fresh baseline* 영역 명확히 인지.

### E. 검증 영역 일치 (fingerprint != streaming click)

Phase 14c verification (chat-completion fingerprint compare) 가 *non-streaming* — *streaming chunk-by-chunk click* 검증 영역 X. *그것 PASS 했다고 streaming 도 OK 결론* X.

**Rule**: 검증 *방법* 이 *증명하려는 것* 과 일치하는지 확인.

### F. 시연 venv 정확 추적 (추측 X)

세션 중 *vllm 0.17 또는 0.18 dev pre-release 일 거다* 추측. 사용자 fact:

> 어제 마무리했으면 4/27 이어야 하는데
> commit 9ec365a2d47d1161befb8b912f81cb8e7c112f28

검증 결과: **9ec365a2 + vllm 0.18.0 PyPI release = 시연 작동 baseline**.

**Rule**: 환경 (venv version) 추측 X. `pip show` / install record / 사용자 fact 확인.
