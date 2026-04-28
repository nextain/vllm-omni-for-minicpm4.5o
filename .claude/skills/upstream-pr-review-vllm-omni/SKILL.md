---
name: upstream-pr-review-vllm-omni
extends: upstream-pr-review
description: vllm-omni-specific lens for upstream PR review
---

# vllm-omni upstream PR review extension

generic `upstream-pr-review` (Layer 1) 위에 *vllm-omni-specific lens* 추가.

## Sources

- **`project-understanding.md`** — vllm-omni 의 공식 contract:
  - PR template (`.github/PULL_REQUEST_TEMPLATE.md`)
  - CONTRIBUTING + `docs/contributing/`
  - `docs/contributing/model/adding_omni_model.md` (model 추가 가이드)
  - 최근 merged PR 의 commit/title convention
  - sibling model layout (`qwen3_omni`, `mimo_audio` 등)

- **`ai-slop-rejections.md`** — closed PR 의 maintainer reject quotes:
  - PR #2487 (우리 fork) 의 `hsliuustc0106` + codex bot 피드백
  - 다른 contributor 의 AI-related closed PRs (확인 필요)
  - **verbatim, NO rule extraction**

- **`project-rubric.yaml`** — 위에서 *human-curated* 추출된 vllm-omni-specific IDs.

- **`fork-noise-paths.yaml`** — 이 fork 의 fork-internal noise file paths (Layer 1 의 SCOPE-3 가 참조).

## Audit

Layer 1 의 `workflows/audit.md` 를 사용. 이 skill 은 *input source 만 추가*.

호출 예:
```
/upstream-pr-review audit --target upstream/main --head HEAD
```

## Maintenance

- `ai-slop-rejections.md` 에 새 reject 받으면 verbatim append. 자동 rule X.
- `project-rubric.yaml` 업데이트는 *반복 확인된 pattern* 만 사용자 수동.
- upstream contributing doc 변경 시 `project-understanding.md` re-bootstrap.
