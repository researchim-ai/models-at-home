# Models at Home

## Adding post-training algorithms

Work from the repository root with the Studio development environment active.
Read [the module map](docs/MODULES.md) and [the extension contract](docs/POSTTRAINING.md).

1. Inspect `python -m backend.services.posttraining list --json`. Reuse an existing ID when modifying an existing method.
2. For a new policy run `python -m backend.services.posttraining new my_method --label "My Method"`. Substitute the desired ID and label. Keep the generated test, module and registration together.
3. Edit `backend/services/posttraining/algorithms/my_method.py`. Replace the starter math, both descriptions, the bilingual Guide (use, experiment, diagnostic and formula) and the notebook example. Select a supported base. Use `advantage` for group scores or `loss_factory` for a differentiable loss. Increment `version` when changing the math of an existing extension.
4. Keep heavy imports inside functions. Keep the implementation self-contained so exported notebooks include it. If extra modules are necessary, include them in the notebook bundle and test the exported imports.
5. Update `backend/tests/test_objective_my_method.py` with independently computed expected values, ties and edge cases. Run `python -m backend.services.posttraining check my_method` and `python -m pytest -q backend/tests/test_pipeline_export.py`. For an offline LoRA training and resume check run `python scripts/smoke-native-text-resume.py --cpu --algorithm my_method`.
6. Report the exact checks performed. Distinguish CPU checks, CUDA runs, VLM training and Unsloth. A working template does not establish that a paper has been reproduced.

Both UI selectors, native workers and notebook export share the registry. Avoid hardcoded UI options. Never load arbitrary Python paths from API requests. A method requiring a critic, new rollout strategy or different dataset format needs explicit trainer support beyond the objective hooks.

## Adding scalar rewards

Run `python -m backend.services.rewards list --json` to inspect installed Python extensions.
Use `python -m backend.services.rewards new my_reward --label "My reward"`.
Keep the generated module, registration and test together. Implement `score(answer, reference)`
with a finite scalar return value, update the numerical tests and increment `VERSION` when changing scoring.
Run `python -m backend.services.rewards check my_reward`. Restart the backend and test both modalities in Reward Lab.
The extension receives text even for VLM. Never accept executable module paths from API clients.
