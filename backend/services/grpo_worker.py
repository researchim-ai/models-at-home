"""Bridge Studio's config-file protocol to the legacy GRPO JSON CLI."""
import argparse
import json
import runpy
import sys
from pathlib import Path

# Direct script launches put services/ before the Hugging Face datasets package.
if __name__ == '__main__' and sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    config["ui_run_dir"] = str(config_path.parent)
    if config.get('llm_grpo_worker_version') == 1:
        from backend.services.accelerators.runtime import prepare_worker
        prepare_worker(config, return_logits=True)
        from backend.services.llm_native_trainer import NativeLLMTrainer
        from homellm.training.vlm_common import MetricsLogger
        metrics=MetricsLogger(config_path.parent/'metrics.json')
        try:
            NativeLLMTrainer(config,metrics).train()
        except Exception as exc:
            import traceback
            metrics.update(status='error',error=str(exc)+'\n'+traceback.format_exc())
            raise
        return
    if config.get("training_backend") == "unsloth":
        raise RuntimeError('Legacy Unsloth GRPO configs are unsupported; start a new native GRPO run in Studio')

    if config.get("training_backend") != "unsloth" and config.get("grpo_algorithm") == "dr_grpo":
        config["grpo_algorithm"] = "drgrpo"
    # The original CLI only accepts --config_json, not --config <filename>.
    # Assigning argv in-process also avoids OS command-line length limits.
    sys.path.insert(0, str(Path.cwd()))
    sys.argv = ["homellm.training.rl.train_rl", "--config_json", json.dumps(config)]
    runpy.run_module("homellm.training.rl.train_rl", run_name="__main__")


if __name__ == "__main__":
    main()
