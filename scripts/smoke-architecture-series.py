"""Offline CPU: paired graph training, held-out scores and final model reload."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(root):
    os.environ.update(
        MODELS_AT_HOME_ROOT=str(root),
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MAH_PYTHON=sys.executable,
    )
    from fastapi.testclient import TestClient
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from backend.api import app
    from backend.services.lab import model_io
    from backend.routes.lab import PROJECT_ROOT

    assert PROJECT_ROOT.resolve() == root.resolve()
    words = ["[UNK]", "[PAD]", "[EOS]", "hello", "tiny", "world"]
    tok = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token=words[0])
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token=words[0], pad_token=words[1], eos_token=words[2]
    )
    tokenizer.save_pretrained(root / "tok")
    spec = json.loads(
        (ROOT / "examples/model-builder/looped-transformer.json").read_text()
    )
    spec["max_position_embeddings"] = 128
    second = deepcopy(spec)
    loop = next(b for b in second["blocks"] if b["type"] == "loop")
    loop["params"].update(iterations=2, eval_iterations=2)
    with TestClient(app) as client:
        for kind in ("llm", "vlm", "vla"):
            for split, color in [("train", "red"), ("valid", "blue")]:
                image = root / (split + ".png")
                Image.new("RGB", (32, 32), color).save(image)
                if kind == "llm":
                    text = (
                        "hello tiny world " if split == "train" else "tiny hello world "
                    ) * 64
                elif kind == "vlm":
                    text = json.dumps(
                        dict(image=str(image), question="color?", answer=color)
                    )
                else:
                    text = json.dumps(
                        dict(
                            image=str(image),
                            instruction="move",
                            state=[0.0, 0.0],
                            actions=[[0.1, -0.1] if split == "train" else [0.2, 0.3]],
                        )
                    )
                (root / split).with_suffix(
                    ".txt" if kind == "llm" else ".jsonl"
                ).write_text((text + "\n") * 4)
            suffix = ".txt" if kind == "llm" else ".jsonl"
            payload = dict(
                dataset_path=str(root / ("train" + suffix)),
                val_data_path=str(root / ("valid" + suffix)),
                model_blueprint_spec=spec,
                batch_size=1,
                max_steps=2,
                warmup_steps=0,
                save_every=1,
                gradient_accumulation=1,
                log_every=1,
                mixed_precision="no",
                tuning_method="full",
                use_lora=False,
            )
            method = "blueprint" if kind == "llm" else "blueprint_" + kind
            if kind == "llm":
                payload.update(
                    model_type=method,
                    model_id=str(root / "tok"),
                    tokenizer_path=str(root / "tok"),
                    seq_len=32,
                    research_diagnostics=True,
                )
            else:
                payload.update(
                    architecture=method,
                    training_backend="transformers",
                    vision_image_size=32,
                    vision_patch_size=8,
                )
                if kind == "vla":
                    payload.update(
                        action_dim=2, state_dim=2, hidden_dim=32, action_horizon=1
                    )
            body = dict(
                kind=kind,
                payload=payload,
                resource="cpu",
                memory_gib=0.1,
                algorithms=[method],
                seeds=[42],
                learning_rates=[0.001],
                architectures=[dict(name="Short", blueprint=second)],
            )
            if kind == "llm" and "--arc" in sys.argv:
                body.update(
                    tasks=["arc_easy"], context_tokens=128, max_new_tokens=16, limit=1
                )
            preview = client.post("/api/lab/series", json=body)
            assert preview.is_success, preview.text
            submit = client.post("/api/lab/series", json={**body, "preview": False})
            assert (
                submit.is_success
                and submit.json()["variants"] == preview.json()["variants"]
            ), submit.text
            assert client.put("/api/lab/queue", json={"enabled": True}).is_success
            for _ in range(160):
                result = client.get(
                    "/api/lab/series/" + submit.json()["series_id"]
                ).json()
                for row in result["rows"]:
                    if row["status"] in ("error", "interrupted", "stopped"):
                        log = root / ".runs" / str(row["run_id"]) / "stderr.log"
                        raise AssertionError(
                            (row, log.read_text()[-2500:] if log.exists() else "")
                        )
                if all(row["status"] == "completed" for row in result["rows"]):
                    break
                time.sleep(1)
            else:
                raise TimeoutError(
                    [(r["kind"], r["status"], r["reason"]) for r in result["rows"]]
                )
            holdout = [s for s in result["summary"] if s["benchmark"] == "holdout"]
            scores = [s for s in holdout if s["metric"] == "loss"]
            if kind == "vla":
                mae = [s for s in holdout if s["metric"] == "action_mae"]
                assert len(mae) == 2 and all(math.isfinite(s["mean"]) for s in mae), (
                    result
                )
            assert len(scores) == 2 and all(math.isfinite(s["mean"]) for s in scores), (
                result
            )
            assert len(result["architectures"]) == 2
            deltas = [
                row["loss_delta"] for row in result["rows"] if "loss_delta" in row
            ]
            assert len(deltas) == 1 and math.isclose(
                deltas[0], scores[1]["mean"] - scores[0]["mean"]
            ), result
            if kind == "llm":
                if "--arc" in sys.argv:
                    benchmarks = [
                        row for row in result["rows"] if row["kind"] == "benchmarking"
                    ]
                    assert len(benchmarks) == 2 and all(
                        r["scores"] and not r.get("partial") for r in benchmarks
                    ), result
                    print("PASS ARC Easy smoke, one item per model", flush=True)
                for row in result["rows"]:
                    if row["kind"] != "llm":
                        continue
                    model, _, _ = model_io.load(
                        {
                            "model_path": str(
                                root / "out" / row["run_id"] / "final_model"
                            ),
                            "device": "cpu",
                        }
                    )
                    assert model.config.model_type == "homellm_blueprint"
            print("PASS", kind, scores, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mah-graph-series-") as tmp:
        run(Path(tmp))
