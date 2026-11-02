"""
Training dictionaries
"""

import json
import torch.multiprocessing as mp
import os
from queue import Empty
from typing import Optional
from contextlib import nullcontext
import io

import torch as t
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import wandb
from huggingface_hub import HfApi, create_repo

from .dictionary import AutoEncoder
from .evaluation import evaluate
from .trainers.standard import StandardTrainer


def new_wandb_process(config, log_queue, entity, project):
    wandb.init(entity=entity, project=project, config=config, name=config["wandb_name"])
    while True:
        try:
            log = log_queue.get(timeout=1)
            if log == "DONE":
                break
            wandb.log(log)
        except Empty:
            continue
    wandb.finish()


def log_stats(
    trainers,
    step: int,
    act: t.Tensor,
    activations_split_by_head: bool,
    transcoder: bool,
    log_queues: list=[],
    verbose: bool=False,
):
    with t.no_grad():
        logs = []
        # quick hack to make sure all trainers get the same x
        z = act.clone()
        for i, trainer in enumerate(trainers):
            log = {}
            act = z.clone()
            if activations_split_by_head:  # x.shape: [batch, pos, n_heads, d_head]
                act = act[..., i, :]
            if not transcoder:
                act, act_hat, f, losslog = trainer.loss(act, step=step, logging=True)

                # L0
                l0 = (f != 0).float().sum(dim=-1).mean().item()
                # fraction of variance explained
                total_variance = t.var(act, dim=0).sum()
                residual_variance = t.var(act - act_hat, dim=0).sum()
                frac_variance_explained = 1 - residual_variance / total_variance
                log[f"frac_variance_explained"] = frac_variance_explained.item()
            else:  # transcoder
                x, x_hat, f, losslog = trainer.loss(act, step=step, logging=True)

                # L0
                l0 = (f != 0).float().sum(dim=-1).mean().item()

            if verbose and not transcoder:
                print(f"Step {step}: L0 = {l0}, frac_variance_explained = {frac_variance_explained}")

            # log parameters from training
            log.update({f"{k}": v.cpu().item() if isinstance(v, t.Tensor) else v for k, v in losslog.items()})
            log[f"l0"] = l0
            trainer_log = trainer.get_logging_parameters()
            for name, value in trainer_log.items():
                # Only log decoder cosine similarity metrics every 100 steps
                if name.startswith("decoder_cos_sim") and (step % 100 != 0):
                    continue
                if isinstance(value, t.Tensor):
                    value = value.cpu().item()
                log[f"{name}"] = value

            logs.append(log)

            if log_queues:
                log_queues[i].put(log)

        return logs

def get_norm_factor(data, steps: int) -> float:
    """Per Section 3.1, find a fixed scalar factor so activation vectors have unit mean squared norm.
    This is very helpful for hyperparameter transfer between different layers and models.
    Use more steps for more accurate results.
    https://arxiv.org/pdf/2408.05147
    
    If experiencing troubles with hyperparameter transfer between models, it may be worth instead normalizing to the square root of d_model.
    https://transformer-circuits.pub/2024/april-update/index.html#training-saes"""
    total_mean_squared_norm = 0
    count = 0

    for step, act_BD in enumerate(tqdm(data, total=steps, desc="Calculating norm factor")):
        if step > steps:
            break

        count += 1
        mean_squared_norm = t.mean(t.sum(act_BD ** 2, dim=1))
        total_mean_squared_norm += mean_squared_norm

    average_mean_squared_norm = total_mean_squared_norm / count
    norm_factor = t.sqrt(average_mean_squared_norm).item()

    print(f"Average mean squared norm: {average_mean_squared_norm}")
    print(f"Norm factor: {norm_factor}")
    
    return norm_factor



def compute_activation_stats(data, steps: int, dtype: t.dtype = t.float32) -> dict:
    """Compute mean and covariance matrix of activations over a number of batches.

    Uses an online algorithm to avoid storing all activations.
    Returns a dict with keys: 'mean' (D,), 'cov' (D, D).
    """
    count = 0
    mean = None
    M2 = None  # Sum of outer products for covariance computation

    for step, act_BD in enumerate(tqdm(data, total=steps, desc="Computing activation stats")):
        if step >= steps:
            break
        x = act_BD.to(dtype=dtype)
        if x.dim() != 2:
            x = x.reshape(-1, x.shape[-1])
        batch_n = x.shape[0]
        batch_mean = x.mean(dim=0)

        if mean is None:
            mean = batch_mean
            # For initial M2, use centered outer products within batch
            centered = x - batch_mean
            M2 = centered.T @ centered
            count = batch_n
        else:
            total_n = count + batch_n
            delta = batch_mean - mean
            # Update mean
            new_mean = mean + delta * (batch_n / total_n)
            # Update M2 with within-batch scatter plus between-batch adjustment
            centered = x - batch_mean
            M2 += centered.T @ centered
            M2 += t.outer(delta, delta) * (count * batch_n / total_n)
            mean = new_mean
            count = total_n

    # Unbiased covariance
    cov = M2 / (count - 1)
    return {"mean": mean, "cov": cov}


def trainSAE(
    data,
    trainer_configs: list[dict],
    steps: int,
    use_wandb:bool=False,
    use_tensorboard:bool=False,
    wandb_entity:str="",
    wandb_project:str="",
    save_steps:Optional[list[int]]=None,
    save_dir:Optional[str]=None,
    log_steps:Optional[int]=None,
    tensorboard_log_dir:Optional[str]=None,
    activations_split_by_head:bool=False,
    transcoder:bool=False,
    run_cfg:dict={},
    normalize_activations:bool=False,
    verbose:bool=False,
    device:str="cuda",
    autocast_dtype: t.dtype = t.float32,
    backup_steps:Optional[int]=None,
    # Hugging Face Hub settings
    hf_repo_id: Optional[str] = None,  # if provided, upload all trainers into this single repo
    hf_private: bool = False,
):
    """
    Train SAEs using the given trainers

    If normalize_activations is True, the activations will be normalized to have unit mean squared norm.
    The autoencoders weights will be scaled before saving, so the activations don't need to be scaled during inference.
    This is very helpful for hyperparameter transfer between different layers and models.

    Setting autocast_dtype to t.bfloat16 provides a significant speedup with minimal change in performance.
    """

    device_type = "cuda" if "cuda" in device else "cpu"
    autocast_context = nullcontext() if device_type == "cpu" else t.autocast(device_type=device_type, dtype=autocast_dtype)
    norm_factor = None

    trainers = []
    series_indices = []  # Optional custom indices for naming/logging
    trainer_checkpoint_intervals = []
    # Per-trainer HF repo ids (None means local-only). If a global hf_repo_id is provided,
    # all trainers upload into that repo, under subfolders named by trainer.wandb_name.
    hf_repo_ids = []
    for i, config in enumerate(trainer_configs):
        if "wandb_name" in config:
            config["wandb_name"] = f"{config['wandb_name']}_trainer_{i}"

        trainer_class = config.pop("trainer")
        checkpoint_every = config.pop("checkpoint_every", None)
        # HF repo id support (optional). If not provided, default to wandb_name.
        per_trainer_repo = config.pop("hf_repo_id", None)
        # Extract optional custom index for save dir and TB series naming
        custom_index = config.pop("trainer_index", None)

        series_indices.append(custom_index if custom_index is not None else i)

        trainer = trainer_class(**config)

        if checkpoint_every is not None:
            checkpoint_every = int(checkpoint_every)
        trainer.checkpoint_every = checkpoint_every

        trainer_checkpoint_intervals.append(checkpoint_every)
        trainers.append(trainer)
        # Resolve repo id for this trainer (global overrides per-trainer)
        resolved_repo = hf_repo_id if hf_repo_id is not None else per_trainer_repo
        if resolved_repo is None:
            # Fall back to using wandb_name (created earlier) as repo name under logged-in user
            resolved_repo = trainer.wandb_name
        hf_repo_ids.append(resolved_repo)

    wandb_processes = []
    log_queues = []
    tb_writer = None

    if use_wandb:
        # Note: If encountering wandb and CUDA related errors, try setting start method to spawn in the if __name__ == "__main__" block
        # https://docs.python.org/3/library/multiprocessing.html#multiprocessing.set_start_method
        # Everything should work fine with the default fork method but it may not be as robust
        for i, trainer in enumerate(trainers):
            log_queue = mp.Queue()
            log_queues.append(log_queue)
            wandb_config = trainer.config | run_cfg
            # Make sure wandb config doesn't contain any CUDA tensors
            wandb_config = {k: v.cpu().item() if isinstance(v, t.Tensor) else v 
                          for k, v in wandb_config.items()}
            wandb_process = mp.Process(
                target=new_wandb_process,
                args=(wandb_config, log_queue, wandb_entity, wandb_project),
            )
            wandb_process.start()
            wandb_processes.append(wandb_process)

    if use_tensorboard:
        log_dir = tensorboard_log_dir if tensorboard_log_dir is not None else os.path.join(save_dir if save_dir else ".", "tensorboard_logs")
        os.makedirs(log_dir, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=log_dir)

    # make save dirs, export config
    api = HfApi()
    # Normalize repo ids to include owner if missing (e.g., "username/random_sae")
    owner = None
    try:
        who = api.whoami()
        owner = who.get("name", None)
    except Exception:
        owner = None
    def _normalize_repo_id(rid: Optional[str]) -> Optional[str]:
        if rid is None:
            return None
        if "/" in rid:
            return rid
        if owner:
            return f"{owner}/{rid}"
        return rid
    global_repo_norm = _normalize_repo_id(hf_repo_id)
    hf_repo_ids_norm = [_normalize_repo_id(r) for r in hf_repo_ids]
    # If a global repo is provided, ensure it's created once
    if global_repo_norm is not None:
        try:
            create_repo(repo_id=global_repo_norm, repo_type="model", private=hf_private, exist_ok=True)
        except Exception as e:
            print(f"Warning: failed to ensure global HF repo '{global_repo_norm}': {e}")
    else:
        # Otherwise, ensure per-trainer repos exist
        for repo_id in hf_repo_ids_norm:
            if repo_id is not None:
                try:
                    create_repo(repo_id=repo_id, repo_type="model", private=hf_private, exist_ok=True)
                except Exception as e:
                    print(f"Warning: failed to ensure HF repo '{repo_id}': {e}")

    if save_dir is not None:
        save_dirs = [
            os.path.join(save_dir, f"trainer_{idx}") for idx in series_indices
        ]
        for trainer, dir in zip(trainers, save_dirs):
            os.makedirs(dir, exist_ok=True)
            # save config
            config = {"trainer": trainer.config}
            try:
                config["buffer"] = data.config
            except:
                pass
            with open(os.path.join(dir, "config.json"), "w") as f:
                json.dump(config, f, indent=4)

            # Save initial decoder matrix for unfrozen SAEs to enable later similarity analysis
            try:
                if hasattr(trainer, "freeze_decoder") and not trainer.freeze_decoder:
                    if hasattr(trainer, "ae") and hasattr(trainer.ae, "decoder"):
                        init_dec = trainer.ae.decoder.weight.detach().cpu().clone()
                        t.save(init_dec, os.path.join(dir, "initial_decoder.pt"))
            except Exception as e:
                print(f"Warning: failed to save initial decoder for {dir}: {e}")
    else:
        save_dirs = [None for _ in trainer_configs]

    # Upload per-trainer config.json to HF (even if not saving locally)
    for trainer, repo_id in zip(trainers, hf_repo_ids_norm):
        if repo_id is None:
            continue
        try:
            config = {"trainer": trainer.config}
            try:
                config["buffer"] = data.config
            except:
                pass
            buf = io.BytesIO(json.dumps(config, indent=4).encode("utf-8"))
            api.upload_file(
                path_or_fileobj=buf,
                path_in_repo=f"{trainer.wandb_name}/config.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Add config.json",
            )
        except Exception as e:
            print(f"Warning: failed to upload config.json to {repo_id}: {e}")

    if normalize_activations:
        norm_factor = get_norm_factor(data, steps=100)

        for trainer in trainers:
            trainer.config["norm_factor"] = norm_factor
            # Verify that all autoencoders have a scale_biases method
            trainer.ae.scale_biases(1.0)

    def save_checkpoint(trainer, dir_path, step_idx, repo_id: Optional[str]):
        # Prefer HF upload if repo_id is provided; otherwise save locally (if dir is given)
        to_hf = repo_id is not None

        if normalize_activations:
            trainer.ae.scale_biases(norm_factor)

        try:
            if to_hf:
                # Upload full SAE state_dict as a .pt file in checkpoints/
                ckpt_name = f"{trainer.wandb_name}/checkpoints/ae_{step_idx}.pt"
                buf = io.BytesIO()
                checkpoint = {k: v.cpu() for k, v in trainer.ae.state_dict().items()}
                t.save(checkpoint, buf)
                buf.seek(0)
                HfApi().upload_file(
                    path_or_fileobj=buf,
                    path_in_repo=ckpt_name,
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"Add checkpoint {step_idx}",
                )
            else:
                if dir_path is None:
                    return
                checkpoints_dir = os.path.join(dir_path, "checkpoints")
                os.makedirs(checkpoints_dir, exist_ok=True)

                checkpoint = {k: v.cpu() for k, v in trainer.ae.state_dict().items()}
                t.save(checkpoint, os.path.join(checkpoints_dir, f"ae_{step_idx}.pt"))
        finally:
            if normalize_activations:
                trainer.ae.scale_biases(1 / norm_factor)

    # Save initialization checkpoints for all trainers (always)
    for dir_path, trainer, interval, repo_id in zip(save_dirs, trainers, trainer_checkpoint_intervals, hf_repo_ids_norm):
        save_checkpoint(trainer, dir_path, "init", repo_id)

    for step, act in enumerate(tqdm(data, total=steps)):

        act = act.to(dtype=autocast_dtype)

        if normalize_activations:
            act /= norm_factor

        if step >= steps:
            break

        # logging
        if (use_wandb or verbose or use_tensorboard) and (log_steps is not None) and step % log_steps == 0:
            logs = log_stats(
                trainers, step, act, activations_split_by_head, transcoder, log_queues=log_queues, verbose=verbose
            )
            if use_tensorboard and tb_writer is not None:
                # Log per-metric dicts so all trainers appear on one plot per metric
                all_keys = set()
                for log in logs:
                    all_keys.update(log.keys())
                for key in sorted(all_keys):
                    series = {}
                    for i, log in enumerate(logs):
                        if key in log:
                            series[f"trainer_{series_indices[i]}"] = log[key]
                    if series:
                        tb_writer.add_scalars(key, series, global_step=step)

        # saving
        should_save = [False] * len(trainers)
        if save_steps is not None and step in save_steps:
            for idx in range(len(trainers)):
                should_save[idx] = True

        for idx, interval in enumerate(trainer_checkpoint_intervals):
            if interval is None or interval <= 0:
                continue
            if step > 0 and step % interval == 0:
                should_save[idx] = True

        for idx, (dir_path, trainer, repo_id) in enumerate(zip(save_dirs, trainers, hf_repo_ids_norm)):
            if not should_save[idx]:
                continue
            save_checkpoint(trainer, dir_path, step, repo_id)

        # backup
        if backup_steps is not None and step % backup_steps == 0:
            for save_dir, trainer in zip(save_dirs, trainers):
                if save_dir is None:
                    continue
                # save the current state of the trainer for resume if training is interrupted
                # this will be overwritten by the next checkpoint and at the end of training
                t.save(
                    {
                    "step": step,
                    "ae": trainer.ae.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "config": trainer.config,
                    "norm_factor": norm_factor,
                    },
                    os.path.join(save_dir, "ae.pt"),
                )

        # training
        for idx, (dir, trainer) in enumerate(zip(save_dirs, trainers)):
            with autocast_context:
                trainer.update(step, act)

            # Decoder-only periodic local snapshots are disabled when using HF uploads to ensure full SAE is saved only.

    # save final SAEs
    for save_dir, trainer, repo_id in zip(save_dirs, trainers, hf_repo_ids_norm):
        if normalize_activations:
            trainer.ae.scale_biases(norm_factor)
        final = {k: v.cpu() for k, v in trainer.ae.state_dict().items()}
        if repo_id is not None:
            try:
                buf = io.BytesIO()
                t.save(final, buf)
                buf.seek(0)
                HfApi().upload_file(
                    path_or_fileobj=buf,
                    path_in_repo=f"{trainer.wandb_name}/ae_final.pt",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message="Add final checkpoint",
                )
            except Exception as e:
                print(f"Warning: failed to upload final checkpoint to {repo_id}: {e}")
        elif save_dir is not None:
            t.save(final, os.path.join(save_dir, "ae.pt"))

    # Signal wandb processes to finish
    if use_wandb:
        for queue in log_queues:
            queue.put("DONE")
        for process in wandb_processes:
            process.join()

    if tb_writer is not None:
        tb_writer.close()
