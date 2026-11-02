import json
import torch

import sae_bench.custom_saes.base_sae as base_sae
from sae_bench.custom_saes.relu_sae import ReluSAE


class ReLUFrequencySAE(ReluSAE):
    """
    SAE with ReLU activations trained with a target activation frequency regularizer.
    Functionally identical to ReluSAE at inference time; stored separately for clarity.
    """

    pass


def load_dictionary_learning_relu_frequency_sae(
    repo_id: str,
    filename: str,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    layer: int | None = None,
    local_dir: str = "downloaded_saes",
) -> base_sae.BaseSAE:
    from huggingface_hub import hf_hub_download

    assert "ae.pt" in filename

    path_to_params = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        force_download=False,
        local_dir=local_dir,
    )

    pt_params = torch.load(path_to_params, map_location=torch.device("cpu"))

    config_filename = filename.replace("ae.pt", "config.json")
    path_to_config = hf_hub_download(
        repo_id=repo_id,
        filename=config_filename,
        force_download=False,
        local_dir=local_dir,
    )

    with open(path_to_config) as f:
        config = json.load(f)

    if layer is not None:
        assert layer == config["trainer"]["layer"]
    else:
        layer = config["trainer"]["layer"]

    assert model_name in config["trainer"]["lm_name"]

    key_mapping = {
        "encoder.weight": "W_enc",
        "decoder.weight": "W_dec",
        "encoder.bias": "b_enc",
        "bias": "b_dec",
        "b_dec": "b_dec",
    }

    renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}
    renamed_params["W_enc"] = renamed_params["W_enc"].T
    renamed_params["W_dec"] = renamed_params["W_dec"].T

    sae = ReLUFrequencySAE(
        d_in=renamed_params["b_dec"].shape[0],
        d_sae=renamed_params["b_enc"].shape[0],
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
    )

    sae.load_state_dict(renamed_params)  # type: ignore
    sae.to(device=device, dtype=dtype)

    # Mark architecture and store target frequency if present
    sae.cfg.architecture = "relu_frequency"
    if "t_target" in config["trainer"]:
        sae.cfg.activation_fn_kwargs = {"t_target": config["trainer"]["t_target"]}

    # Ensure decoder normalization matches SAEBench expectations
    if not sae.check_decoder_norms():
        sae.normalize_decoder()

    return sae


