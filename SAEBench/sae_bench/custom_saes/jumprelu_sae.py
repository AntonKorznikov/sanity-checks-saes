import json

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

import sae_bench.custom_saes.base_sae as base_sae


class JumpReluSAE(base_sae.BaseSAE):
    def __init__(
        self,
        d_in: int,
        d_sae: int,
        model_name: str,
        hook_layer: int,
        device: torch.device,
        dtype: torch.dtype,
        hook_name: str | None = None,
    ):
        hook_name = hook_name or f"blocks.{hook_layer}.hook_resid_post"
        super().__init__(d_in, d_sae, model_name, hook_layer, device, dtype, hook_name)

        self.threshold = nn.Parameter(torch.zeros(d_sae, dtype=dtype, device=device))

    def encode(self, x: torch.Tensor):
        pre_acts = x @ self.W_enc + self.b_enc
        mask = pre_acts > self.threshold
        acts = mask * torch.nn.functional.relu(pre_acts)
        return acts

    def decode(self, feature_acts: torch.Tensor):
        return feature_acts @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        x = self.encode(x)
        recon = self.decode(x)
        return recon
    
    @torch.no_grad()
    def normalize_decoder(self):
        """
        Normalize decoder rows to unit norm and rescale encoder weights, encoder bias,
        and JumpReLU thresholds to preserve the SAE mapping. Per-feature scaling factor
        is the original decoder row norm.
        """
        original_dtype = self.W_dec.dtype
        self.to(dtype=torch.float32)
        tolerance = 1e-2

        norms = torch.norm(self.W_dec, dim=1).to(dtype=self.dtype, device=self.device)

        print("Decoder vectors are not normalized. Normalizing.")

        test_input = torch.randn(10, self.cfg.d_in).to(dtype=self.dtype, device=self.device)
        initial_output = self(test_input)

        # Normalize decoder rows
        self.W_dec.data /= norms[:, None]

        new_norms = torch.norm(self.W_dec, dim=1)
        if not torch.allclose(new_norms, torch.ones_like(new_norms), atol=tolerance):
            max_norm_diff = torch.max(torch.abs(new_norms - torch.ones_like(new_norms)))
            print(f"Max difference in norms: {max_norm_diff.item()}")
            raise ValueError("Decoder weights are not normalized after normalization")

        # Rescale encoder column i and corresponding biases/threshold by norms[i]
        self.W_enc *= norms
        self.b_enc *= norms
        self.threshold *= norms

        new_output = self(test_input)
        max_diff = torch.abs(initial_output - new_output).max()
        print(f"Max difference in output: {max_diff}")
        assert torch.allclose(initial_output, new_output, atol=tolerance)

        self.to(dtype=original_dtype)


def load_dictionary_learning_jump_relu_sae(
    repo_id: str,
    filename: str,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    layer: int | None = None,
    local_dir: str = "downloaded_saes",
) -> JumpReluSAE:
    # Accept both final and standard filenames
    assert ("ae.pt" in filename) or ("ae_final.pt" in filename)

    from sae_bench.custom_saes.sae_file_resolve import resolve_sae_artifact

    path_to_params = resolve_sae_artifact(repo_id, filename, local_dir=local_dir)

    pt_params = torch.load(path_to_params, map_location=torch.device("cpu"))

    # Some checkpoints save a wrapper dict (e.g. {"state_dict": ...})
    if isinstance(pt_params, dict) and "state_dict" in pt_params and isinstance(pt_params["state_dict"], dict):
        pt_params = pt_params["state_dict"]

    # Strip common prefixes (e.g. "sae.", "model.", "module.")
    if isinstance(pt_params, dict):
        possible_prefixes = ("sae.", "model.", "module.")
        if any(isinstance(k, str) and k.startswith(possible_prefixes) for k in pt_params.keys()):
            stripped: dict[str, torch.Tensor] = {}
            for k, v in pt_params.items():
                if not isinstance(k, str):
                    continue
                new_k = k
                for p in possible_prefixes:
                    if new_k.startswith(p):
                        new_k = new_k[len(p) :]
                stripped[new_k] = v
            pt_params = stripped

    # Support dictionary_learning style checkpoints that use nn.Linear keys.
    # These typically store:
    # - encoder.weight: (d_sae, d_in)
    # - decoder.weight: (d_in, d_sae)
    # - encoder.bias: (d_sae,)
    # - bias: (d_in,)
    if isinstance(pt_params, dict) and "b_enc" not in pt_params and "encoder.bias" in pt_params:
        key_mapping = {
            "encoder.weight": "W_enc",
            "decoder.weight": "W_dec",
            "encoder.bias": "b_enc",
            "bias": "b_dec",
            "threshold": "threshold",
        }
        renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}

        # Transpose to match BaseSAE parameter shapes.
        if "W_enc" in renamed_params:
            renamed_params["W_enc"] = renamed_params["W_enc"].T
        if "W_dec" in renamed_params:
            renamed_params["W_dec"] = renamed_params["W_dec"].T

        pt_params = renamed_params

    # Derive config filename regardless of final or standard checkpoint
    if filename.endswith("ae.pt"):
        config_filename = filename.replace("ae.pt", "config.json")
    elif filename.endswith("ae_final.pt"):
        config_filename = filename.replace("ae_final.pt", "config.json")
    else:
        # For checkpoints like checkpoints/ae_*.pt
        config_filename = "/".join(filename.split("/")[:-2]) + "/config.json"
    path_to_config = resolve_sae_artifact(repo_id, config_filename, local_dir=local_dir)

    with open(path_to_config) as f:
        config = json.load(f)

    if layer is not None:
        assert layer == config["trainer"]["layer"]
    else:
        layer = config["trainer"]["layer"]

    # Transformer lens often uses a shortened model name
    assert model_name in config["trainer"]["lm_name"]

    sae = JumpReluSAE(
        d_in=pt_params["b_dec"].shape[0],
        d_sae=pt_params["b_enc"].shape[0],
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
    )

    sae.load_state_dict(pt_params)

    sae.to(device=device, dtype=dtype)

    d_sae, d_in = sae.W_dec.data.shape

    assert d_sae >= d_in

    if config["trainer"]["trainer_class"] in ["JumpReluTrainer", "JumpReluTrainerUnified"]:
        sae.cfg.architecture = "jumprelu"
    else:
        raise ValueError(f"Unknown trainer class: {config['trainer']['trainer_class']}")

    normalized = sae.check_decoder_norms()
    if not normalized:
        sae.normalize_decoder()

    return sae


def load_gemma_scope_jumprelu_sae(
    repo_id: str,
    filename: str,
    layer: int,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    local_dir: str = "downloaded_saes",
) -> JumpReluSAE:
    path_to_params = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        force_download=False,
        local_dir=local_dir,
    )

    params = np.load(path_to_params)
    pt_params = {k: torch.from_numpy(v).cpu() for k, v in params.items()}

    d_in = params["W_enc"].shape[0]
    d_sae = params["W_enc"].shape[1]

    assert d_sae >= d_in

    sae = JumpReluSAE(d_in, d_sae, model_name, layer, device, dtype)
    sae.load_state_dict(pt_params)
    sae.to(dtype=dtype, device=device)

    sae.cfg.architecture = "jumprelu"

    normalized = sae.check_decoder_norms()
    if not normalized:
        sae.normalize_decoder()

    return sae


if __name__ == "__main__":
    repo_id = "adamkarvonen/saebench_pythia-160m-deduped_width-2pow12_date-0104"
    filename = "JumpReluTrainer_EleutherAI_pythia-160m-deduped_ctx1024_0104/resid_post_layer_8/trainer_32/ae.pt"
    layer = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    model_name = "EleutherAI/pythia-160m-deduped"
    hook_name = f"blocks.{layer}.hook_resid_post"

    sae = load_dictionary_learning_jump_relu_sae(
        repo_id,
        filename,
        model_name,
        device,  # type: ignore
        dtype,
        layer=layer,
    )
    sae.test_sae(model_name)


# Gemma-Scope Test
# if __name__ == "__main__":
# layer = 20

# repo_id = "google/gemma-scope-2b-pt-res"
# filename = f"layer_{layer}/width_16k/average_l0_71/params.npz"

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# dtype = torch.float32
# model_name = "google/gemma-2-2b"

# sae = load_gemma_scope_jumprelu_sae(repo_id, filename, layer, model_name, device, dtype)
