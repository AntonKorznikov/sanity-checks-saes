import json

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

import sae_bench.custom_saes.base_sae as base_sae


class TopKSAE(base_sae.BaseSAE):
    threshold: torch.Tensor
    k: torch.Tensor

    def __init__(
        self,
        d_in: int,
        d_sae: int,
        k: int,
        model_name: str,
        hook_layer: int,
        device: torch.device,
        dtype: torch.dtype,
        use_threshold: bool = False,
        hook_name: str | None = None,
    ):
        hook_name = hook_name or f"blocks.{hook_layer}.hook_resid_post"
        super().__init__(d_in, d_sae, model_name, hook_layer, device, dtype, hook_name)

        assert isinstance(k, int) and k > 0
        self.register_buffer("k", torch.tensor(k, dtype=torch.int, device=device))

        self.use_threshold = use_threshold
        if use_threshold:
            # Optional global threshold to use during inference. Must be positive.
            self.register_buffer(
                "threshold", torch.tensor(-1.0, dtype=dtype, device=device)
            )

    def encode(self, x: torch.Tensor):
        """Note: x can be either shape (B, F) or (B, L, F)"""
        post_relu_feat_acts_BF = nn.functional.relu(
            (x - self.b_dec) @ self.W_enc + self.b_enc
        )

        if self.use_threshold:
            if self.threshold < 0:
                raise ValueError(
                    "Threshold is not set. The threshold must be set to use it during inference"
                )
            encoded_acts_BF = post_relu_feat_acts_BF * (
                post_relu_feat_acts_BF > self.threshold
            )
            return encoded_acts_BF

        post_topk = post_relu_feat_acts_BF.topk(self.k, sorted=False, dim=-1)  # type: ignore

        tops_acts_BK = post_topk.values
        top_indices_BK = post_topk.indices

        buffer_BF = torch.zeros_like(post_relu_feat_acts_BF)
        encoded_acts_BF = buffer_BF.scatter_(
            dim=-1, index=top_indices_BK, src=tops_acts_BK
        )
        return encoded_acts_BF

    def decode(self, feature_acts: torch.Tensor):
        return (feature_acts @ self.W_dec) + self.b_dec

    def forward(self, x: torch.Tensor):
        x = self.encode(x)
        recon = self.decode(x)
        return recon
    
    @torch.no_grad()
    def normalize_decoder(self):
        """
        Normalize decoder rows to unit norm and rescale encoder weights and encoder bias
        to approximately preserve behavior. Note: For TopK selection, exact invariance of
        indices is not guaranteed under per-feature rescaling.
        """
        original_dtype = self.W_dec.dtype
        self.to(dtype=torch.float32)

        norms = torch.norm(self.W_dec, dim=1).to(dtype=self.dtype, device=self.device)
        print("Decoder vectors are not normalized. Normalizing (TopK).")

        # Keep a quick sanity metric (not enforced)
        test_input = torch.randn(10, self.cfg.d_in).to(dtype=self.dtype, device=self.device)
        initial_output = self(test_input)

        self.W_dec.data /= norms[:, None]
        self.W_enc *= norms
        self.b_enc *= norms

        new_norms = torch.norm(self.W_dec, dim=1)
        max_norm_diff = torch.max(torch.abs(new_norms - torch.ones_like(new_norms)))
        print(f"Max difference in norms after normalization: {max_norm_diff.item()}")

        new_output = self(test_input)
        max_diff = torch.abs(initial_output - new_output).max()
        print(f"[TopK] Max difference in output after normalization: {max_diff}")

        self.to(dtype=original_dtype)


def load_dictionary_learning_topk_sae(
    repo_id: str,
    filename: str,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    layer: int | None = None,
    local_dir: str = "downloaded_saes",
    use_threshold_at_inference: bool = False,
) -> TopKSAE:
    # Accept both final and standard filenames
    assert ("ae.pt" in filename) or ("ae_final.pt" in filename)

    from sae_bench.custom_saes.sae_file_resolve import resolve_sae_artifact

    path_to_params = resolve_sae_artifact(repo_id, filename, local_dir=local_dir)

    pt_params = torch.load(path_to_params, map_location=torch.device("cpu"))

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

    k = config["trainer"]["k"]

    # Print original keys for debugging
    print("Original keys in state_dict:", pt_params.keys())

    # Map old keys to new keys
    key_mapping = {
        "encoder.weight": "W_enc",
        "decoder.weight": "W_dec",
        "encoder.bias": "b_enc",
        "bias": "b_dec",
        "k": "k",
    }

    if "threshold" in pt_params:
        if use_threshold_at_inference:
            key_mapping["threshold"] = "threshold"
        else:
            del pt_params["threshold"]

    # Create a new dictionary with renamed keys
    renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}

    # due to the way torch uses nn.Linear, we need to transpose the weight matrices
    renamed_params["W_enc"] = renamed_params["W_enc"].T
    renamed_params["W_dec"] = renamed_params["W_dec"].T

    # Print renamed keys for debugging
    print("Renamed keys in state_dict:", renamed_params.keys())

    sae = TopKSAE(
        d_in=renamed_params["b_dec"].shape[0],
        d_sae=renamed_params["b_enc"].shape[0],
        k=k,
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
        use_threshold=use_threshold_at_inference,
    )

    sae.load_state_dict(renamed_params)  # type: ignore

    sae.to(device=device, dtype=dtype)

    d_sae, d_in = sae.W_dec.data.shape

    assert d_sae >= d_in

    if config["trainer"]["trainer_class"] in ["TopKTrainer", "TopKTrainerCosReg", "TopKTrainerUnified"]:
        sae.cfg.architecture = "topk"
    else:
        raise ValueError(f"Unknown trainer class: {config['trainer']['trainer_class']}")

    # Set context_size from buffer config to match training
    if "buffer" in config and "ctx_len" in config["buffer"]:
        sae.cfg.context_size = config["buffer"]["ctx_len"]
    else:
        # Default context size if not specified
        sae.cfg.context_size = 128

    # Set prepend_bos to False to match training (remove_bos=True)
    if "buffer" in config and "remove_bos" in config["buffer"]:
        # If remove_bos=True in training, we should NOT prepend BOS in evaluation
        sae.cfg.prepend_bos = not config["buffer"]["remove_bos"]
    else:
        sae.cfg.prepend_bos = True  # Default

    normalized = sae.check_decoder_norms()
    if not normalized:
        sae.normalize_decoder()

    return sae


if __name__ == "__main__":
    repo_id = "adamkarvonen/saebench_pythia-160m-deduped_width-2pow12_date-0104"
    filename = "TopKTrainer_EleutherAI_pythia-160m-deduped_ctx1024_0104/resid_post_layer_8/trainer_20/ae.pt"
    layer = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    model_name = "EleutherAI/pythia-160m-deduped"
    hook_name = f"blocks.{layer}.hook_resid_post"

    sae = load_dictionary_learning_topk_sae(
        repo_id,
        filename,
        model_name,
        device,  # type: ignore
        dtype,
        layer=layer,
    )
    sae.test_sae(model_name)
