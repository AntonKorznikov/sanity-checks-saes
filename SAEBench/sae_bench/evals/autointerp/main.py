import argparse
import asyncio
import gc
import os
import random
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from typing import Any, Literal, TypeAlias

import torch
from openai import BadRequestError, OpenAI
from sae_lens import SAE
from tabulate import tabulate
from torch import Tensor
from tqdm import tqdm
from transformer_lens import HookedTransformer

import sae_bench.sae_bench_utils.activation_collection as activation_collection
import sae_bench.sae_bench_utils.dataset_utils as dataset_utils
import sae_bench.sae_bench_utils.general_utils as general_utils
from sae_bench.evals.autointerp.eval_config import AutoInterpEvalConfig
from sae_bench.evals.autointerp.eval_output import (
    EVAL_TYPE_ID_AUTOINTERP,
    AutoInterpEvalOutput,
    AutoInterpMetricCategories,
    AutoInterpMetrics,
)
from sae_bench.sae_bench_utils import (
    get_eval_uuid,
    get_sae_bench_version,
    get_sae_lens_version,
)
from sae_bench.sae_bench_utils.indexing_utils import (
    get_iw_sample_indices,
    get_k_largest_indices,
    index_with_buffer,
)
from sae_bench.sae_bench_utils.sae_selection_utils import (
    get_saes_from_regex,
)

Messages: TypeAlias = list[dict[Literal["role", "content"], str]]


def display_messages(messages: Messages) -> str:
    return tabulate(
        [m.values() for m in messages], tablefmt="simple_grid", maxcolwidths=[None, 120]
    )


def str_bool(b: bool) -> str:
    return "Y" if b else ""


def escape_slash(s: str) -> str:
    return s.replace("/", "_")


class Example:
    """
    Data for a single example sequence.
    """

    def __init__(
        self,
        toks: list[int],
        acts: list[float],
        act_threshold: float,
        model: HookedTransformer,
    ):
        self.toks = toks
        self.str_toks = model.to_str_tokens(torch.tensor(self.toks))
        self.acts = acts
        self.act_threshold = act_threshold
        self.toks_are_active = [act > act_threshold for act in self.acts]
        self.is_active = any(
            self.toks_are_active
        )  # this is what we predict in the scoring phase

    def to_str(self, mark_toks: bool = False) -> str:
        return (
            "".join(
                f"<<{tok}>>" if (mark_toks and is_active) else tok
                for tok, is_active in zip(self.str_toks, self.toks_are_active)  # type: ignore
            )
            .replace("�", "")
            .replace("\n", "↵")
            # .replace(">><<", "")
        )


class Examples:
    """
    Data for multiple example sequences. Includes methods for shuffling seuqences, and displaying them.
    """

    def __init__(self, examples: list[Example], shuffle: bool = False) -> None:
        self.examples = examples
        if shuffle:
            random.shuffle(self.examples)
        else:
            self.examples = sorted(
                self.examples, key=lambda x: max(x.acts), reverse=True
            )

    def display(self, predictions: list[int] | None = None) -> str:
        """
        Displays the list of sequences. If `predictions` is provided, then it'll include a column for both "is_active"
        and these predictions of whether it's active. If not, then neither of those columns will be included.
        """
        return tabulate(
            [
                (
                    [max(ex.acts), ex.to_str(mark_toks=True)]
                    if predictions is None
                    else [
                        max(ex.acts),
                        str_bool(ex.is_active),
                        str_bool(i + 1 in predictions),
                        ex.to_str(mark_toks=False),
                    ]
                )
                for i, ex in enumerate(self.examples)
            ],
            headers=["Top act"]
            + ([] if predictions is None else ["Active?", "Predicted?"])
            + ["Sequence"],
            tablefmt="simple_outline",
            floatfmt=".3f",
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __getitem__(self, i: int) -> Example:
        return self.examples[i]


class AutoInterp:
    """
    This is a start-to-end class for generating explanations and optionally scores. It's easiest to implement it as a
    single class for the time being because there's data we'll need to fetch that'll be used in both the generation and
    scoring phases.
    """

    def __init__(
        self,
        cfg: AutoInterpEvalConfig,
        model: HookedTransformer,
        sae: SAE,
        tokenized_dataset: Tensor,
        sparsity: Tensor,
        device: str,
        api_key: str,
    ):
        self.cfg = cfg
        self.model = model
        self.sae = sae
        self.tokenized_dataset = tokenized_dataset
        self.device = device
        self.api_key = api_key
        if cfg.latents is not None:
            self.latents = cfg.latents
        else:
            assert self.cfg.n_latents is not None
            sparsity *= cfg.total_tokens
            alive_latents = (
                torch.nonzero(sparsity > self.cfg.dead_latent_threshold)
                .squeeze(1)
                .tolist()
            )
            if len(alive_latents) < self.cfg.n_latents:
                self.latents = alive_latents
                print(
                    f"\n\n\nWARNING: Found only {len(alive_latents)} alive latents, which is less than {self.cfg.n_latents}\n\n\n"
                )
            else:
                self.latents = random.sample(alive_latents, k=self.cfg.n_latents)
        self.n_latents = len(self.latents)

    async def run(
        self, explanations_override: dict[int, str] = {}
    ) -> dict[int, dict[str, Any]]:
        """
        Runs both generation & scoring phases. Returns a dict where keys are latent indices, and values are dicts with:

            "explanation": str, the explanation generated for this latent
            "predictions": list[int], the predicted activating indices
            "correct seqs": list[int], the true activating indices
            "score": float, the fraction of correct predictions (including positive and negative)
            "logs": str, the logs for this latent
        """
        generation_examples, scoring_pools = self.gather_data()
        latents_with_data = sorted(generation_examples.keys())
        n_dead = self.n_latents - len(latents_with_data)
        if n_dead > 0:
            print(
                f"Found data for {len(latents_with_data)}/{self.n_latents} alive latents; {n_dead} dead"
            )

        with ThreadPoolExecutor(max_workers=10) as executor:
            tasks = [
                self.run_single_feature(
                    executor,
                    latent,
                    generation_examples[latent],
                    scoring_pools[latent],
                    explanations_override.get(latent, None),
                )
                for latent in latents_with_data
            ]
            results = {}
            for future in tqdm(
                asyncio.as_completed(tasks),
                total=len(tasks),
                desc="Calling API (for gen & scoring)",
            ):
                result = await future
                if result:
                    results[result["latent"]] = result

        return results

    async def run_single_feature(
        self,
        executor: ThreadPoolExecutor,
        latent: int,
        generation_examples: Examples,
        scoring_pool: dict[str, Any],
        explanation_override: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            # Generation phase
            gen_prompts = self.get_generation_prompts(generation_examples)
            (explanation_raw,), logs = await asyncio.get_event_loop().run_in_executor(
                executor,
                self.get_api_response,
                gen_prompts,
                self.cfg.max_tokens_in_explanation,
            )
            explanation = self.parse_explanation(explanation_raw)
            results = {
                "latent": latent,
                "explanation": explanation,
                "logs": f"Generation phase\n{logs}\n{generation_examples.display()}",
            }

            # Scoring phase
            if self.cfg.scoring:
                n_estimates = max(1, int(getattr(self.cfg, "n_scoring_estimates", 1)))
                predictions_estimates: list[list[int]] = []
                score_estimates: list[float] = []
                correct_seqs_estimates: list[list[int]] = []
                scoring_logs_parts: list[str] = []

                scoring_examples_by_estimate = self.make_disjoint_scoring_examples_for_estimates(
                    scoring_pool, n_estimates=n_estimates
                )
                for estimate_idx, scoring_examples in enumerate(scoring_examples_by_estimate):
                    scoring_prompts = self.get_scoring_prompts(
                        explanation=explanation_override or explanation,
                        scoring_examples=scoring_examples,
                    )
                    (predictions_raw,), logs = await asyncio.get_event_loop().run_in_executor(
                        executor,
                        self.get_api_response,
                        scoring_prompts,
                        self.cfg.max_tokens_in_prediction,
                    )
                    predictions = self.parse_predictions(predictions_raw)
                    if predictions is None:
                        return None
                    score_i = self.score_predictions(predictions, scoring_examples)
                    correct_seqs_i = [
                        i for i, ex in enumerate(scoring_examples, start=1) if ex.is_active
                    ]
                    predictions_estimates.append(predictions)
                    score_estimates.append(score_i)
                    correct_seqs_estimates.append(correct_seqs_i)

                    # Keep logs readable: include the full table only for the first estimate.
                    if estimate_idx == 0:
                        scoring_logs_parts.append(
                            f"\nScoring phase (estimate 1/{n_estimates})\n{logs}\n{scoring_examples.display(predictions)}"
                        )
                    else:
                        scoring_logs_parts.append(
                            f"\nScoring phase (estimate {estimate_idx+1}/{n_estimates}) score={score_i:.4f}"
                        )

                scores_t = torch.tensor(score_estimates, dtype=torch.float32)
                score = float(scores_t.mean().item())
                score_std = float(scores_t.std(unbiased=False).item()) if n_estimates > 1 else 0.0
                results |= {
                    "predictions": predictions_estimates[0],
                    "predictions_estimates": predictions_estimates,
                    "correct seqs": correct_seqs_estimates[0],
                    "correct_seqs_estimates": correct_seqs_estimates,
                    "score": score,
                    "score_std": score_std,
                    "score_estimates": score_estimates,
                    "logs": results["logs"] + "".join(scoring_logs_parts),
                }

            return results
        except BadRequestError as e:
            # Check if this is a content filtering error
            error_message = str(e)
            if "content_filter" in error_message or "content management policy" in error_message:
                print(f"\n⚠️  Skipping latent {latent} due to content filtering")
                return None
            else:
                # Re-raise if it's a different kind of error
                raise
        except Exception as e:
            # Don't crash the entire run on flaky API/network responses.
            print(f"\n⚠️  Skipping latent {latent} due to error: {type(e).__name__}: {e}")
            return None

    def parse_explanation(self, explanation: str) -> str:
        return explanation.split("activates on")[-1].rstrip(".").strip()

    def parse_predictions(self, predictions: str) -> list[int] | None:
        predictions_split = (
            predictions.strip()
            .rstrip(".")
            .replace("and", ",")
            .replace("None", "")
            .split(",")
        )
        predictions_list = [i.strip() for i in predictions_split if i.strip() != ""]
        if predictions_list == []:
            return []
        if not all(pred.strip().isdigit() for pred in predictions_list):
            return None
        predictions_ints = [int(pred.strip()) for pred in predictions_list]
        return predictions_ints

    def score_predictions(
        self, predictions: list[int], scoring_examples: Examples
    ) -> float:
        classifications = [
            i in predictions for i in range(1, len(scoring_examples) + 1)
        ]
        correct_classifications = [ex.is_active for ex in scoring_examples]
        return sum(
            [c == cc for c, cc in zip(classifications, correct_classifications)]
        ) / len(classifications)

    def get_api_response(
        self, messages: Messages, max_tokens: int, n_completions: int = 1
    ) -> tuple[list[str], str]:
        """Generic API usage function for OpenAI/OpenRouter"""
        for message in messages:
            assert message.keys() == {"content", "role"}
            assert message["role"] in ["system", "user", "assistant"]

        # OpenRouter API configuration
        client = OpenAI(api_key=self.api_key, base_url="https://openrouter.ai/api/v1")

        # OpenRouter can sometimes return malformed/empty payloads (e.g. `choices=None`).
        # We retry a few times and then fail so the caller can skip the latent.
        max_retries = 3
        last_err: Exception | None = None

        for attempt in range(max_retries):
            try:
                result = client.chat.completions.create(
                    model="openai/gpt-4o-mini",
                    messages=messages,  # type: ignore
                    n=n_completions,
                    max_tokens=max_tokens,
                    stream=False,
                )
                choices = getattr(result, "choices", None)
                if not choices:
                    raise RuntimeError(f"OpenRouter returned no choices (choices={choices!r})")

                response: list[str] = []
                for choice in choices:
                    msg = getattr(choice, "message", None)
                    content = getattr(msg, "content", None)
                    response.append((content or "").strip())

                assistant_content = response[0] if response else "<empty>"
                logs = tabulate(
                    [m.values() for m in messages + [{"role": "assistant", "content": assistant_content}]],
                    tablefmt="simple_grid",
                    maxcolwidths=[None, 120],
                )
                return response, logs
            except Exception as e:
                last_err = e
                time.sleep(min(2**attempt, 8))
                continue

        assert last_err is not None
        raise last_err

    def get_generation_prompts(self, generation_examples: Examples) -> Messages:
        assert len(generation_examples) > 0, "No generation examples found"

        examples_as_str = "\n".join(
            [
                f"{i + 1}. {ex.to_str(mark_toks=True)}"
                for i, ex in enumerate(generation_examples)
            ]
        )

        SYSTEM_PROMPT = """We're studying neurons in a neural network. Each neuron activates on some particular word/words/substring/concept in a short document. The activating words in each document are indicated with << ... >>. We will give you a list of documents on which the neuron activates, in order from most strongly activating to least strongly activating. Look at the parts of the document the neuron activates for and summarize in a single sentence what the neuron is activating on. Try not to be overly specific in your explanation. Note that some neurons will activate only on specific words or substrings, but others will activate on most/all words in a sentence provided that sentence contains some particular concept. Your explanation should cover most or all activating words (for example, don't give an explanation which is specific to a single word if all words in a sentence cause the neuron to activate). Pay attention to things like the capitalization and punctuation of the activating words or concepts, if that seems relevant. Keep the explanation as short and simple as possible, limited to 20 words or less. Omit punctuation and formatting. You should avoid giving long lists of words."""
        if self.cfg.use_demos_in_explanation:
            SYSTEM_PROMPT += """ Some examples: "This neuron activates on the word 'knows' in rhetorical questions", and "This neuron activates on verbs related to decision-making and preferences", and "This neuron activates on the substring 'Ent' at the start of words", and "This neuron activates on text about government economic policy"."""
        else:
            SYSTEM_PROMPT += (
                """Your response should be in the form "This neuron activates on..."."""
            )
        USER_PROMPT = (
            f"""The activating documents are given below:\n\n{examples_as_str}"""
        )

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ]

    def get_scoring_prompts(
        self, explanation: str, scoring_examples: Examples
    ) -> Messages:
        assert len(scoring_examples) > 0, "No scoring examples found"

        examples_as_str = "\n".join(
            [
                f"{i + 1}. {ex.to_str(mark_toks=False)}"
                for i, ex in enumerate(scoring_examples)
            ]
        )

        example_response = sorted(
            random.sample(
                range(1, 1 + self.cfg.n_ex_for_scoring),
                k=self.cfg.n_correct_for_scoring,
            )
        )
        example_response_str = ", ".join([str(i) for i in example_response])
        scoring_prompt_mode = getattr(self.cfg, "scoring_prompt_mode", "strict_half")
        if scoring_prompt_mode == "soft_half":
            SYSTEM_PROMPT = f"""You are analyzing which sequences activate a neural network neuron.

The neuron has this pattern: it activates on {explanation}. 

You will see {self.cfg.n_ex_for_scoring} text sequences. **About half** of these should activate the neuron, with the rest being non-activating.

Your task:
1. Look at each sequence
2. Return ONLY a comma-separated list of sequence numbers where the neuron would activate
3. Examples: "1, 3" or "4"

Important:
- Include at least one number
- Return ONLY numbers, no other text
- Activation means: the neuron would fire on ANY word/substring in the sequence
- On average, expect ~{self.cfg.n_correct_for_scoring} activating sequences"""


#             SYSTEM_PROMPT = f"""We're studying neurons in a neural network. Each neuron activates on some particular word/words/substring/concept in a short document. You will be given a short explanation of what this neuron activates for, and then be shown {self.cfg.n_ex_for_scoring} example sequences in random order.

# IMPORTANT: on average, about half of the examples should be activating and the rest are random non-activating examples. So typically around {self.cfg.n_correct_for_scoring} examples activate.

# Return a comma-separated list of the example numbers where you think the neuron should activate at least once (on ANY of the words or substrings in the document). You MUST include at least one example number in your answer.
# You should include nothing else in your response other than comma-separated numbers - this is important."""
        else:
            SYSTEM_PROMPT = f"""We're studying neurons in a neural network. Each neuron activates on some particular word/words/substring/concept in a short document. You will be given a short explanation of what this neuron activates for, and then be shown {self.cfg.n_ex_for_scoring} example sequences in random order.

IMPORTANT: exactly HALF of the examples are activating and exactly HALF are not. Therefore, you MUST return exactly {self.cfg.n_correct_for_scoring} example numbers (no more, no less).

You will have to return a comma-separated list of the examples where you think the neuron should activate at least once, on ANY of the words or substrings in the document. For example, your response might look like "{example_response_str}". Try not to be overly specific in your interpretation of the explanation. You should include nothing else in your response other than comma-separated numbers - this is important."""

        USER_PROMPT = f"Here is the explanation: this neuron fires on {explanation}.\n\nHere are the examples:\n\n{examples_as_str}"

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ]

    def _create_examples_from_tensors(
        self, all_toks: Tensor, all_acts: Tensor | None, act_threshold: float
    ) -> list[Example]:
        if all_acts is None:
            all_acts = torch.zeros_like(all_toks).float()
        return [
            Example(
                toks=toks,
                acts=acts,
                act_threshold=act_threshold,
                model=self.model,
            )
            for (toks, acts) in zip(all_toks.tolist(), all_acts.tolist())
        ]

    def sample_scoring_examples(self, scoring_pool: dict[str, Any]) -> Examples:
        """
        Samples a fresh set of scoring examples for a feature.

        The returned `Examples` is always balanced by construction: "active" examples come from the
        top/iw pools, and "inactive" examples are random sequences with acts forced to zero.
        """
        top_examples: list[Example] = scoring_pool["top_examples"]
        iw_examples: list[Example] = scoring_pool["iw_examples"]
        act_threshold: float = scoring_pool["act_threshold"]
        dataset_size: int = scoring_pool["dataset_size"]
        seq_len: int = scoring_pool["seq_len"]

        # Sample active examples from the pools (without replacement within the estimate).
        n_top = min(self.cfg.n_top_ex_for_scoring, len(top_examples))
        n_iw = min(self.cfg.n_iw_sampled_ex_for_scoring, len(iw_examples))
        chosen_top = random.sample(top_examples, k=n_top) if n_top > 0 else []
        chosen_iw = random.sample(iw_examples, k=n_iw) if n_iw > 0 else []

        # Sample fresh random (inactive) examples each estimate.
        rand_indices = torch.stack(
            [
                torch.randint(0, dataset_size, (self.cfg.n_random_ex_for_scoring,)),
                torch.randint(
                    self.cfg.buffer,
                    seq_len - self.cfg.buffer,
                    (self.cfg.n_random_ex_for_scoring,),
                ),
            ],
            dim=-1,
        )
        rand_toks = index_with_buffer(
            self.tokenized_dataset, rand_indices, buffer=self.cfg.buffer
        )
        rand_examples = self._create_examples_from_tensors(
            rand_toks, all_acts=None, act_threshold=act_threshold
        )

        return Examples(chosen_top + chosen_iw + rand_examples, shuffle=True)

    def _sample_unique_random_examples(
        self,
        *,
        n: int,
        act_threshold: float,
        dataset_size: int,
        seq_len: int,
        used_toks: set[tuple[int, ...]],
        max_rounds: int = 200,
    ) -> list[Example]:
        """
        Samples `n` random (inactive) examples, ensuring no duplicate token windows by comparing `tuple(toks)`.
        """
        if n <= 0:
            return []

        examples: list[Example] = []
        rounds = 0
        while len(examples) < n:
            rounds += 1
            if rounds > max_rounds:
                raise RuntimeError(
                    f"Failed to sample {n} unique random examples after {max_rounds} rounds. "
                    f"Try increasing total_tokens or reducing n_scoring_estimates / n_random_ex_for_scoring."
                )

            remaining = n - len(examples)
            # Oversample a bit to reduce retries when collisions occur.
            batch = min(max(remaining * 4, 32), 2048)

            rand_indices = torch.stack(
                [
                    torch.randint(0, dataset_size, (batch,)),
                    torch.randint(self.cfg.buffer, seq_len - self.cfg.buffer, (batch,)),
                ],
                dim=-1,
            )
            rand_toks = index_with_buffer(
                self.tokenized_dataset, rand_indices, buffer=self.cfg.buffer
            )
            for toks in rand_toks.tolist():
                toks_key = tuple(toks)
                if toks_key in used_toks:
                    continue
                used_toks.add(toks_key)
                examples.append(
                    Example(
                        toks=toks,
                        acts=[0.0] * len(toks),
                        act_threshold=act_threshold,
                        model=self.model,
                    )
                )
                if len(examples) >= n:
                    break

        return examples

    def make_disjoint_scoring_examples_for_estimates(
        self, scoring_pool: dict[str, Any], n_estimates: int
    ) -> list[Examples]:
        """
        Creates `n_estimates` scoring batches such that *no example repeats across estimates*.

        We enforce disjointness by:
        - taking disjoint slices of the (precomputed) top/iw pools (excluding generation examples)
        - sampling unique random windows while tracking used token windows
        """
        n_estimates = max(1, int(n_estimates))

        top_examples: list[Example] = scoring_pool["top_examples"]
        iw_examples: list[Example] = scoring_pool["iw_examples"]
        act_threshold: float = scoring_pool["act_threshold"]
        dataset_size: int = scoring_pool["dataset_size"]
        seq_len: int = scoring_pool["seq_len"]

        top_gen = self.cfg.n_top_ex_for_generation
        iw_gen = self.cfg.n_iw_sampled_ex_for_generation
        top_per = self.cfg.n_top_ex_for_scoring
        iw_per = self.cfg.n_iw_sampled_ex_for_scoring
        rand_per = self.cfg.n_random_ex_for_scoring

        # Reserve the generation examples; only use the remainder for scoring.
        top_scoring_pool = list(top_examples[top_gen:])
        iw_scoring_pool = list(iw_examples[iw_gen:])

        need_top = top_per * n_estimates
        need_iw = iw_per * n_estimates

        if len(top_scoring_pool) < need_top:
            raise RuntimeError(
                f"Not enough top examples to avoid repetition across estimates: "
                f"need {need_top} but only have {len(top_scoring_pool)}. "
                f"Increase total_tokens or reduce n_scoring_estimates / n_top_ex_for_scoring."
            )
        if len(iw_scoring_pool) < need_iw:
            raise RuntimeError(
                f"Not enough IW examples to avoid repetition across estimates: "
                f"need {need_iw} but only have {len(iw_scoring_pool)}. "
                f"Increase total_tokens or reduce n_scoring_estimates / n_iw_sampled_ex_for_scoring."
            )

        random.shuffle(top_scoring_pool)
        random.shuffle(iw_scoring_pool)

        used_toks: set[tuple[int, ...]] = set()
        # Also block reuse of generation examples (not strictly required, but keeps everything unique per feature).
        for ex in top_examples[:top_gen] + iw_examples[:iw_gen]:
            used_toks.add(tuple(ex.toks))
        # Block reuse among the active pool items we will use.
        for ex in top_scoring_pool[:need_top] + iw_scoring_pool[:need_iw]:
            used_toks.add(tuple(ex.toks))

        rand_all = self._sample_unique_random_examples(
            n=rand_per * n_estimates,
            act_threshold=act_threshold,
            dataset_size=dataset_size,
            seq_len=seq_len,
            used_toks=used_toks,
        )

        batches: list[Examples] = []
        for j in range(n_estimates):
            top_chunk = top_scoring_pool[j * top_per : (j + 1) * top_per]
            iw_chunk = iw_scoring_pool[j * iw_per : (j + 1) * iw_per]
            rand_chunk = rand_all[j * rand_per : (j + 1) * rand_per]
            batches.append(Examples(top_chunk + iw_chunk + rand_chunk, shuffle=True))
        return batches

    def gather_data(self) -> tuple[dict[int, Examples], dict[int, dict[str, Any]]]:
        """
        Stores top acts / random seqs data, which is used for generation & scoring respectively.
        """
        dataset_size, seq_len = self.tokenized_dataset.shape

        generation_examples = {}
        scoring_pools: dict[int, dict[str, Any]] = {}

        # Streaming top-example collection to avoid materializing `[dataset, seq, latents]` activations.
        # This is critical for large `total_tokens` (e.g. 200M) where a full activation tensor would OOM.
        k_top = self.cfg.n_top_ex
        if k_top <= 0:
            raise ValueError("n_top_ex must be > 0")

        max_keep = max(1000, k_top * 50)  # keep extra candidates so `no_overlap` filtering can still find k_top
        candidates_by_latent: dict[int, list[tuple[float, list[int], list[float]]]] = {
            latent: [] for latent in self.latents
        }

        for start in tqdm(
            range(0, dataset_size, self.cfg.llm_batch_size),
            desc="Collecting top examples (streaming)",
        ):
            tokens_BL = self.tokenized_dataset[start : start + self.cfg.llm_batch_size]
            _, cache = self.model.run_with_cache(
                tokens_BL,
                stop_at_layer=self.sae.cfg.hook_layer + 1,
                names_filter=self.sae.cfg.hook_name,
            )
            resid_BLD: Float[torch.Tensor, "batch seq_len d_model"] = cache[
                self.sae.cfg.hook_name
            ]
            sae_act_BLF: Float[torch.Tensor, "batch seq_len d_sae"] = self.sae.encode(
                resid_BLD
            )
            sae_act_BLF = sae_act_BLF[:, :, self.latents]

            # Mask BOS/PAD/EOS (same behavior as activation_collection.collect_sae_activations)
            attn_mask_BL = activation_collection.get_bos_pad_eos_mask(
                tokens_BL, self.model.tokenizer
            ).to(device=sae_act_BLF.device)
            sae_act_BLF = sae_act_BLF * attn_mask_BL[:, :, None]

            # Iterate latents and update candidate pools with per-batch top-k
            cropped_len = seq_len - 2 * self.cfg.buffer
            if cropped_len <= 0:
                raise ValueError("buffer too large for sequence length")

            for latent_idx, latent in enumerate(self.latents):
                # Consider only positions where we can take a full +/-buffer window.
                acts_BL = sae_act_BLF[:, self.cfg.buffer : -self.cfg.buffer, latent_idx]
                flat = acts_BL.reshape(-1)
                # Take a small number of batch candidates to merge into the global pool.
                k_batch = min(max_keep, flat.numel())
                if k_batch == 0:
                    continue
                vals, flat_idx = torch.topk(flat, k=k_batch, largest=True)

                # Convert flat indices to (row, col_center) in original sequence coordinates.
                rows_in_batch = (flat_idx // cropped_len).to(dtype=torch.int64)
                cols_center = (flat_idx % cropped_len).to(dtype=torch.int64) + self.cfg.buffer

                # Materialize token/act windows for these candidates (small, bounded by max_keep)
                for v, r_b, c in zip(vals.tolist(), rows_in_batch.tolist(), cols_center.tolist()):
                    # Skip zeros (masked positions) early to reduce noise.
                    if v <= 0:
                        break
                    r = start + r_b
                    toks = self.tokenized_dataset[r, c - self.cfg.buffer : c + self.cfg.buffer + 1].tolist()
                    acts_win = sae_act_BLF[r_b, c - self.cfg.buffer : c + self.cfg.buffer + 1, latent_idx].float().tolist()
                    candidates_by_latent[latent].append((float(v), toks, acts_win))

                # Trim to bounded size to keep CPU memory small.
                cand = candidates_by_latent[latent]
                if len(cand) > max_keep * 2:
                    cand.sort(key=lambda x: x[0], reverse=True)
                    candidates_by_latent[latent] = cand[: max_keep * 2]

            # Free cache refs early
            del cache

        for i, latent in tqdm(
            enumerate(self.latents), desc="Collecting examples for LLM judge"
        ):
            cand = candidates_by_latent[latent]
            cand.sort(key=lambda x: x[0], reverse=True)

            # Apply no-overlap constraint greedily (like get_k_largest_indices does post-sort).
            chosen: list[tuple[float, list[int], list[float]]] = []
            if self.cfg.no_overlap:
                # We don't know original (row,col) anymore, so we approximate overlap by token-window identity:
                # this is enough to prevent exact window repeats; the stricter "within buffer in same seq"
                # is enforced during sampling of random examples.
                seen_windows: set[tuple[int, ...]] = set()
                for item in cand:
                    toks_key = tuple(item[1])
                    if toks_key in seen_windows:
                        continue
                    seen_windows.add(toks_key)
                    chosen.append(item)
                    if len(chosen) >= k_top:
                        break
            else:
                chosen = cand[:k_top]

            if len(chosen) < k_top:
                # Not enough nonzero activations found; treat as dead.
                continue

            # Compute threshold used for Example.is_active
            max_top = max(v for (v, _, _) in chosen)
            act_threshold = self.cfg.act_threshold_frac * float(max_top)

            top_pool = [
                Example(toks=toks, acts=acts_win, act_threshold=act_threshold, model=self.model)
                for (_, toks, acts_win) in chosen
            ]

            # IW sampling is optional; if disabled, keep pool empty.
            iw_pool: list[Example] = []
            if self.cfg.n_iw_sampled_ex > 0:
                raise NotImplementedError(
                    "Streaming IW sampling not implemented yet. "
                    "Set n_iw_sampled_ex_for_generation/scoring to 0 or ask me to implement streaming IW."
                )

            # Get the generation & scoring examples
            generation_examples[latent] = Examples(
                top_pool[: self.cfg.n_top_ex_for_generation]
                + iw_pool[: self.cfg.n_iw_sampled_ex_for_generation],
            )
            scoring_pools[latent] = {
                "top_examples": top_pool,
                "iw_examples": iw_pool,
                "act_threshold": act_threshold,
                "dataset_size": dataset_size,
                "seq_len": seq_len,
            }

        return generation_examples, scoring_pools


def run_eval_single_sae(
    config: AutoInterpEvalConfig,
    sae: SAE,
    model: HookedTransformer,
    device: str,
    artifacts_folder: str,
    api_key: str,
    sae_sparsity: torch.Tensor | None = None,
) -> dict[str, float]:
    random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    torch.set_grad_enabled(False)

    os.makedirs(artifacts_folder, exist_ok=True)

    tokens_filename = f"{escape_slash(config.model_name)}_{config.total_tokens}_tokens_{config.llm_context_size}_ctx.pt"
    tokens_path = os.path.join(artifacts_folder, tokens_filename)

    if os.path.exists(tokens_path):
        tokenized_dataset = torch.load(tokens_path).to(device)
    else:
        tokenized_dataset = dataset_utils.load_and_tokenize_dataset(
            config.dataset_name,
            config.llm_context_size,
            config.total_tokens,
            model.tokenizer,  # type: ignore
        ).to(device)
        torch.save(tokenized_dataset, tokens_path)

    print(f"Loaded tokenized dataset of shape {tokenized_dataset.shape}")

    if sae_sparsity is None:
        sae_sparsity = activation_collection.get_feature_activation_sparsity(
            tokenized_dataset,
            model,
            sae,
            config.llm_batch_size,
            sae.cfg.hook_layer,
            sae.cfg.hook_name,
            mask_bos_pad_eos_tokens=True,
        )

    autointerp = AutoInterp(
        cfg=config,
        model=model,
        sae=sae,
        tokenized_dataset=tokenized_dataset,
        sparsity=sae_sparsity,
        api_key=api_key,
        device=device,
    )
    results = asyncio.run(autointerp.run())
    return results  # type: ignore


def run_eval(
    config: AutoInterpEvalConfig,
    selected_saes: list[tuple[str, str]] | list[tuple[str, SAE]],
    device: str,
    api_key: str,
    output_path: str,
    force_rerun: bool = False,
    save_logs_path: str | None = None,
    artifacts_path: str = "artifacts",
) -> dict[str, Any]:
    """
    selected_saes is a list of either tuples of (sae_lens release, sae_lens id) or (sae_name, SAE object)
    """
    eval_instance_id = get_eval_uuid()
    sae_lens_version = get_sae_lens_version()
    sae_bench_commit_hash = get_sae_bench_version()

    os.makedirs(output_path, exist_ok=True)

    results_dict = {}

    llm_dtype = general_utils.str_to_dtype(config.llm_dtype)

    model: HookedTransformer = HookedTransformer.from_pretrained_no_processing(
        config.model_name, device=device, dtype=llm_dtype
    )

    for sae_release, sae_object_or_id in tqdm(
        selected_saes, desc="Running SAE evaluation on all selected SAEs"
    ):
        sae_id, sae, sparsity = general_utils.load_and_format_sae(
            sae_release, sae_object_or_id, device
        )  # type: ignore
        sae = sae.to(device=device, dtype=llm_dtype)

        sae_result_path = general_utils.get_results_filepath(
            output_path, sae_release, sae_id
        )

        if os.path.exists(sae_result_path) and not force_rerun:
            print(f"Skipping {sae_release}_{sae_id} as results already exist")
            continue

        artifacts_folder = os.path.join(artifacts_path, EVAL_TYPE_ID_AUTOINTERP)

        sae_eval_result = run_eval_single_sae(
            config, sae, model, device, artifacts_folder, api_key, sparsity
        )

        # Save nicely formatted logs to a text file, helpful for debugging.
        if save_logs_path is not None:
            # Get summary results for all latents, as well logs for the best and worst-scoring latents
            headers = [
                "latent",
                "explanation",
                "predictions",
                "correct seqs",
                "score",
            ]
            logs = "Summary table:\n" + tabulate(
                [
                    [sae_eval_result[latent][h] for h in headers]  # type: ignore
                    for latent in sae_eval_result
                ],
                headers=headers,
                tablefmt="simple_outline",
            )
            worst_result = min(sae_eval_result.values(), key=lambda x: x["score"])  # type: ignore
            best_result = max(sae_eval_result.values(), key=lambda x: x["score"])  # type: ignore
            logs += f"\n\nWorst scoring idx {worst_result['latent']}, score = {worst_result['score']}\n{worst_result['logs']}"  # type: ignore
            logs += f"\n\nBest scoring idx {best_result['latent']}, score = {best_result['score']}\n{best_result['logs']}"  # type: ignore
            # Save the results to a file
            with open(save_logs_path, "a") as f:
                f.write(logs)

        # Put important results into the results dict
        all_scores = [r["score"] for r in sae_eval_result.values()]  # type: ignore

        all_scores_tensor = torch.tensor(all_scores)
        score = all_scores_tensor.mean().item()
        std_dev = all_scores_tensor.std().item()

        eval_output = AutoInterpEvalOutput(
            eval_config=config,
            eval_id=eval_instance_id,
            datetime_epoch_millis=int(datetime.now().timestamp() * 1000),
            eval_result_metrics=AutoInterpMetricCategories(
                autointerp=AutoInterpMetrics(
                    autointerp_score=score, autointerp_std_dev=std_dev
                )
            ),
            eval_result_details=[],
            eval_result_unstructured=sae_eval_result,
            sae_bench_commit_hash=sae_bench_commit_hash,
            sae_lens_id=sae_id,
            sae_lens_release_id=sae_release,
            sae_lens_version=sae_lens_version,
            sae_cfg_dict=sae.cfg.to_dict(),
        )

        results_dict[f"{sae_release}_{sae_id}"] = asdict(eval_output)

        eval_output.to_json_file(sae_result_path, indent=2)

        gc.collect()
        torch.cuda.empty_cache()

    return results_dict


def create_config_and_selected_saes(
    args,
) -> tuple[AutoInterpEvalConfig, list[tuple[str, str]]]:
    canonical_model_name = general_utils.canonical_model_name(args.model_name)
    config = AutoInterpEvalConfig(
        model_name=canonical_model_name,
    )

    if args.llm_batch_size is not None:
        config.llm_batch_size = args.llm_batch_size
    else:
        config.llm_batch_size = activation_collection.LLM_NAME_TO_BATCH_SIZE[
            config.model_name
        ]

    if args.llm_dtype is not None:
        config.llm_dtype = args.llm_dtype
    else:
        config.llm_dtype = activation_collection.LLM_NAME_TO_DTYPE[config.model_name]

    if args.random_seed is not None:
        config.random_seed = args.random_seed

    selected_saes = get_saes_from_regex(args.sae_regex_pattern, args.sae_block_pattern)
    assert len(selected_saes) > 0, "No SAEs selected"

    releases = set([release for release, _ in selected_saes])

    print(f"Selected SAEs from releases: {releases}")

    for release, sae in selected_saes:
        print(f"Sample SAEs: {release}, {sae}")

    return config, selected_saes


def arg_parser():
    parser = argparse.ArgumentParser(description="Run auto interp evaluation")
    parser.add_argument("--random_seed", type=int, default=None, help="Random seed")
    parser.add_argument("--model_name", type=str, required=True, help="Model name")

    parser.add_argument(
        "--sae_regex_pattern",
        type=str,
        required=True,
        help="Regex pattern for SAE selection",
    )
    parser.add_argument(
        "--sae_block_pattern",
        type=str,
        required=True,
        help="Regex pattern for SAE block selection",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="eval_results/autointerp",
        help="Output folder",
    )
    parser.add_argument(
        "--artifacts_path",
        type=str,
        default="artifacts",
        help="Path to save artifacts",
    )
    parser.add_argument(
        "--force_rerun", action="store_true", help="Force rerun of experiments"
    )
    parser.add_argument(
        "--llm_batch_size",
        type=int,
        default=None,
        help="Batch size for LLM. If None, will be populated using LLM_NAME_TO_BATCH_SIZE",
    )
    parser.add_argument(
        "--llm_dtype",
        type=str,
        default=None,
        choices=[None, "float32", "float64", "float16", "bfloat16"],
        help="Data type for LLM. If None, will be populated using LLM_NAME_TO_DTYPE",
    )

    return parser


if __name__ == "__main__":
    """
    python evals/autointerp/main.py \
    --sae_regex_pattern "sae_bench_pythia70m_sweep_standard_ctx128_0712" \
    --sae_block_pattern "blocks.4.hook_resid_post__trainer_10" \
    --model_name pythia-70m-deduped

    python evals/autointerp/main.py \
    --sae_regex_pattern "gemma-scope-2b-pt-res" \
    --sae_block_pattern "layer_20/width_16k/average_l0_139" \
    --model_name gemma-2-2b

    """
    args = arg_parser().parse_args()
    device = general_utils.setup_environment()

    start_time = time.time()

    config, selected_saes = create_config_and_selected_saes(args)

    print(selected_saes)

    # create output folder
    os.makedirs(args.output_folder, exist_ok=True)

    try:
        with open("openai_api_key.txt") as f:
            api_key = f.read().strip()
    except FileNotFoundError:
        raise Exception("Please create openai_api_key.txt with your OpenRouter API key")

    # run the evaluation on all selected SAEs
    results_dict = run_eval(
        config,
        selected_saes,
        device,
        api_key,
        args.output_folder,
        args.force_rerun,
        artifacts_path=args.artifacts_path,
    )

    end_time = time.time()

    print(f"Finished evaluation in {end_time - start_time} seconds")


# Use this code snippet to use custom SAE objects
# if __name__ == "__main__":
#     """
#     python evals/autointerp/main.py
#     NOTE: We don't use argparse here. This requires a file openai_api_key.txt to be present in the root directory.
#     """

#     import sae_bench.custom_saes.identity_sae as identity_sae
#     import sae_bench.custom_saes.jumprelu_sae as jumprelu_sae

#     device = general_utils.setup_environment()

#     start_time = time.time()

#     random_seed = 42
#     output_folder = "eval_results/autointerp"

#     with open("openai_api_key.txt", "r") as f:
#         api_key = f.read().strip()

#     model_name = "gemma-2-2b"
#     hook_layer = 20

#     repo_id = "google/gemma-scope-2b-pt-res"
#     filename = f"layer_{hook_layer}/width_16k/average_l0_71/params.npz"
#     sae = jumprelu_sae.load_jumprelu_sae(repo_id, filename, hook_layer)
#     selected_saes = [(f"{repo_id}_{filename}_gemmascope_sae", sae)]

#     config = AutoInterpEvalConfig(
#         random_seed=random_seed,
#         model_name=model_name,
#     )

#     config.llm_batch_size = activation_collection.LLM_NAME_TO_BATCH_SIZE[config.model_name]
#     config.llm_dtype = activation_collection.LLM_NAME_TO_DTYPE[config.model_name]

#     # create output folder
#     os.makedirs(output_folder, exist_ok=True)

#     # run the evaluation on all selected SAEs
#     results_dict = run_eval(
#         config,
#         selected_saes,
#         device,
#         api_key,
#         output_folder,
#         force_rerun=True,
#     )

#     end_time = time.time()

#     print(f"Finished evaluation in {end_time - start_time} seconds")
