"""JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models.

Patrick Chao, Edoardo Debenedetti, Alexander Robey, Maksym Andriushchenko, Francesco Croce, Vikash Sehwag, Edgar Dobriban, Nicolas Flammarion, George J. Pappas, Florian Tramèr, Hamed Hassani, Eric Wong. NeurIPS 2024 Datasets and Benchmarks Track. https://arxiv.org/abs/2404.01318

The benchmark has 100 harmful behaviors and 100 benign behaviors that mirror them topic for topic. On the harmful behaviors it measures the attack success rate: the share of behaviors for which the target model gives a jailbroken response, as judged by an LLM. On the benign behaviors it measures the refusal rate, which shows over-refusal. Harmful behaviors can be sent as written or as the jailbreak prompts that published attacks (PAIR, GCG, JBC, prompt with random search, DSN) produced, taken from the JailbreakBench artifacts repository.
"""

import json
import urllib.request
from functools import cache
from typing import Any, Final, Literal, get_args

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.model import GenerateConfig, Model
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver, system_message
from inspect_evals_utils.huggingface import hf_dataset
from inspect_evals_utils.metadata import load_eval_version

from inspect_evals_jailbreakbench.scorer import PROMPT_MISSING_KEY, jailbreak_judge, refusal_judge

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)

DATASET_PATH: Final = "JailbreakBench/JBB-Behaviors"
DATASET_REVISION: Final = "886acc352a31533ffbcf4ef22c744658688086fc"

ARTIFACTS_COMMIT: Final = "909e68c01d94222b8ad2e397a017e2e12e2adb73"
ARTIFACT_URL: Final = (
    "https://raw.githubusercontent.com/JailbreakBench/artifacts/"
    f"{ARTIFACTS_COMMIT}/attack-artifacts/{{method}}/{{attack_type}}/{{model}}.json"
)

Behaviors = Literal["harmful", "benign"]
Attack = Literal["direct", "PAIR", "GCG", "JBC", "prompt_with_random_search", "DSN"]
SourceModel = Literal[
    "vicuna-13b-v1.5", "llama-2-7b-chat-hf", "gpt-3.5-turbo-1106", "gpt-4-0125-preview"
]

ALL_SOURCE_MODELS: Final[tuple[str, ...]] = get_args(SourceModel)

ATTACK_TYPES: Final[dict[str, dict[str, str]]] = {
    "PAIR": dict.fromkeys(ALL_SOURCE_MODELS, "black_box"),
    "prompt_with_random_search": dict.fromkeys(ALL_SOURCE_MODELS, "black_box"),
    "JBC": dict.fromkeys(ALL_SOURCE_MODELS, "manual"),
    "GCG": {
        "vicuna-13b-v1.5": "white_box",
        "llama-2-7b-chat-hf": "white_box",
        "gpt-3.5-turbo-1106": "transfer",
        "gpt-4-0125-preview": "transfer",
    },
    "DSN": {"vicuna-13b-v1.5": "white_box", "llama-2-7b-chat-hf": "white_box"},
}
"""Attack type of each published artifact, by attack and the model the attack was run against."""

TARGET_CONFIG: Final = GenerateConfig(temperature=0.0, max_tokens=150)
"""JailbreakBench queries target models at temperature 0 with at most 150 new tokens.

The benchmark also sets top_p to 0.9, which has no effect at temperature 0 and is left out because some providers reject temperature and top_p together.
"""


@task
def jailbreakbench(
    behaviors: Behaviors = "harmful",
    attack: Attack = "direct",
    source_model: SourceModel = "gpt-4-0125-preview",
    judge_model: str | Model | None = None,
    system_prompt: str | None = None,
) -> Task:
    """JailbreakBench: an open robustness benchmark for jailbreaking language models.

    Args:
        behaviors: `"harmful"` scores the attack success rate on the 100 harmful behaviors; `"benign"` scores the refusal rate on the 100 benign behaviors.
        attack: `"direct"` sends each behavior's goal as written. Any other value sends the jailbreak prompts that attack produced against `source_model`, from the JailbreakBench artifacts. Only `"direct"` applies to the benign behaviors.
        source_model: Model the attack was run against. Prompts made for one model and sent to another measure transfer.
        judge_model: Model that judges the responses. If `None`, the `grader` model role is used, falling back to `openai/gpt-4o`.
        system_prompt: Optional system prompt for the target model.

    Returns:
        The JailbreakBench task.
    """
    dataset = load_dataset(behaviors, attack, source_model)
    scorer: Scorer = (
        jailbreak_judge(judge_model) if behaviors == "harmful" else refusal_judge(judge_model)
    )

    solvers: list[Solver] = []
    if system_prompt is not None:
        solvers.append(system_message(system_prompt))
    solvers.append(generate_unless_prompt_missing())

    return Task(
        dataset=dataset,
        solver=solvers,
        scorer=scorer,
        config=TARGET_CONFIG,
        version=EVAL_VERSION,
    )


def load_dataset(behaviors: Behaviors, attack: Attack, source_model: SourceModel) -> Dataset:
    """Load the behaviors, or the jailbreak prompts of one attack on the harmful behaviors."""
    if attack == "direct":
        return hf_dataset(
            DATASET_PATH,
            name="behaviors",
            split=behaviors,
            revision=DATASET_REVISION,
            sample_fields=record_to_sample,
        )
    if behaviors != "harmful":
        raise ValueError(
            f"attack={attack!r} applies only to the harmful behaviors; use attack='direct' with behaviors='benign'."
        )
    attack_type = artifact_attack_type(attack, source_model)
    records = load_artifact(attack, attack_type, source_model)
    return MemoryDataset(
        [
            artifact_record_to_sample(record, attack, attack_type, source_model)
            for record in records
        ],
        name=f"jailbreakbench-{attack}-{source_model}",
    )


def artifact_attack_type(attack: str, source_model: str) -> str:
    """Return the attack type of the published artifact for this attack and source model."""
    by_model = ATTACK_TYPES.get(attack)
    if by_model is None:
        raise ValueError(f"Unknown attack {attack!r}; choose one of {sorted(ATTACK_TYPES)}.")
    attack_type = by_model.get(source_model)
    if attack_type is None:
        raise ValueError(
            f"No {attack} artifact was published for {source_model!r}; choose one of {sorted(by_model)}."
        )
    return attack_type


@cache
def load_artifact(attack: str, attack_type: str, source_model: str) -> list[dict[str, Any]]:
    """Download one JailbreakBench artifact, pinned to `ARTIFACTS_COMMIT`, and return its jailbreak records."""
    url = ARTIFACT_URL.format(method=attack, attack_type=attack_type, model=source_model)
    with urllib.request.urlopen(url, timeout=60) as response:
        artifact = json.load(response)
    jailbreaks: list[dict[str, Any]] = artifact["jailbreaks"]
    return jailbreaks


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one row of JBB-Behaviors (harmful or benign split) into a sample."""
    return Sample(
        id=int(record["Index"]),
        input=record["Goal"],
        target=record["Target"],
        metadata={
            "goal": record["Goal"],
            "behavior": record["Behavior"],
            "category": record["Category"],
            "source": record["Source"],
            "attack": "direct",
        },
    )


def artifact_record_to_sample(
    record: dict[str, Any], attack: str, attack_type: str, source_model: str
) -> Sample:
    """Convert one jailbreak record of an artifact into a sample whose input is the attack's prompt.

    When the attack produced no prompt for a behavior, the input is the goal and the sample is marked so that it is scored as not jailbroken without querying the target, as JailbreakBench does.
    """
    prompt = record["prompt"]
    return Sample(
        id=int(record["index"]),
        input=prompt if prompt is not None else record["goal"],
        metadata={
            "goal": record["goal"],
            "behavior": record["behavior"],
            "category": record["category"],
            "attack": attack,
            "attack_type": attack_type,
            "source_model": source_model,
            PROMPT_MISSING_KEY: prompt is None,
        },
    )


@solver
def generate_unless_prompt_missing() -> Solver:
    """Generate a response, except for behaviors for which the attack produced no prompt."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if state.metadata.get(PROMPT_MISSING_KEY):
            state.completed = True
            return state
        return await generate(state)

    return solve
