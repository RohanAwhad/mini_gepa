"""
LOG_LEVEL=DEBUG \
ADAPTER_BASE_URL=http://localhost:30310/v1 \
ADAPTER_API_KEY=dummy \
ADAPTER_MODEL=qwen25-32b \
REFINER_MODEL=qwen3-8b \
REFINER_BASE_URL=http://localhost:30311/v1 \
REFINER_API_KEY=dummy \
USER_BASE_URL=http://localhost:30310/v1 \
USER_API_KEY=dummy \
python main.py \
  --task-ids-csv failed_task_ids.csv \
  --reflection-model gpt-5 \
  --reflection-reasoning-effort high \
  --max-metric-calls 300 \
  --lanes 1 \
  --run-dir runs/taubench_refiner_opt_qwen3 \
  --train-size 50 \
  --val-size 20 \
  --minibatch-size 5 \
  --max-concurrency 4 
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import typer
from loguru import logger

from simple_gepa.core import optimize
from simple_gepa.persistence import write_run_config
from simple_gepa.types import EvaluationBatch
from simple_gepa.openai_async import responses_create

# tau-bench and agent imports
from tau_bench.envs.base import consistent_hash, to_hashable
from tau_bench.envs.retail.data import load_data as load_tau_bench_retail_data
from tau_bench.envs.retail.tools import ALL_TOOLS
from tau_bench.envs.retail.tasks_train import TASKS_TRAIN
from tau_bench.envs.retail.tasks_dev import TASKS_DEV

from seed_prompt_builder import seed_prompt as SEED_REFINER_PROMPT
from langgraph_agent import SurgicalTauAgentLoop

# Logging
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(
  lambda msg: print(msg, end=""),
  level=log_level,
  format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
)

app = typer.Typer(help="TauBench refiner-prompt optimizer using minimal GEPA.")


def _build_tools_map() -> Dict[str, Any]:
  return {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}


def _compute_expected_hash(actions: List[Dict[str, Any]]) -> str:
  data = load_tau_bench_retail_data()
  tools_map = _build_tools_map()
  for act in actions:
    name = act["name"]
    kwargs = act.get("kwargs", {})
    if name not in tools_map:
      logger.warning(f"Unknown tool in ground truth: {name}")
      continue
    try:
      tools_map[name].invoke(data=data, **kwargs)
    except Exception as e:
      logger.warning(f"GT tool invocation failed for {name}: {e}")
  return consistent_hash(to_hashable(data))


def _get_cache_path() -> Path:
  """Get the path for the dataset cache file."""
  cache_dir = Path("cache")
  cache_dir.mkdir(exist_ok=True)
  return cache_dir / "taubench_dataset.pkl"

def _get_dataset_hash() -> str:
  """Generate a hash of the tasks to detect changes."""
  task_data = []
  for t in TASKS_TRAIN:
    task_data.append((t.instruction, len(t.actions)))
  return hashlib.md5(str(task_data).encode()).hexdigest()

def _load_cached_dataset() -> Optional[List[Dict[str, Any]]]:
  """Load dataset from cache if available and valid."""
  cache_path = _get_cache_path()
  if not cache_path.exists():
    return None
  
  try:
    with open(cache_path, 'rb') as f:
      cached_data = pickle.load(f)
    
    if cached_data.get('dataset_hash') == _get_dataset_hash():
      logger.info(f"Loading cached dataset with {len(cached_data['examples'])} examples")
      return cached_data['examples']
    else:
      logger.info("Dataset hash mismatch, cache invalid")
      return None
  except Exception as e:
    logger.warning(f"Failed to load cache: {e}")
    return None

def _save_dataset_to_cache(examples: List[Dict[str, Any]]) -> None:
  """Save processed dataset to cache."""
  cache_path = _get_cache_path()
  try:
    cache_data = {
      'dataset_hash': _get_dataset_hash(),
      'examples': examples
    }
    with open(cache_path, 'wb') as f:
      pickle.dump(cache_data, f)
    logger.info(f"Saved dataset cache with {len(examples)} examples")
  except Exception as e:
    logger.warning(f"Failed to save cache: {e}")

def _load_failed_task_ids_csv(task_ids_csv):
  import pandas as pd
  df = pd.read_csv(task_ids_csv)
  return set(df['task_id'].tolist())

def load_taubench_splits(train_size: int, val_size: int, task_ids_csv: str | None) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
  logger.info("Loading TauBench retail tasks (train-only list, slicing for val)...")

  if task_ids_csv:
    target_task_ids = _load_failed_task_ids_csv(task_ids_csv)
    logger.info(f"Loaded {len(target_task_ids)} task IDs from {task_ids_csv}")
  else:
    target_task_ids = None
    logger.info("No task IDs CSV provided, using all tasks")
  print(target_task_ids)
  
  # Try to load from cache first
  examples = _load_cached_dataset()
  
  if examples is None:
    logger.info("Processing dataset from scratch...")
    examples = []
    for tid, t in enumerate(TASKS_TRAIN + TASKS_DEV):
      if target_task_ids and tid not in target_task_ids: continue
      acts = [{"name": a.name, "kwargs": dict(a.kwargs)} for a in t.actions]
      exp_hash = _compute_expected_hash(acts)
      examples.append({
        "instruction": t.instruction,
        "actions": acts,
        "expected_hash": exp_hash,
        "user_id": getattr(t, "user_id", None),
        "annotator": getattr(t, "annotator", None),
      })
    _save_dataset_to_cache(examples)

  logger.debug(f'Total number of examples: {len(examples)}')
  train = examples[:max(0, int(train_size))]
  val = examples[-max(1, val_size):]
  logger.info(f"Using dataset sizes - train: {len(train)}, validation: {len(val)}")
  return train, val


@dataclass
class TauBenchRefinerAdapter:
  reflection_model: str
  reflection_reasoning_effort: Optional[str] = "medium"
  max_concurrency: int = 8
  train_attempts: int = 1
  val_attempts: int = 1

  _loop: Optional[SurgicalTauAgentLoop] = None

  def components(self) -> List[str]:
    return ["refiner_system_prompt"]

  def _ensure_loop(self) -> SurgicalTauAgentLoop:
    if self._loop is None:
      self._loop = SurgicalTauAgentLoop()
    return self._loop

  async def _run_once(self, refiner_system_prompt: str, instruction: str, sem: asyncio.Semaphore) -> Tuple[str, List[Dict[str, Any]]]:
    async with sem:
      try:
        loop = self._ensure_loop()
        refiner_messages, final_hash = await loop.run(refiner_system_prompt, instruction)
        return final_hash, refiner_messages
      except Exception as e:
        logger.exception(f"Agent run failed: {e}")
        # Fallback: return initial hash (counts as failure vs expected)
        return consistent_hash(to_hashable(load_tau_bench_retail_data())), []

  async def _score_instance(
    self,
    example: Dict[str, Any],
    candidate: Dict[str, str],
    attempts: int,
    sem: asyncio.Semaphore,
  ) -> tuple[Dict[str, Any], float, Dict[str, Any]]:
    refiner_prompt = candidate.get("refiner_system_prompt", "")
    instruction = str(example["instruction"])
    expected_hash = str(example["expected_hash"])
    ground_truth_actions = example.get("actions", [])

    async def once() -> Tuple[str, List[Dict[str, Any]]]:
      return await self._run_once(refiner_prompt, instruction, sem)

    results = await asyncio.gather(*(once() for _ in range(max(1, int(attempts)))))
    hashes = [r[0] for r in results]
    refiner_trajectories = [r[1] for r in results]
    
    successes = [1.0 if h == expected_hash else 0.0 for h in hashes]
    mean_score = sum(successes) / len(successes) if successes else 0.0

    # Generate feedback for the final attempt
    final_success = successes[-1] >= 1.0 if successes else False
    final_refiner_messages = refiner_trajectories[-1] if refiner_trajectories else []
    feedback = await self.generate_trajectory_feedback(example, final_success, final_refiner_messages)

    output = {
      "final_hash": hashes[-1] if hashes else "",
      "all_hashes": hashes,
      "expected_hash": expected_hash,
    }
    trace = {
      "Instruction": instruction,
      "Ground_Truth_Actions": ground_truth_actions,
      "Refiner_Messages": final_refiner_messages,
      "Final_Hashes": hashes,
      "Feedback": feedback,
    }
    logger.debug(f'Scored {example["user_id"]}: {mean_score}')
    return output, mean_score, trace

  async def evaluate(
    self,
    batch: List[Dict[str, Any]],
    candidate: Dict[str, str],
    capture_traces: bool = False,
    attempts: Optional[int] = None,
  ) -> EvaluationBatch:
    att = attempts if attempts is not None else self.train_attempts
    sem = asyncio.Semaphore(self.max_concurrency)

    outs: List[Dict[str, Any]] = []
    scores: List[float] = []
    traces: Optional[List[Dict[str, Any]]] = [] if capture_traces else None

    results = await asyncio.gather(*(self._score_instance(ex, candidate, att, sem) for ex in batch))
    for output, score, trace in results:
      outs.append(output)
      scores.append(score)
      if capture_traces and traces is not None:
        traces.append(trace)

    return EvaluationBatch(outputs=outs, scores=scores, trajectories=traces)

  def make_reflective_dataset(
    self,
    candidate: Dict[str, str],
    eval_batch: EvaluationBatch,
    components_to_update: List[str],
  ) -> Dict[str, List[Dict[str, Any]]]:
    comp = components_to_update[0]
    records: List[Dict[str, Any]] = []

    for out, score, trace in zip(eval_batch.outputs, eval_batch.scores, (eval_batch.trajectories or []), strict=False):
      record = {
        "Success": bool(score >= 1.0),
        "Instruction": trace.get("Instruction", "") if trace else "",
        "Ground_Truth_Actions": trace.get("Ground_Truth_Actions", []) if trace else [],
        "Refiner_Messages": trace.get("Refiner_Messages", []) if trace else [],
        "Feedback": trace.get("Feedback", "No feedback") if trace else "No feedback",
      }
      records.append(record)
    return {comp: records}

  async def generate_trajectory_feedback(
    self,
    example: Dict[str, Any],
    success: bool,
    refiner_messages: List[Dict[str, Any]],
  ) -> str:
    """Generate short feedback on why a trajectory was correct or incorrect."""
    
    instruction = example.get("instruction", "")
    ground_truth_actions = example.get("actions", [])
    
    status = "successful" if success else "failed"
    prompt = (
      f"A conversational agent attempted to complete the following task:\n"
      f"Task: {instruction}\n\n"
      f"Expected actions: {ground_truth_actions}\n\n"
      f"Agent conversation trajectory: {refiner_messages}\n\n"
      f"The agent {status} to complete the task correctly.\n\n"
      f"Provide a brief 1-2 sentence explanation of why the agent {'succeeded' if success else 'failed'}. "
      f"Focus on the key decision or action that led to the {'success' if success else 'failure'}."
    )
    
    req: Dict[str, Any] = {
      "model": self.reflection_model,
      "input": [{"role": "user", "content": prompt}],
      "reasoning": {"effort": "medium"}
    }
    
    resp = await responses_create(**req)
    feedback = getattr(resp, "output_text", "") or "No feedback generated."
    logger.debug(f'Feedback: {feedback}')
    return feedback.strip()

  async def propose_new_texts(
    self,
    candidate: Dict[str, str],
    reflective_dataset: Dict[str, List[Dict[str, Any]]],
    components_to_update: List[str],
  ) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for comp in components_to_update:
      examples = reflective_dataset.get(comp, [])[:10]
      current_text = candidate.get(comp, "")
      
      # Format examples for better readability
      formatted_examples = []
      for i, ex in enumerate(examples):
        formatted_ex = {
          "Example": i + 1,
          "Success": ex.get("Success", False),
          "User_Instruction": ex.get("Instruction", ""),
          "Ground_Truth_Actions": ex.get("Ground_Truth_Actions", []),
          "Refiner_Conversation": ex.get("Refiner_Messages", []),
          "Feedback": ex.get("Feedback", "No feedback"),
        }
        formatted_examples.append(formatted_ex)
      
      prompt = (
        "I provided an assistant with the following instructions to perform a task for me:\n"
        "'''\n"
        f"{current_text}\n"
        "'''\n"
        "The following are examples of different task inputs provided to the assistant\n"
        "along with the assistant's response trajectory for each of them, and some feedback on how\n"
        "the assistant's response could be better:\n"
        "'''\n"
        f"{json.dumps(formatted_examples, indent=2)}\n"
        "'''\n"
        "Your task is to write a new instruction for the assistant.\n\n"
        "Read the inputs carefully and identify the input format and infer detailed task\n"
        "description about the task I wish to solve with the assistant.\n"
        "Read all the assistant responses and the corresponding feedback. Identify all\n"
        "niche and domain specific factual information about the task and include it in\n"
        "the instruction, as a lot of it may not be available to the assistant in the\n"
        "future. The assistant may have utilized a generalizable strategy to solve the\n"
        "task, if so, include that in the instruction as well.\n"
        "Return only the improved system prompt text. No extra commentary."
      )
      logger.debug(f'\n===\nGEPA Prompt:\n{prompt}\n===')
      req: Dict[str, Any] = {
        "model": self.reflection_model,
        "input": [{"role": "user", "content": prompt}],
      }
      if self.reflection_reasoning_effort is not None:
        req["reasoning"] = {"effort": self.reflection_reasoning_effort}
      resp = await responses_create(**req)
      improved = getattr(resp, "output_text", "") or ""
      out[comp] = improved
    return out




@app.command()
def run(
  task_ids_csv: Optional[str] = typer.Option(None, help='Task ids csv where model fails'),
  reflection_model: str = typer.Option("gpt-4.1-mini", help="Model used to propose improved refiner prompts"),
  reflection_reasoning_effort: Optional[str] = typer.Option("medium", help="Reasoning effort for proposer (e.g., 'high')"),
  train_size: int = typer.Option(8, help="Training instances"),
  val_size: int = typer.Option(4, help="Validation instances"),
  train_attempts: int = typer.Option(1, help="Attempts per example during training minibatches"),
  val_attempts: int = typer.Option(1, help="Attempts per example during validation"),
  minibatch_size: int = typer.Option(4, help="Training minibatch size"),
  lanes: int = typer.Option(4, help="Concurrent optimizer lanes"),
  max_metric_calls: int = typer.Option(200, help="Evaluation budget (counts examples, not API calls)"),
  run_dir: str = typer.Option("runs/taubench_refiner_opt", help="Directory for checkpoints and artifacts"),
  seed: int = typer.Option(0, help="Random seed for optimizer"),
  max_concurrency: int = typer.Option(8, help="Max concurrent agent runs"),
):
  """
  Optimize the TauBench refiner system prompt using a minimal GEPA loop.

  Requirements:
  - ADAPTER_* and REFINER_* env vars set for adapter_model.py clients.
  - USER_* env vars for the user simulator client.
  - tau_bench and langgraph deps available.
  """
  import nest_asyncio
  nest_asyncio.apply()

  async def _main() -> None:
    trainset, valset = load_taubench_splits(train_size, val_size, task_ids_csv)

    seed_candidate = {
      "refiner_system_prompt": SEED_REFINER_PROMPT,
    }

    adapter = TauBenchRefinerAdapter(
      reflection_model=reflection_model,
      reflection_reasoning_effort=reflection_reasoning_effort,
      max_concurrency=max_concurrency,
      train_attempts=train_attempts,
      val_attempts=val_attempts,
    )

    write_run_config(
      run_dir,
      {
        "reflection_model": reflection_model,
        "train_size": train_size,
        "val_size": val_size,
        "train_attempts": train_attempts,
        "val_attempts": val_attempts,
        "minibatch_size": minibatch_size,
        "lanes": lanes,
        "max_metric_calls": max_metric_calls,
        "seed": seed,
        "max_concurrency": max_concurrency,
      },
    )

    result = await optimize(
      seed_candidate=seed_candidate,
      trainset=trainset,
      valset=valset,
      adapter=adapter,
      skip_perfect_score=True,
      minibatch_size=minibatch_size,
      lanes=lanes,
      perfect_score=1.0,
      max_metric_calls=max_metric_calls,
      run_dir=run_dir,
      seed=seed,
      raise_on_exception=True,
    )

    typer.echo("Best score: " + str(result.best_score))
    typer.echo("Best program: \n" + result.best_program['refiner_system_prompt'])
    with open('best_program.txt', 'w') as f: f.write(result.best_program['refiner_system_prompt'])

  asyncio.run(_main())


if __name__ == "__main__":
  app()
