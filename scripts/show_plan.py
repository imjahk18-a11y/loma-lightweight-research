"""Print planned local conditions without importing torch, opening GPU, or running Git."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
plan = json.loads((root/'configs/benchmark_plan.json').read_text())
assert plan['status'] == 'planned_not_run'
assert not plan['gpu_inference_authorized_in_this_phase']
assert plan['input']['heading_candidates_deg'] == [0]
assert not plan['input']['ground_truth_heading_as_input']
assert plan['input']['infer_function_arguments'] == ['uav_rgb', 'block_rgb']
print(json.dumps(plan, ensure_ascii=False, indent=2))
