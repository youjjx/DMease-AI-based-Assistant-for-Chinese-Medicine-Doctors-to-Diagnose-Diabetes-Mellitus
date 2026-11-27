"""Replay every published choice, score and constraint using only tracked inputs."""
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch

from planner_study import (EPS, ROOT, OUT, V5, SEEDS, PlanningFeatureGraph, MolecularEnvironment,
                           MolecularEvidence, digest, fresh_tasks, read, save, summarize)
from graph_completion_study import partition


def verify(write=False):
    torch.set_num_threads(1)
    graph = PlanningFeatureGraph(V5 / "planning_features.json")
    chem = MolecularEvidence(V5 / "molecular_bundle.json", graph)
    rows = read(OUT / "trajectories.json")
    tasks = fresh_tasks(graph, chem)
    assert tasks == [row["task"] for row in rows]
    assert len(tasks) == 192 and len({t["base_id"] for t in tasks}) == 96
    metadata = read(OUT / "deployment.json")
    assert metadata["checkpoint_sha256"] == digest(ROOT / "models/compact_planning.pt")
    selection = read(OUT / "selection.json")
    chosen = {}
    for seed in SEEDS:
        run = selection[str(seed)]["teacher_ppo"]
        best_score = -np.inf
        for iteration, score in run["history"]:
            if iteration > 0 and score > best_score + 1e-8:
                best_iteration, best_score = iteration, score
        assert best_iteration == run["selected_post"]
        chosen[seed] = best_score
    seed = max(SEEDS, key=chosen.get)
    assert metadata["run"] == f"compact_teacher_ppo/{seed}" and metadata["validation_objective"] == chosen[seed]
    assert metadata["iteration"] == selection[str(seed)]["teacher_ppo"]["selected_post"]
    counts = Counter()
    kind_loss = defaultdict(Counter)
    highest_error = 0.
    expected = {"greedy", "v5_deployed", "compact_deployed"} | {
        name + "/" + str(seed) for name in ("v5_teacher", "v5_final", "compact_teacher", "compact_teacher_ppo",
                                             "compact_ppo_only") for seed in SEEDS}
    for row in rows:
        env = MolecularEnvironment(graph, row["task"], chem)
        masks, scores = env.exact_table()
        assert abs(float(scores.max()) - row["exact"]) < EPS
        assert row["runs"].keys() == expected
        for name, run in row["runs"].items():
            env.reset()
            for action, stored_loss in run["actions"]:
                viable = (masks & env.selected) == env.selected
                before = float(scores[viable].max())
                gain = env.step(action)  # checks masks, pairs, termination and budget
                after = (env.score(env.selected)[0] if action == env.stop else
                         float(scores[(masks & env.selected) == env.selected].max()))
                error = abs(stored_loss - (before - after))
                highest_error = max(highest_error, error)
                assert error < EPS
                kind = "stop" if action == env.stop else ("nonpositive_gain" if gain <= 1e-7 else "positive_gain")
                kind_loss[name.split("/")[0]][kind] += max(0., stored_loss)
                counts["actions"] += 1
            assert env.done and abs(env.score(env.selected)[0] - run["objective"]) < EPS
            assert abs(row["exact"]-run["objective"]-sum(r for _, r in run["actions"])) < EPS
            counts["runs"] += 1
    assert summarize(rows, graph.action_dim) == read(OUT / "planning_summary.json")
    links = read(OUT / "link_prediction.json")
    splits = {k: [list(t) for t in v] for k, v in partition(graph).items()}
    assert splits == links["split"]
    train = {tuple(t) for t in splits["train"]}
    for paths in links["filtered_two_hop"].values():
        for query in paths:
            for s, g, h in query["ranked_paths"]:
                assert (s, "symptom_target", g) in train and (h, "herb_target", g) in train
    for method, values in links["test"].items():
        assert [[r["head"], r["relation"], r["tail"]] for r in values] == splits["test"]
        for field in ("mrr", "hits1", "hits10"):
            assert abs(np.mean([r[field] for r in values]) - links["summary"][method][field]) < 1e-12
    report = {"trajectories": counts["runs"], "actions": counts["actions"],
         "max_step_loss_replay_error": highest_error, "query_groups": 96, "hard_violations": 0,
         "sum_of_positive_regrets_by_action_type": kind_loss,
         "graph_split_sizes": {k: len(v) for k, v in splits.items()},
         "planning_files_sha256": {file: digest(OUT/file) for file in ("trajectories.json", "selection.json",
              "protocol.json", "planning_summary.json", "deployment.json", "teacher_diagnostics.json", "link_prediction.json")}}
    if write:
        save(OUT / "verification.json", report)
    else:
        assert read(OUT / "verification.json") == report, "Published audit record differs from replay"
    print("Verified", counts["runs"], "trajectories and", counts["actions"], "decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Record a new audit after regenerating study outputs")
    verify(parser.parse_args().write)
