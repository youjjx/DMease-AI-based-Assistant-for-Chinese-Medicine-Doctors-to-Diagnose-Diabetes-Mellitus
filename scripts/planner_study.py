"""Train small no-prior KAN policies and audit their held-out decision trajectories."""
import argparse
import hashlib
import itertools
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dmease.compact_planner import CompactPlanner
from dmease.evidence_policy import canonical_hash
from dmease.experiment_metrics import paired_statistics
from dmease.molecular_feature_graph import PlanningFeatureGraph
from dmease.molecular_planning import MolecularEnvironment, MolecularEvidence
from dmease.molecular_runtime import load_policy
from dmease.planning_v4 import PlannerPPO, PlanningPolicy, greedy_action, rollout, training_states

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "experiments/v5"
OUT = ROOT / "experiments/v6"
WORK = ROOT / "outputs/planner_study"
SEEDS = (42, 43, 44)
EPS = 1e-6


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_tasks(graph, chemistry):
    seen = set()
    for file in ("queries.json", "v2/queries.json", "v4/planning_queries.json", "v5/planning_queries.json"):
        splits = read(ROOT / "experiments" / file)["splits"]
        seen.update(canonical_hash(sorted(row["symptoms"])) for rows in splits.values() for row in rows)
    bases = []
    for count in (3, 4, 5):
        for names in itertools.combinations(sorted(graph.snames), count):
            base = canonical_hash(list(names))
            if base not in seen:
                bases.append((canonical_hash(["v6-holdout", base]), base, names))
    tasks = []
    for _, base, names in sorted(bases)[:96]:
        rng = np.random.default_rng(int(base[:8], 16))
        herbs = [h["name"] for h in graph.herbs]
        excluded = rng.choice(herbs, 2, replace=False).tolist()
        pair = rng.choice([name for name in herbs if name not in excluded], 4, replace=False).tolist()
        for restricted in (False, True):
            task = dict(base_id=base, symptoms=dict.fromkeys(names, 1.), molecular_targets=list(chemistry.data["targets"]),
                        profile="requested_constraints" if restricted else "standard", budget=4 if restricted else 8,
                        forbidden=excluded if restricted else [], forbidden_pairs=[pair[:2], pair[2:]] if restricted else [])
            task["id"] = canonical_hash(task)
            tasks.append(task)
    return tasks


def teacher_data(envs):
    # V5's public audit binds the local tensor cache to the original training set.
    cached = ROOT / "outputs/research_v5/planning/teacher.pt"
    meta = read(V5 / "planning_teacher.json")
    if cached.exists() and digest(cached) == meta["checkpoint_sha256"]:
        return torch.load(cached, weights_only=True)["tensors"]
    rows = []
    for env in envs:
        states, _ = training_states(env, seed=int(env.task["id"][:8], 16))
        rows.extend(states)
    return [torch.stack(col) for col in list(zip(*rows))[:4]] + [torch.tensor([r[4] for r in rows])]


def warmup(policy, tensors, epochs, target="combined"):
    obs, features, mask, q, _ = tensors
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=.003)
    for _ in range(epochs):
        for batch in torch.randperm(len(obs)).split(96):
            legal = mask[batch]
            logits = policy.actor(obs[batch], features[batch])
            future = q[batch].masked_fill(~legal, -torch.inf)
            regret = (future.amax(-1, keepdim=True) - future).masked_fill(~legal, 0)
            # Exact supervision often ties different orders of the same optimal set.
            # Favor immediate progress among equally good continuations.
            gain = features[batch, :, 0]
            scores = {"combined": gain - 2 * regret, "immediate": gain, "continuation": -2 * regret}[target]
            teacher = torch.softmax(scores.masked_fill(~legal, -torch.inf) / .03, -1)
            logp = torch.log_softmax(logits.masked_fill(~legal, -1e8) / .03, -1)
            loss = -(teacher * logp).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train(graph, chem, seed):
    config = read(OUT / "protocol.json")
    split = read(V5 / "planning_queries.json")["splits"]
    envs = [MolecularEnvironment(graph, t, chem) for t in split["train"]]
    validation = [MolecularEnvironment(graph, t, chem) for t in split["validation"]]
    tensors = teacher_data(envs)
    folder = WORK / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for arm in ("teacher_ppo", "ppo_only"):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        policy = CompactPlanner(envs[0].observation_dim)
        if arm == "teacher_ppo":
            warmup(policy, tensors, config["warm_epochs"])
        trainer = PlannerPPO(policy, actor_lr=.0001, critic_lr=.0003)
        best_post = -np.inf
        history = []
        for iteration in range(config["ppo_iterations"] + 1):
            if iteration:
                trainer.update(trainer.collect(envs, rng, config["episodes"]), entropy=.001)
            if iteration % config["validation_interval"]:
                continue
            score = float(np.mean([rollout(e, policy)[1] for e in validation]))
            history.append([iteration, score])
            if iteration == 0 or score > best_post + 1e-8:
                stage = "initial" if iteration == 0 else "post"
                torch.save(policy.state_dict(), folder / f"{arm}_{stage}.pt")
                if iteration:
                    best_post, selected = score, iteration
        summaries[arm] = dict(history=history, selected_post=selected,
                              hashes={stage: digest(folder / f"{arm}_{stage}.pt") for stage in ("initial", "post")})
        print(seed, arm, "validation", history, flush=True)
    save(folder / "selection.json", summaries)


def teacher_ablation(graph, chem):
    splits = read(V5 / "planning_queries.json")["splits"]
    train_envs = [MolecularEnvironment(graph, t, chem) for t in splits["train"]]
    validation = [MolecularEnvironment(graph, t, chem) for t in splits["validation"]]
    tensors = teacher_data(train_envs)
    _, features, legal, future, _ = tensors
    best = future.masked_fill(~legal, -torch.inf).amax(-1, keepdim=True)
    optimal = legal & (future >= best - EPS)
    gain = features[:, :, 0].masked_fill(~legal, -torch.inf)
    immediate = gain.argmax(-1)
    # Same threshold and tie-break as greedy_action, including explicit STOP.
    immediate[gain[:, :-1].amax(-1) <= 1e-7] = gain.shape[1] - 1
    selected = optimal.gather(1, immediate[:, None])
    summaries = {}
    for target in ("immediate", "continuation", "combined"):
        by_seed = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            policy = CompactPlanner(train_envs[0].observation_dim)
            warmup(policy, tensors, read(OUT / "protocol.json")["warm_epochs"], target)
            by_seed[seed] = float(np.mean([rollout(env, policy)[1] for env in validation]))
        summaries[target] = by_seed
    save(OUT / "teacher_diagnostics.json", {
        "scope": "Post-hoc training and validation diagnostics only; no changes to the frozen holdout models.",
        "training_states": len(legal), "multiple_optimal_next_actions": int((optimal.sum(-1) > 1).sum()),
        "greedy_action_allows_optimal_completion": int(selected.sum()),
        "validation_means_by_seed": summaries})


def decisions(env, masks, scores, policy):
    """Exact completion loss for each action along the policy's own path."""
    env.reset()
    viable = np.ones(len(masks), dtype=bool)
    optimum = float(scores.max())
    trace = []
    while not env.done:
        before = float(scores[viable].max())
        if policy is None:
            action = greedy_action(env)
        else:
            obs, features, legal = env.state()
            with torch.no_grad():
                logits = policy.actor(obs[None], features[None])[0]
                action = int(logits.masked_fill(~legal, -torch.inf).argmax())
        if action == env.stop:
            after = env.score(env.selected)[0]
        else:
            viable &= (masks & (1 << action)) != 0
            after = float(scores[viable].max())
        trace.append([action, before - after])
        env.step(action)
    score = env.score(env.selected)[0]
    if abs(sum(loss for _, loss in trace) - (optimum - score)) > EPS:
        raise ValueError("Decision regrets failed to telescope to the terminal optimality gap")
    return dict(objective=score, actions=trace)


def evaluate(graph, chem):
    tasks = fresh_tasks(graph, chem)
    first = MolecularEnvironment(graph, tasks[0], chem)
    policies = {"greedy": None}
    selections = {}
    for seed in SEEDS:
        folder = WORK / str(seed)
        selections[str(seed)] = read(folder / "selection.json")
        for arm, stage, label in (("teacher_ppo", "initial", "compact_teacher"),
                                  ("teacher_ppo", "post", "compact_teacher_ppo"),
                                  ("ppo_only", "post", "compact_ppo_only")):
            path = folder / f"{arm}_{stage}.pt"
            assert digest(path) == selections[str(seed)][arm]["hashes"][stage]
            policy = CompactPlanner(first.observation_dim)
            policy.load_state_dict(torch.load(path, weights_only=True))
            policies[f"{label}/{seed}"] = policy.eval()
        for suffix, label, field in (("_warm", "v5_teacher", "warm_checkpoint_sha256"),
                                     ("_final", "v5_final", "final_checkpoint_sha256")):
            key = f"kan_without_prior_{seed}"
            path = ROOT / "models/planning_v5" / (key + suffix + ".pt")
            assert digest(path) == read(V5 / "planning_training" / (key+".json"))[field]
            policy = PlanningPolicy(first.observation_dim, first.feature_dim, "kan_without_prior")
            policy.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
            policies[f"{label}/{seed}"] = policy.eval()
    # The released v5 inference option uses a residual gain prior without
    # running a second greedy trajectory. Report it apart from the no-prior arms.
    policies["v5_deployed"], _ = load_policy(ROOT, graph, chem, final=True)
    deployment = read(OUT / "deployment.json")
    policies["compact_deployed"] = policies[deployment["run"]]
    rows = []
    for task in tasks:
        env = MolecularEnvironment(graph, task, chem)
        masks, scores = env.exact_table()
        records = {key: decisions(env, masks, scores, p) for key, p in policies.items()}
        rows.append(dict(task=task, exact=float(scores.max()), runs=records))
    save(OUT / "trajectories.json", rows)
    save(OUT / "selection.json", selections)
    save(OUT / "planning_summary.json", summarize(rows, first.stop))


def summarize(rows, stop):
    stats = {}
    families = sorted({name.split("/")[0] for name in rows[0]["runs"]})
    grouped = {}
    for family in families:
        bases = defaultdict(list)
        metrics = defaultdict(list)
        for row in rows:
            for name, run in row["runs"].items():
                if name.split("/")[0] != family:
                    continue
                score = run["objective"]
                gap = row["exact"] - score
                bases[row["task"]["base_id"]].append(score)
                metrics["objective"].append(score)
                metrics[row["task"]["profile"]].append(score)
                metrics["exact_rate"].append(abs(gap) <= EPS)
                metrics["stop_regret"].append(sum(r for a, r in run["actions"] if a == stop))
                metrics["selection_regret"].append(sum(r for a, r in run["actions"] if a != stop))
        grouped[family] = [dict(query_id=k, objective=float(np.mean(v))) for k, v in bases.items()]
        stats[family] = {k: float(np.mean(v)) for k, v in metrics.items()}
    comparisons = [("compact_teacher_ppo", "greedy"), ("compact_teacher_ppo", "compact_teacher"),
                   ("compact_teacher_ppo", "v5_final"), ("compact_ppo_only", "greedy"), ("v5_final", "v5_teacher"),
                   ("compact_deployed", "v5_deployed"), ("compact_deployed", "greedy")]
    return {"methods": stats, "exact_mean": float(np.mean([r["exact"] for r in rows])),
            "paired": {a+" minus "+b: paired_statistics(grouped[a], grouped[b]) for a, b in comparisons}}


def publish_checkpoint(graph, chem):
    # This selection reads only validation scores, including across seeds.
    runs = {seed: read(WORK / str(seed) / "selection.json")["teacher_ppo"] for seed in SEEDS}
    def validation(seed):
        run = runs[seed]
        return dict(run["history"])[run["selected_post"]]
    seed = max(SEEDS, key=validation)
    src = WORK / str(seed) / "teacher_ppo_post.pt"
    if digest(src) != runs[seed]["hashes"]["post"]:
        raise ValueError("The selected checkpoint differs from its training record")
    dst = ROOT / "models/compact_planning.pt"
    shutil.copyfile(src, dst)
    inherited = read(V5/"planning_selection.json")["provenance"]["source_lf_sha256"]
    sources = {name: inherited[name] for name in ("src/dmease/molecular_planning.py", "src/dmease/evidence_policy.py",
               "src/dmease/research_policy.py", "src/dmease/planning_v4.py")}
    name = "src/dmease/compact_planner.py"
    sources[name] = hashlib.sha256((ROOT/name).read_text(encoding="utf8").encode()).hexdigest()
    save(OUT / "deployment.json", dict(run=f"compact_teacher_ppo/{seed}", iteration=runs[seed]["selected_post"],
         validation_objective=validation(seed), checkpoint_sha256=digest(dst), graph=graph.fingerprint,
         chemistry=chem.fingerprint, source_lf_sha256=sources))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate", "publish", "teacher-ablation"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    graph = PlanningFeatureGraph(V5 / "planning_features.json")
    chemistry = MolecularEvidence(V5 / "molecular_bundle.json", graph)
    if args.stage == "evaluate":
        evaluate(graph, chemistry)
    elif args.stage == "publish":
        publish_checkpoint(graph, chemistry)
    elif args.stage == "teacher-ablation":
        teacher_ablation(graph, chemistry)
    elif args.seed is None:
        parser.error("--seed is required for training")
    else:
        train(graph, chemistry, args.seed)


if __name__ == "__main__":
    main()
