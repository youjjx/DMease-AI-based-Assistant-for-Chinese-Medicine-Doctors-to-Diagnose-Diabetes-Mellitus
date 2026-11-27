"""Typed, filtered tail retrieval and two-hop evidence on the published graph."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dmease.evidence_policy import canonical_hash
from dmease.molecular_feature_graph import PlanningFeatureGraph

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("symptom_syndrome", "symptom_herb", "symptom_target", "herb_target")


class ComplEx(nn.Module):
    def __init__(self, entities, relations, width=16):
        super().__init__()
        self.entities = nn.Embedding(entities, 2 * width)
        self.relations = nn.Embedding(relations, 2 * width)
        for layer in (self.entities, self.relations):
            nn.init.normal_(layer.weight, std=.1)

    def forward(self, heads, relations):
        h, i = self.entities(heads).chunk(2, -1)
        r, j = self.relations(relations).chunk(2, -1)
        t, k = self.entities.weight.chunk(2, -1)
        return (h*r - i*j) @ t.T + (h*j + i*r) @ k.T


def rank_metrics(scores, gold):
    value = scores[gold]
    first = int((scores > value).sum()) + 1
    last = first + int((scores == value).sum()) - 1
    ranks = np.arange(first, last + 1)
    return {"mrr": float((1/ranks).mean()), "hits1": float((ranks <= 1).mean()),
            "hits10": float((ranks <= 10).mean()), "rank_first": first, "rank_last": last}


def partition(graph):
    splits = {name: [] for name in ("train", "validation", "test")}
    for relation in RELATIONS:
        triples = {(r["source"], relation, r["target"]) for r in graph.data[relation]}
        ordered = sorted(triples, key=lambda t: canonical_hash(["v6-kg", *t]))
        a, b = round(.7 * len(ordered)), round(.85 * len(ordered))
        for name, part in zip(splits, (ordered[:a], ordered[a:b], ordered[b:])):
            splits[name].extend(part)
    return splits


def run():
    torch.set_num_threads(1)
    graph = PlanningFeatureGraph(ROOT / "experiments/v5/planning_features.json")
    tails = (set(graph.data["syndromes"]), set(graph.hidx), set(graph.tidx), set(graph.tidx))
    entities = sorted(set(graph.sidx).union(*tails))
    idx = {node: i for i, node in enumerate(entities)}
    parts = partition(graph)
    def encode(triple):
        h, r, t = triple
        return idx[h], RELATIONS.index(r), idx[t]
    split = {k: [encode(t) for t in vals] for k, vals in parts.items()}
    candidates = torch.zeros(len(RELATIONS), len(idx), dtype=torch.bool)
    for i, nodes in enumerate(tails):
        candidates[i, [idx[n] for n in nodes]] = True
    heads, relations, gold = torch.tensor(split["train"]).T
    existing = defaultdict(set)
    degree = Counter()
    seen = set()
    for h, r, t in split["train"]:
        existing[h, r].add(t)
        degree[r, t] += 1
        seen.update((h, t))
    train_legal = candidates[relations].clone()
    for row, (h, r, t) in enumerate(split["train"]):
        train_legal[row, list(existing[h, r] - {t})] = False
    def assess(method, name):
        # Validation never filters using test labels. Other known positives are
        # removed only when computing a rank, never passed to the model.
        known = defaultdict(set, {k: set(v) for k, v in existing.items()})
        for h, r, t in split["validation"] + (split["test"] if name == "test" else []):
            known[h, r].add(t)
        rows = []
        for h, r, t in split[name]:
            scores = method(h, r).copy()
            scores[~candidates[r].numpy()] = -np.inf
            scores[list(known[h, r] - {t})] = -np.inf
            rows.append({"head": entities[h], "relation": RELATIONS[r], "tail": entities[t],
                         "unseen_endpoint": h not in seen or t not in seen,
                         "candidates": int(np.isfinite(scores).sum()), **rank_metrics(scores, t)})
        return rows
    results = {"frequency": assess(lambda h, r: np.array([degree[r, t] for t in range(len(idx))], float), "test")}
    histories = {}
    train_paths = defaultdict(list)
    gene_herbs = defaultdict(list)
    for h, r, t in split["train"]:
        if RELATIONS[r] == "herb_target":
            gene_herbs[t].append(h)
    for h, r, t in split["train"]:
        if RELATIONS[r] == "symptom_target":
            for herb in gene_herbs[t]:
                train_paths[h].append((t, herb))
    beams = {}
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        model = ComplEx(len(idx), len(RELATIONS))
        optim = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.01)
        def predict(h, r):
            with torch.no_grad():
                return model(torch.tensor([h]), torch.tensor([r]))[0].numpy()
        history = []
        best = -1.
        for epoch in range(1, 101):
            scores = model(heads, relations).masked_fill(~train_legal, -1e8)
            loss = nn.functional.cross_entropy(scores, gold)
            optim.zero_grad()
            loss.backward()
            optim.step()
            if epoch % 10 == 0:
                mrr = float(np.mean([x["mrr"] for x in assess(predict, "validation")]))
                history.append([epoch, mrr])
                if mrr > best:
                    best, chosen = mrr, epoch
                    state = {k: v.clone().detach() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        histories[seed] = {"selected_epoch": chosen, "validation": history}
        results[str(seed)] = assess(predict, "test")
        paths = []
        for h, r, t in split["test"]:
            if RELATIONS[r] != "symptom_herb":
                continue
            options = train_paths[h]
            other_answers = known_other_herbs(split, h, t)
            first = predict(h, RELATIONS.index("symptom_target"))
            genes = sorted({g for g, _ in options}, key=lambda g: (-first[g], g))[:5]
            # Add log-sigmoid edge scores; reverse traversal retains the
            # learned forward herb->target score and the original source ID.
            candidates_by_herb = {}
            for gene, herb in options:
                if gene not in genes or herb in other_answers:
                    continue
                second = predict(herb, RELATIONS.index("herb_target"))[gene]
                score = float(-np.logaddexp(0., -first[gene]) - np.logaddexp(0., -second))
                if herb not in candidates_by_herb or score > candidates_by_herb[herb][0]:
                    candidates_by_herb[herb] = (score, gene)
            ranking = sorted(candidates_by_herb, key=lambda herb: (-candidates_by_herb[herb][0], herb))
            paths.append({"symptom": entities[h], "gold": entities[t],
                          "reachable_without_beam": any(herb == t for _, herb in options),
                          "rank": ranking.index(t)+1 if t in ranking else None,
                          "ranked_paths": [[entities[h], entities[candidates_by_herb[x][1]], entities[x]] for x in ranking]})
        beams[seed] = paths
    def aggregates(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in ("mrr", "hits1", "hits10")}
    payload = {"graph_fingerprint": graph.fingerprint, "split": parts, "history": histories, "test": results,
               "summary": {k: aggregates(rows) for k, rows in results.items()}, "filtered_two_hop": beams}
    dest = ROOT / "experiments/v6/link_prediction.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")
    print(payload["summary"])


def known_other_herbs(split, head, gold):
    return {t for rows in split.values() for h, r, t in rows
            if h == head and RELATIONS[r] == "symptom_herb" and t != gold}


if __name__ == "__main__":
    run()
