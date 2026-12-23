"""One clean forward per building. Test material is opened only after selection."""

import json
import random, resource, time
from pathlib import Path
import torch
import os, math
from .common import load, save, dump, read, file_info
from .passage import branch_loss
from .dataset import Dataset, file_version
from .data import KINDS, RELATIONS, FIELDS
from .scoring import strict_matmul
from .config import INDEX, TARGETS, VERSION, identity, validate
from .map_index import build_index, validate_index
from .targets import build_targets, to_device, sample_targets
from .candidates import Pools
from .views import clean_view
from .evaluation import precision
from .model import IndexedMapEncoder, DiagnosticHeads
from .evaluation import one, summarize, evaluate
from .selection import best
from .memory import verify, load_memory
from .inference import open_encoder


def code_identity():
    return dict(
        revision=os.environ.get("STATIC_MAP_REVISION"),
        modules={
            p.name: file_version(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    )


def learning_rate(step, total, cfg):
    warmup = max(1, round(total * cfg["warmup_fraction"]))
    multiplier = (
        step / warmup
        if step <= warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
    )
    return cfg["learning_rate"] * multiplier


def prepare(ds, root, cfg):
    cache, coverage, checks = {}, {}, {}
    for j, scene in enumerate(ds.scenes):
        g = ds.graphs[scene]
        raw = load(ds.root / "graphs" / f"{scene}.pt")
        if raw["ids"] != ds.ids[scene] or Path(scene).name != scene:
            raise ValueError("scene")
        idx = build_index(g)
        validate_index(g, idx)
        target = build_targets(
            g, idx, ds.schema, cfg["training"], cfg["training"]["seed"] + j
        )
        cache[scene] = idx, target
        checks[scene] = dict(
            members=len(idx["region_member_rows"]),
            nodes=len(raw["ids"]),
            regions=len(idx["region_rows"]),
            validated=True,
        )
        coverage[scene] = dict(
            nodes=dict(
                zip(KINDS, torch.bincount(g["kind"], minlength=len(KINDS)).tolist())
            ),
            edges=dict(
                zip(
                    RELATIONS,
                    torch.bincount(g["rel"], minlength=len(RELATIONS)).tolist(),
                )
            ),
            valid=dict(zip(FIELDS, g["valid"].sum(0).tolist())),
            missing=dict(zip(FIELDS, (~g["valid"]).sum(0).tolist())),
            unlabeled=int((~g["annotated"]).sum()),
            unknown_attributes=int((g["categorical"] == 1).sum()),
            missing_attributes=int((g["categorical"] == 0).sum()),
            oov=int((g["annotated"] & (g["label"] < 0)).sum()),
            base=int(g["base_region"].sum()),
            groups=int((~idx["base_region_mask"]).sum()),
            unassigned=len(idx["unassigned_node_rows"]),
            known_empty=int(target["region"]["known_empty"].sum()),
            unsupported_content=int((~target["region"]["presence_valid"].any(1)).sum()),
            ambiguous_portals=target["ambiguous_portals"],
        )
        # Persist structural records independently from truth; never reuse by filename.
        save(
            root / "prepared" / (scene + ".pt"),
            dict(
                index_version=INDEX,
                target_version=TARGETS,
                scene=scene,
                source=ds.versions[f"graphs/{scene}.pt"],
                inputs={
                    k: g[k]
                    for k in (
                        "kind",
                        "categorical",
                        "text",
                        "x",
                        "valid",
                        "e",
                        "ev",
                        "edge",
                        "rel",
                        "base_region",
                        "decision_flags",
                        "decision_edges",
                        "decision_features",
                        "coordinates",
                    )
                },
                ids=raw["ids"],
                index=idx,
                targets=target,
            ),
        )
    return cache, coverage, checks


def peak():
    return dict(
        cpu_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_peak_bytes=torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else None,
    )


def train_epoch(
    enc,
    head,
    opt,
    ds,
    cache,
    cfg,
    weights,
    device,
    pools,
    scale,
    semantic,
    cycle_start,
    epoch,
):
    start = time.perf_counter()
    enc.train()
    head.train()
    t = cfg["training"]
    sampling = {}
    order = ds.scenes.copy()
    random.shuffle(order)
    rows = []
    lr = []
    branch_total, branch_examples = 0.0, 0
    groups = scale.batches(len(order), t["seed"] + epoch) if scale else None
    semantic_groups = (
        semantic.batches(len(order), t["seed"] + epoch) if semantic else None
    )
    semantic_rows = []
    semantic_objective = 0.0
    aux_loss = aux_count = aux_branches = 0
    base_objective = extra_objective = 0.0
    modules = dict(enc.named_children(), diagnostic_heads=head)
    grads = {k: [] for k in modules}
    for j, scene in enumerate(order):
        lr.append(
            learning_rate(
                (epoch - cycle_start - 1) * len(order) + j + 1,
                (t["epochs"] - cycle_start) * len(order),
                t,
            )
        )
        for group in opt.param_groups:
            group["lr"] = lr[-1] * group["multiplier"]
        opt.zero_grad(set_to_none=True)
        idx, fixed = cache[scene]
        seed = t["seed"] + epoch * len(ds.scenes) + ds.scenes.index(scene)
        sampled = sample_targets(ds.graphs[scene], fixed, t, seed, pools[scene])
        rel = ds.graphs[scene]["rel"][sampled["edges"]]
        sampling[scene] = dict(
            seed=seed,
            edges_by_relation=dict(
                zip(RELATIONS, torch.bincount(rel, minlength=len(RELATIONS)).tolist())
            ),
            region_pairs=len(sampled["region_sample"]),
            link_queries=len(sampled["random"]["query"]),
            approach_queries=len(sampled["instance_pairs"]["hard"]),
        )
        mem, targets, total, terms, counts, _ = one(
            enc, head, ds.graphs[scene], idx, sampled, cfg, weights, device
        )
        extra, used = branch_loss(mem.region_topology, targets["region_pairs"])
        base_loss = total + t["branch_weight"] * extra
        base_loss.backward()
        base_objective += float(base_loss.detach())
        del base_loss
        branch_total += float(extra.detach() * used)
        branch_examples += int(used)
        del extra, targets
        if groups:
            # Average the geometric auxiliary gradient per semantic building.
            for name in groups[j]:
                loss, number = scale.loss(name, enc, head, cfg, device)
                (loss / len(groups[j])).backward()
                value = float(loss.detach())
                aux_loss += value
                extra_objective += value / len(groups[j])
                aux_count += 1
                aux_branches += number
                del loss
        if semantic_groups and semantic_groups[j]:
            # Preserve the dropout stream for the matched geometry-only control.
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                batch = semantic_groups[j]
                for offset, name in enumerate(batch):
                    loss, metric = semantic.loss(
                        name, enc, head, cfg, device, seed + offset * len(order)
                    )
                    (loss / len(batch)).backward()
                    semantic_rows.append(metric)
                    semantic_objective += float(metric[0]) / len(batch)
                    del loss
        for k in grads:
            values = [
                p.grad.norm() for p in modules[k].parameters() if p.grad is not None
            ]
            if values:
                grads[k].append(float(torch.stack(values).norm()))
        torch.nn.utils.clip_grad_norm_(
            [*enc.parameters(), *head.parameters()],
            t["clip_norm"],
            error_if_nonfinite=True,
        )
        opt.step()
        if j == 0 or (j + 1) % 20 == 0:
            print(
                f"static epoch={epoch} update={j + 1}/{len(order)} loss={float(total.detach()):.5f}",
                flush=True,
            )
        rows.append(dict(total=float(total.detach()), losses=terms, support=counts))
        del mem, total
    diagnostics = {}
    if semantic:
        if len(semantic_rows) != len(semantic.scenes):
            raise ValueError("Incomplete semantic training epoch")
        loss, exist, number, proposal, hit, votes, objects, spatial, queries = (
            torch.stack(semantic_rows).sum(0).tolist()
        )
        n = len(semantic_rows)
        if (
            objects != semantic.contract["objects"]
            or votes != semantic.contract["proposals"]
        ):
            raise ValueError("Inconsistent semantic support")
        diagnostics["hm3dsem"] = dict(
            scenes=n,
            objects=int(objects),
            proposals=int(votes),
            proposal_hits=int(hit),
            spatial_queries=int(queries),
            loss=loss / n,
            presence_loss=exist / n,
            count_loss=number / n,
            proposal_loss=proposal / n,
            spatial_loss=spatial / n,
        )
    return dict(
        **summarize(rows),
        **diagnostics,
        mean_objective_per_step={
            "mp3d": base_objective / len(order),
            "scalevln": extra_objective / len(order),
            "hm3dsem": semantic_objective / len(order),
        },
        scalevln=dict(
            scenes=aux_count, branches=aux_branches, loss=aux_loss / max(aux_count, 1)
        ),
        branch_examples=branch_examples,
        branch_loss=branch_total / branch_examples if branch_examples else None,
        seconds=time.perf_counter() - start,
        lr=lr,
        finite=True,
        sampling=sampling,
        gradient_norms={k: sum(v) / len(v) if v else None for k, v in grads.items()},
        **peak(),
    )


FRESH = {
    "encoder": (
        "passage.",
        "inventory.position.",
        "inventory.spatial_keys.",
        "inventory.semantic",
        "content_output.",
        "content_mix.",
    ),
    "heads": ("contents.", "facts.", "fact_head."),
}


def initialize_trunk(enc, head, checkpoint, contract):
    """Warm-start a full Nav2 encoder and its heads on the same base maps."""
    parent = read(checkpoint.parent / "data_contract.json")
    for field in ("train", "val", "schema", "split", "text"):
        if identity(parent[field]) != identity(contract[field]):
            raise ValueError(f"Nav2 initialization mismatch: {field}")
    state = load(checkpoint)
    if (
        state["version"] != VERSION
        or state["version"] != parent["version"]
        or state["run_id"] != parent["run_id"]
        or state["epoch"] != best(read(checkpoint.parent / "history.json"))
    ):
        raise ValueError("Expected selected Nav2 weights")
    enc.load_state_dict(state["encoder"], strict=True)
    head.load_state_dict(state["heads"], strict=True)
    return dict(run_id=state["run_id"], epoch=state["epoch"])


def parameter_groups(enc, head, t, transfer):
    groups = {k: [] for k in ("learning_rate", "transfer_lr", "spatial_lr", "pair_lr")}
    for key, module in (("encoder", enc), ("heads", head)):
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            inherited = transfer and not name.startswith(FRESH[key])
            aligned = name.startswith(
                (
                    "inventory.semantic",
                    "inventory.spatial_keys.",
                    "content_mix.",
                    "contents.read.",
                    "fact_head.keys.",
                )
            )
            if name.startswith(("fact_head.place.", "fact_head.proximity.")):
                rate = "spatial_lr"
            elif name.startswith("region_pair."):
                rate = "pair_lr"
            elif inherited or aligned:
                rate = "transfer_lr"
            else:
                rate = "learning_rate"
            groups[rate].append(p)
    return [
        dict(params=params, multiplier=t[key] / t["learning_rate"])
        for key, params in groups.items()
        if params
    ]


def extension_contract(folder, contract):
    """Start another cosine cycle after a complete run without changing data or objectives."""
    source = read(folder / "data_contract.json")
    for key in (
        "version",
        "initialization",
        "scalevln",
        "train",
        "val",
        "schema",
        "text",
        "device",
        "torch",
        "split",
    ):
        if identity(source[key]) != identity(contract[key]):
            raise ValueError(f"Extension mismatch: {key}")
    if identity(source.get("hm3dsem")) != identity(contract.get("hm3dsem")):
        raise ValueError("Extension mismatch: hm3dsem")
    previous = source["config"]["training"]
    current = contract["config"]["training"]
    if current["epochs"] <= previous["epochs"]:
        raise ValueError("Extension requires more epochs")
    rates = ("learning_rate", "transfer_lr", "pair_lr", "spatial_lr")
    ratio = current["learning_rate"] / previous["learning_rate"]
    if not all(math.isclose(current[key] / previous[key], ratio) for key in rates):
        raise ValueError("Keep relative optimizer group rates when extending")
    settings = {**previous, **{key: current[key] for key in (*rates, "epochs")}}
    if identity(dict(source["config"], training=settings)) != identity(
        contract["config"]
    ):
        raise ValueError("Extension changes more than the schedule")
    history = read(folder / "history.json")
    if (
        len(history) != previous["epochs"]
        or history[-1]["run_id"] != source["run_id"]
        or any(row["epoch"] != i for i, row in enumerate(history, 1))
    ):
        raise ValueError("Incomplete parent history")
    return dict(
        run_id=source["run_id"],
        epochs=len(history),
        checkpoint=file_info(folder / "last.pt"),
        peak_ratio=ratio,
    ), history


def run(
    prepared,
    root,
    cfg,
    device="cuda",
    resume=False,
    train_only=False,
    export_only=False,
    initialize=None,
    scalevln=None,
    extend_from=None,
    hm3dsem=None,
):
    validate(cfg)
    root = Path(root)
    device = torch.device(device)
    t = cfg["training"]
    seed = t["seed"]
    strict_matmul()
    random.seed(seed)
    torch.manual_seed(seed)
    train = Dataset(prepared, "train", "neobert")
    val = Dataset(prepared, "val_unseen", "neobert", vocabulary=train.vocabulary)
    schema = train.schema
    scale = None
    if scalevln is not None:
        from .scalevln import ScaleTopology

        scale = ScaleTopology(scalevln, train)
    semantic = None
    if hm3dsem is not None:
        if scale is None:
            raise ValueError("HM3DSem requires verified ScaleVLN scenes")
        from .hm3dsem import SemanticRegions

        semantic = SemanticRegions(hm3dsem, scale, train)
        print(
            "semantic training support",
            {k: v for k, v in semantic.contract.items() if k != "scenes"},
            flush=True,
        )
    src = code_identity()
    contract = dict(
        version=VERSION,
        initialization=file_info(initialize) if initialize else None,
        config=cfg,
        code=src,
        scalevln=scale.contract if scale else None,
        hm3dsem=semantic.contract if semantic else None,
        train=train.versions,
        val=val.versions,
        schema=schema,
        text=train.meta,
        device=str(device),
        torch=str(torch.__version__),
        split=read(train.root / "audit.json")["splits"],
    )
    prefix = []
    if extend_from is not None:
        source = Path(extend_from)
        if source.resolve() == root.resolve():
            raise ValueError("An extension needs a separate output directory")
        contract["extension"], prefix = extension_contract(source, contract)
    cycle_start = len(prefix)
    run_id = identity(contract)
    root.mkdir(parents=True, exist_ok=True)
    history = []
    if export_only:
        if train_only or resume:
            raise ValueError("Export requires a finished static run")
        history = read(root / "history.json")
        if (
            len(history) != t["epochs"]
            or history[:cycle_start] != prefix
            or any(
                row["run_id"] != run_id or row["epoch"] != i
                for i, row in enumerate(history[cycle_start:], cycle_start + 1)
            )
        ):
            raise ValueError("Incomplete or incompatible static training history")
    elif resume:
        state = load(root / "last.pt")
        if state.get("run_id") != run_id or state.get("version") != VERSION:
            raise ValueError("resume contract mismatch")
    elif any(root.iterdir()):
        raise ValueError("new run requires empty directory")
    elif prefix:
        state = load(source / "last.pt")
        origin = contract["extension"]["run_id"]
        if (
            state["version"] != VERSION
            or state["run_id"] != origin
            or state["epoch"] != cycle_start
            or state["best"]["run_id"] != origin
            or state["best"]["epoch"] != best(prefix)
            or json.loads(json.dumps(state["history"])) != prefix
        ):
            raise ValueError("Extension checkpoint and history disagree")
        state["best"] = dict(state["best"], run_id=run_id)
        print(
            "continuing",
            origin,
            "from epoch",
            cycle_start,
            "through",
            t["epochs"],
            flush=True,
        )
    (root / "prepared").mkdir(exist_ok=True)
    dump(root / "resolved_config.json", cfg)
    dump(root / "split_manifest.json", contract["split"])
    dump(root / "data_contract.json", dict(run_id=run_id, **contract))
    cache, coverage, checks = prepare(train, root, cfg)
    valid, vc, vchecks = prepare(val, root, cfg)
    coverage.update(vc)
    checks.update(vchecks)
    dump(root / "field_coverage.json", coverage)
    dump(root / "index_validation.json", checks)
    args = schema, train.meta["dimension"], cfg["architecture"]
    enc, head = IndexedMapEncoder(*args).to(device), DiagnosticHeads(*args).to(device)
    if not resume and not export_only and not prefix:
        if initialize:
            origin = initialize_trunk(enc, head, Path(initialize), contract)
            dump(root / "transfer.json", origin)
            print("initialized Nav2", origin, flush=True)
        else:
            enc.inventory.fit(train)
    opt = torch.optim.AdamW(
        parameter_groups(enc, head, t, initialize is not None),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
    )
    parameters = {
        key: sum(p.numel() for p in module.parameters())
        for key, module in (("encoder", enc), ("heads", head))
    }
    dump(
        root / "parameters.json",
        dict(
            **parameters,
            frozen_text=train.meta.get("parameters"),
            encoder_trainable=sum(
                p.numel() for p in enc.parameters() if p.requires_grad
            ),
        ),
    )
    weights = train.class_weights().to(device)
    if resume or (prefix and not export_only):
        history = state["history"]
        if len(history) != state["epoch"] or not history:
            raise ValueError("resume epoch")
        enc.load_state_dict(state["encoder"])
        head.load_state_dict(state["heads"])
        opt.load_state_dict(state["optimizer"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        save(root / "best_preservation.pt", state["best"])
        del state
    pools = {s: Pools(train.graphs[s]) for s in train.scenes}
    for epoch in range(len(history) + 1, t["epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = train_epoch(
            enc,
            head,
            opt,
            train,
            cache,
            cfg,
            weights,
            device,
            pools,
            scale,
            semantic,
            cycle_start,
            epoch,
        )
        report = evaluate(enc, head, val, valid, cfg, weights, device)
        history.append(
            dict(
                epoch=epoch,
                run_id=run_id,
                seed=seed,
                training=training,
                validation=report,
            )
        )
        winner = best(history)
        current = dict(
            version=VERSION,
            run_id=run_id,
            epoch=epoch,
            encoder=enc.state_dict(),
            heads=head.state_dict(),
        )
        selected = current if winner == epoch else load(root / "best_preservation.pt")
        if selected["run_id"] != run_id or selected["epoch"] != winner:
            raise ValueError("selection mismatch")
        save(
            root / "last.pt",
            dict(
                **current,
                optimizer=opt.state_dict(),
                history=history,
                best=selected,
                python_rng=random.getstate(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
            ),
        )
        if winner == epoch:
            save(root / "best_preservation.pt", current)
        dump(root / "history.json", history)
        line = f"{epoch} train={training['clean_loss']} val={report['clean_loss']} best={winner}"
        print(line, flush=True)
        with (root / "train.log").open("a") as log:
            print(line, file=log)
    dump(root / "history.json", history)
    winner = best(history)
    dump(
        root / "validation_by_building.json",
        history[winner - 1]["validation"]["buildings"],
    )
    if train_only:
        return
    chosen = load(root / "best_preservation.pt")
    if (
        chosen["version"] != VERSION
        or chosen["run_id"] != run_id
        or chosen["epoch"] != winner
    ):
        raise ValueError("bad checkpoint")
    enc.load_state_dict(chosen["encoder"])
    head.load_state_dict(chosen["heads"])
    enc.requires_grad_(False).eval()
    head.requires_grad_(False).eval()
    test = Dataset(prepared, "test", "neobert", vocabulary=train.vocabulary)
    independent, tc, ic = prepare(test, root, cfg)
    dump(root / "field_coverage.json", {**coverage, **tc})
    dump(root / "index_validation.json", {**checks, **ic})
    meta = dict(
        config_hash=identity(cfg),
        schema_hash=identity(schema),
        text_contract_hash=identity(
            [train.meta, train.versions["text_index.pt"], train.versions["neobert.pt"]]
        ),
        checkpoint_hash=identity(
            [run_id, winner, file_version(root / "best_preservation.pt")]
        ),
        run_id=run_id,
        epoch=winner,
    )
    bundle = dict(
        version=VERSION, config=cfg, schema=schema, text=train.meta, metadata=meta
    )
    save(root / "encoder_only.pt", dict(**bundle, encoder=chosen["encoder"]))
    save(root / "diagnostic_heads.pt", dict(**bundle, heads=chosen["heads"]))
    del opt, chosen
    reader = open_encoder(root / "encoder_only.pt", device)
    files, access = {}, {}
    folder = root / "memories"
    folder.mkdir(exist_ok=True)
    for name, ds, c in [
        ("train", train, cache),
        ("val", val, valid),
        ("test", test, independent),
    ]:
        report = evaluate(
            enc, head, ds, c, cfg, weights, device, root / f"predictions_{name}"
        )
        dump(root / f"evaluation_{name}.json", dict(**report, metadata=meta))
        print(
            f"Exporting {name}: {len(ds.scenes)} buildings, epoch {winner}", flush=True
        )
        for scene in ds.scenes:
            raw = load(ds.root / "graphs" / f"{scene}.pt")
            version = ds.versions[f"graphs/{scene}.pt"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                baseline = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            data = reader.encode_graph(
                raw,
                ds.graphs[scene]["text"],
                ds.meta,
                ds.ids[scene],
                raw["texts"],
                version,
            )
            elapsed = time.perf_counter() - start
            workspace = (
                torch.cuda.max_memory_allocated(device) - baseline
                if device.type == "cuda"
                else None
            )
            idx = c[scene][0]
            validate_index(raw, idx)
            with (
                torch.inference_mode(),
                precision(device, cfg["training"]["precision"]),
            ):
                original = enc(
                    clean_view(to_device(ds.graphs[scene], device)),
                    to_device(idx, device),
                )
            for key, value in vars(original).items():
                torch.testing.assert_close(value.cpu(), data[key], rtol=1e-4, atol=1e-5)

            del original, value
            path = folder / f"{scene}.pt"
            save(path, data)
            start = time.perf_counter()
            directory = load_memory(path, dict(scene=scene, **meta))
            access[scene] = dict(
                **verify(directory, data), load_and_check_s=time.perf_counter() - start
            )
            vectors = sum(
                data[k].numel() * 4
                for k in ("node_embeddings", "region_content", "region_topology")
            )
            files[scene] = dict(
                split=name,
                version=version,
                encoding_s=elapsed,
                encoding_extra_gpu_bytes=workspace,
                total_bytes=path.stat().st_size,
                vector_bytes=vectors,
                side_tables_and_container_bytes=path.stat().st_size - vectors,
            )
    dump(root / "memory_access_report.json", access)
    dump(
        root / "export_manifest.json",
        dict(
            **meta,
            files=files,
            parameters=parameters,
            memory_format=cfg["export"]["memory_format"],
            memory_dim=cfg["architecture"]["memory_dim"],
            encoding_total_s=sum(v["encoding_s"] for v in files.values()),
            encoding_peak_extra_gpu_bytes=max(
                (
                    v["encoding_extra_gpu_bytes"]
                    for v in files.values()
                    if v["encoding_extra_gpu_bytes"] is not None
                ),
                default=None,
            ),
            encoder_resident_bytes=sum(
                t.nbytes for t in reader.model.state_dict().values()
            ),
            total_bytes=sum(v["total_bytes"] for v in files.values()),
        ),
    )
