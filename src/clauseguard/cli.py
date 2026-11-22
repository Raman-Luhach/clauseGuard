"""`clauseguard` command line."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from clauseguard.config import DOCUMENT_TYPES, load_module_config
from clauseguard.errors import InputError, ModelNotAvailableError

app = typer.Typer(
    help="ClauseGuard: flag risky clauses in legal documents.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
data_app = typer.Typer(help="Download, prepare and describe datasets.", no_args_is_help=True)
models_app = typer.Typer(help="List and select trained runs.", no_args_is_help=True)
router_app = typer.Typer(help="The document-type router.", no_args_is_help=True)
joint_app = typer.Typer(
    help="The joint model over all three modules (an experiment).", no_args_is_help=True
)
app.add_typer(data_app, name="data")
app.add_typer(models_app, name="models")
results_app = typer.Typer(help="Move results from a GPU machine to this one.", no_args_is_help=True)
app.add_typer(router_app, name="router")
app.add_typer(results_app, name="results")
app.add_typer(joint_app, name="joint")
retrieval_app = typer.Typer(
    help="Retrieval models for Q&A and comparison (embedder and re-ranker).", no_args_is_help=True
)
app.add_typer(retrieval_app, name="retrieval")
console = Console(stderr=True)

Module = Annotated[str, typer.Argument(help=f"Module: {', '.join(DOCUMENT_TYPES)}")]


def _preparers():
    from clauseguard.data import contract, privacy, tos

    return {
        "tos": (tos.prepare_tos, tos.card_extras),
        "privacy": (privacy.prepare_privacy, privacy.card_extras),
        "contract": (contract.prepare_contract, contract.card_extras),
    }


def _module_preparer(module: str):
    preparers = _preparers()
    if module not in preparers:
        raise typer.BadParameter(
            f"no data preparation for {module!r} yet; available: {', '.join(preparers)}"
        )
    return preparers[module]


@data_app.command("download")
def data_download(
    targets: Annotated[
        list[str], typer.Argument(help="all, tos, privacy, contract, or a dataset name")
    ],
    force: Annotated[bool, typer.Option(help="Download again even if present")] = False,
) -> None:
    """Download datasets and verify their SHA-256 checksums."""
    from clauseguard.data.download import download, load_manifest, resolve_targets

    manifest = load_manifest()
    for name in resolve_targets(targets):
        console.print(
            f"[bold]{name}[/]: {manifest[name]['description']} ({manifest[name]['license']})"
        )
        try:
            path = download(name, force=force)
        except RuntimeError as exc:
            if not manifest[name].get("optional"):
                raise
            # Optional extras (e.g. CLAUDETTE's document names) must not stop a long run.
            console.print(f"  [yellow]skipped optional dataset:[/] {exc}")
            continue
        console.print(f"  ok -> {path}")


@data_app.command("prepare")
def data_prepare(module: Module) -> None:
    """Convert a module's dataset into its unit table (data/processed/<module>/units.parquet)."""
    from clauseguard.data.units import save_units
    from clauseguard.paths import units_path

    prepare, _ = _module_preparer(module)
    units = prepare()
    save_units(units, module)
    counts = units["split"].value_counts().to_dict()
    console.print(f"{len(units)} units {counts} -> {units_path(module)}")


@data_app.command("card")
def data_card(module: Module) -> None:
    """Write the data card for a module to data/data_cards/<module>.md."""
    from clauseguard.data.card import build_card
    from clauseguard.paths import data_cards_dir

    _, extras = _module_preparer(module)
    build_card(module, extras)
    console.print(f"written {data_cards_dir() / (module + '.md')}")


@app.command()
def train(
    module: Module,
    model: Annotated[str, typer.Option(help="Model name from configs/<module>.yaml")],
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    smoke: Annotated[bool, typer.Option(help="Tiny CPU run to check the pipeline works")] = False,
    device: Annotated[str, typer.Option(help="auto, cuda, mps or cpu")] = "auto",
) -> None:
    """Train one model and record the run (validation metrics, tuned thresholds)."""
    from clauseguard.models.train import train_run

    path = train_run(module, model, seed=seed, smoke=smoke, device=device, log=console.print)
    console.print(f"[green]done[/] -> {path}")


@app.command()
def smoke(modules: Annotated[list[str], typer.Argument(help="Modules to check")]) -> None:
    """Smoke-train every model in each module's config on CPU (run before the GPU session)."""
    from clauseguard.models.train import train_run

    failures = []
    for module in modules:
        for name in load_module_config(module).models:
            console.rule(f"{module} / {name}")
            try:
                train_run(module, name, smoke=True, log=console.print)
            except Exception as exc:  # report every failing model, not only the first
                failures.append(f"{module}/{name}: {exc}")
                console.print(f"[red]failed:[/] {exc}")
    if failures:
        raise RuntimeError("smoke runs failed:\n  " + "\n  ".join(failures))
    console.print("[green]all smoke runs passed[/]")


@app.command()
def cv(
    module: Module,
    model: Annotated[str, typer.Option(help="Baseline model name")] = "tfidf",
    folds: Annotated[int, typer.Option(help="Number of folds")] = 5,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
) -> None:
    """Grouped k-fold cross-validation of the TF-IDF baseline (never uses the test split)."""
    from clauseguard.evaluation.cv import cross_validate
    from clauseguard.paths import reports_dir

    report = cross_validate(module, model, folds, seed, log=console.print)
    for name, value in report["summary"].items():
        console.print(f"{name:20s} {value['mean']:.3f} ± {value['std']:.3f}")
    console.print(f"report -> {reports_dir() / f'{module}_cv_{model}.md'}")


@app.command("train-gpu")
def train_gpu(
    modules: Annotated[list[str], typer.Argument(help="Modules to train")],
    smoke: Annotated[bool, typer.Option(help="Tiny CPU run of the whole session")] = False,
    allow_cpu: Annotated[bool, typer.Option(help="Run without a CUDA GPU (slow)")] = False,
    device: Annotated[str, typer.Option(help="auto, cuda, mps or cpu")] = "auto",
) -> None:
    """The GPU session: every transformer, winner re-trained with 3 seeds, best one selected.
    Resumable: finished runs are skipped when you start it again."""
    from clauseguard.gpu import gpu_session

    summary = gpu_session(
        modules, smoke=smoke, device=device, allow_cpu=allow_cpu, log=console.print
    )
    for module, entry in summary.items():
        console.print(f"[green]{module}[/]: winner {entry['winner']}, selected {entry['selected']}")


@app.command()
def retune(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    target_recall: Annotated[
        float | None,
        typer.Option(help="Any-risk recall to reach on validation (default: module config)"),
    ] = None,
) -> None:
    """Re-tune a finished run's thresholds on validation (e.g. for higher recall); no training."""
    from clauseguard.models.retune import retune_run

    result = retune_run(module, run, target_any_recall=target_recall, log=console.print)
    console.print(f"[green]{result['run']}[/]: thresholds {result['thresholds']['method']}")


@app.command("final-report")
def final_report_cmd(
    modules: Annotated[list[str], typer.Argument(help="Modules to report")],
    final: Annotated[
        bool, typer.Option(help="Also evaluate the test split (once, at the end)")
    ] = False,
) -> None:
    """Results table for the report: validation for every model; test with --final."""
    from clauseguard.evaluation.final import final_report
    from clauseguard.paths import reports_dir

    final_report(modules, final=final, log=console.print)
    console.print(f"report -> {reports_dir() / 'final_results.md'}")


@app.command("package-models")
def package_models_cmd(
    out: Annotated[Path, typer.Argument(help="Output folder, e.g. deploy/models")],
    modules: Annotated[list[str] | None, typer.Option("--module", help="Default: all")] = None,
) -> None:
    """Copy each module's served run (ONNX for transformers, no torch weights) for deployment."""
    from clauseguard.config import available_modules
    from clauseguard.deploy import package_models

    package_models(out, modules or available_modules(), log=console.print)
    console.print(f"packaged -> {out}")


@app.command()
def robustness(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    n: Annotated[int, typer.Option(help="Validation units to perturb")] = 200,
) -> None:
    """Perturbations, paraphrases, negations, unrelated text and a 50k-word document."""
    from clauseguard.evaluation.robustness import run_robustness
    from clauseguard.paths import reports_dir

    run_robustness(module, run, n=n, log=console.print)
    console.print(f"report -> {reports_dir() / f'{module}_robustness.md'}")


@app.command()
def benchmark(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    repeats: Annotated[int, typer.Option(help="Runs per document size")] = 5,
) -> None:
    """Latency per stage for short, medium and long documents (CPU, no cache)."""
    from clauseguard.evaluation.benchmark import run_benchmark
    from clauseguard.paths import reports_dir

    run_benchmark(module, run, repeats=repeats, log=console.print)
    console.print(f"report -> {reports_dir() / f'{module}_benchmark.md'}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port")] = 8000,
    preload: Annotated[bool, typer.Option(help="Load every ready model at start-up")] = True,
) -> None:
    """Start the REST API and web UI."""
    import uvicorn

    from clauseguard.config import available_modules
    from clauseguard.pipeline import get_analyzer

    if preload:
        for module in available_modules():
            try:
                analyzer = get_analyzer(module)
                # one tiny prediction, so the first visitor doesn't pay for runtime warm-up
                analyzer.model.predict_proba(["You agree to these terms by using the service."])
                console.print(f"loaded {module}")
            except ModelNotAvailableError as exc:
                console.print(f"[yellow]{module} unavailable:[/] {exc}")
        from clauseguard.router import get_router

        try:
            get_router().detect("These terms of service apply to your use of the website. " * 20)
            console.print("loaded the document-type router")
        except ModelNotAvailableError as exc:
            console.print(f"[yellow]router unavailable:[/] {exc}")
    console.print(f"starting ClauseGuard on http://{host}:{port} ...")
    # uvicorn logs "Uvicorn running on ..." once the server actually accepts requests
    uvicorn.run("clauseguard.web.app:app", host=host, port=port, log_level="info")


@app.command()
def monitor(
    hours: Annotated[float | None, typer.Option(help="Only the last N hours")] = None,
) -> None:
    """Summarise logged traffic (metadata only) and flag drift against validation baselines."""
    from datetime import timedelta

    from clauseguard.config import available_modules
    from clauseguard.models.runs import read_json, resolve_run
    from clauseguard.monitoring import log_dir, summarize

    baselines = {}
    for module in available_modules():
        try:
            meta = read_json(resolve_run(module) / "meta.json")
        except Exception:  # no trained model for this module yet
            continue
        if "monitoring_baseline" in meta:
            baselines[module] = meta["monitoring_baseline"]
    summary = summarize(timedelta(hours=hours) if hours else None, baselines)
    if not summary:
        console.print(f"no events in {log_dir() / 'events.jsonl'}")
        return
    typer.echo(json.dumps(summary, indent=2))
    for doc_type, entry in summary.items():
        for d in entry["drift"]:
            console.print(f"[yellow]drift[/] {doc_type}: {d}")


@app.command("llm-compare")
def llm_compare_cmd(
    module: Module,
    n: Annotated[int, typer.Option(help="Units to sample (half labelled)")] = 200,
    split: Annotated[str, typer.Option(help="validation or test")] = "validation",
    final: Annotated[bool, typer.Option(help="Required for the test split")] = False,
    repeats: Annotated[int, typer.Option(help="Times the LLM labels the sample")] = 2,
) -> None:
    """Zero-shot Claude classification vs. the classifier (calls the API; costs money)."""
    from clauseguard.evaluation.llm_compare import llm_compare
    from clauseguard.paths import reports_dir

    llm_compare(module, n=n, split=split, final=final, repeats=repeats, log=console.print)
    console.print(f"report -> {reports_dir() / f'{module}_llm_compare.md'}")


@app.command("export-onnx")
def export_onnx_cmd(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    quantize: Annotated[bool, typer.Option(help="Also write a dynamic INT8 model")] = True,
    compare: Annotated[bool, typer.Option(help="Compare F1/speed on validation and pick")] = True,
) -> None:
    """Export a fine-tuned transformer run to ONNX so it can be served without PyTorch."""
    from clauseguard.data.units import label_matrix, load_units
    from clauseguard.models.onnx import compare_backends, export_onnx
    from clauseguard.models.runs import read_json, resolve_run

    cfg = load_module_config(module)
    path = resolve_run(module, run, cfg.selection_metric)
    if read_json(path / "meta.json")["model_type"] != "transformer":
        console.print(f"{module}: serves {path.name}, not a transformer; nothing to export")
        return
    export_onnx(path, quantize=quantize, log=console.print)
    if compare:
        units = load_units(module)
        val = units[units["split"] == "validation"]
        by_label = read_json(path / "thresholds.json")
        compare_backends(
            path,
            val["text"].tolist(),
            label_matrix(val["labels"], cfg.label_ids),
            [by_label[label] for label in cfg.label_ids],
            cfg.label_ids,
            log=console.print,
        )


@app.command()
def screening(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    flags_kept: Annotated[
        float, typer.Option(help="Share of the transformer's flags the screen must keep")
    ] = 0.99,
) -> None:
    """Let the TF-IDF model screen units so the transformer reads fewer (faster analysis)."""
    from clauseguard.models.screening import screen_run

    screen_run(module, run, flags_kept=flags_kept, log=console.print)


@app.command("optimize-onnx")
def optimize_onnx_cmd(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
) -> None:
    """Add a graph-optimised variant to an existing ONNX export (no PyTorch needed), compare
    it with the fp32 graph on validation, and serve it if it is faster at the same accuracy."""
    from clauseguard.data.units import label_matrix, load_units
    from clauseguard.models.onnx import EXPORT_DIR, compare_backends, optimize_graph
    from clauseguard.models.runs import read_json, resolve_run

    cfg = load_module_config(module)
    path = resolve_run(module, run, cfg.selection_metric)
    onnx_dir = path / EXPORT_DIR
    if not (onnx_dir / "model.onnx").exists():
        console.print(f"[red]{path.name} has no fp32 ONNX graph; run export-onnx first[/]")
        raise typer.Exit(1)
    meta = json.loads((onnx_dir / "onnx.json").read_text())
    if optimize_graph(onnx_dir / "model.onnx", onnx_dir / "model.opt.onnx", log=console.print):
        meta["files"] = {**meta["files"], "fp32": "model.onnx", "fp32-opt": "model.opt.onnx"}
        (onnx_dir / "onnx.json").write_text(json.dumps(meta, indent=2))
    units = load_units(module)
    val = units[units["split"] == "validation"]
    by_label = read_json(path / "thresholds.json")
    compare_backends(
        path,
        val["text"].tolist(),
        label_matrix(val["labels"], cfg.label_ids),
        [by_label[label] for label in cfg.label_ids],
        cfg.label_ids,
        log=console.print,
    )


@app.command()
def evaluate(
    module: Module,
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    split: Annotated[str, typer.Option(help="validation or test")] = "validation",
    final: Annotated[bool, typer.Option(help="Required for the test split")] = False,
) -> None:
    """Evaluate a run; writes metrics, an error CSV and a markdown report into the run folder."""
    from clauseguard.evaluation.evaluate import evaluate_run

    try:
        metrics, path = evaluate_run(module, run, split, final=final)
    except (ValueError, ModelNotAvailableError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(
        f"{path.name} on {split}: micro-F1 {metrics['micro']['f1']:.3f}  "
        f"macro-F1 {metrics['macro_f1']:.3f}  macro PR-AUC {metrics['macro_pr_auc']:.3f}  "
        f"any-risk recall {metrics['any_risk']['recall']:.3f}"
    )
    console.print(f"report -> {path / f'report_{split}.md'}")


def _fmt(x) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


@models_app.command("list")
def models_list(module: Module) -> None:
    """List completed runs with validation (and final test) metrics."""
    from clauseguard.models.runs import list_runs, read_json, selected_file

    selected_path = selected_file(module)
    selected = read_json(selected_path)["run_id"] if selected_path.exists() else None
    table = Table(title=f"{module} runs")
    for col in (
        "run",
        "model",
        "seed",
        "val micro-F1",
        "val macro-F1",
        "val PR-AUC",
        "test macro-F1",
    ):
        table.add_column(col)
    for run in list_runs(module):
        val, test = run["metrics_validation"], run["metrics_test"]
        name = run["run_id"] + (" [selected]" if run["run_id"] == selected else "")
        table.add_row(
            name,
            run["model"],
            str(run["seed"]),
            _fmt(val["micro"]["f1"]),
            _fmt(val["macro_f1"]),
            _fmt(val["macro_pr_auc"]),
            _fmt(test["macro_f1"]) if test else "–",
        )
    Console().print(table)


@models_app.command("select")
def models_select(module: Module, run: Annotated[str, typer.Argument(help="Run id")]) -> None:
    """Choose which run the analyzer, API and UI use for a module."""
    from clauseguard.models.runs import select_run

    path = select_run(module, run)
    console.print(f"{module} now uses {path.name}")


SEVERITY_STYLE = {
    "high": "bold red",
    "medium": "dark_orange",
    "low": "yellow",
    "protective": "green",
    "info": "cyan",
}


@router_app.command("train")
def router_train() -> None:
    """Train the document-type router (CPU, about a minute); report in reports/generated."""
    from clauseguard.router import train_router

    train_router(log=console.print)
    console.print("[green]router saved[/]")


@results_app.command("pack")
def results_pack(
    out: Annotated[Path, typer.Argument(help="Archive to write, e.g. clauseguard-results.tgz")],
    modules: Annotated[list[str] | None, typer.Option("--module", help="Default: all")] = None,
) -> None:
    """On the GPU machine: archive every finished run (no PyTorch weights) and the reports."""
    from clauseguard.config import available_modules
    from clauseguard.results import pack_results

    pack_results(out, modules or available_modules(), log=console.print)


@results_app.command("import")
def results_import(
    archive: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Results .tgz")],
) -> None:
    """On the Mac: add a GPU session's runs and serve, per module, the better of the run
    served so far and the session's selected run (on validation)."""
    from clauseguard.results import import_results

    import_results(archive, log=console.print)
    console.print(
        "next: [bold]make after-import[/] (results table, robustness, latency, packaging)"
    )


@joint_app.command("train")
def joint_train(
    smoke: Annotated[bool, typer.Option(help="Tiny CPU run to check the pipeline works")] = False,
    final: Annotated[bool, typer.Option(help="Also evaluate the test split (once)")] = False,
    seed: Annotated[int, typer.Option(help="Random seed")] = 13,
    device: Annotated[str, typer.Option(help="auto, cuda, mps or cpu")] = "auto",
) -> None:
    """Train one model on the sentences of all three modules; compare with the specialists."""
    from clauseguard.joint import train_joint

    path = train_joint(seed=seed, smoke=smoke, device=device, final=final, log=console.print)
    console.print(f"[green]done[/] -> {path}")


@joint_app.command("report")
def joint_report() -> None:
    """Rewrite reports/generated/joint_results.md for the latest joint run."""
    from clauseguard.joint import latest_joint_run, write_joint_report

    run = latest_joint_run()
    if run is None:
        console.print("[red]no joint run; train one with `clauseguard joint train`[/]")
        raise typer.Exit(1)
    console.print(f"report -> {write_joint_report(run)}")


@app.command()
def detect(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF or text file")],
) -> None:
    """Suggest the document type of a file (terms of service, privacy policy or contract)."""
    from clauseguard.pipeline import detect as run_detect
    from clauseguard.pipeline import load_document

    try:
        detection = run_detect(load_document(path=file))
    except InputError as exc:
        console.print(f"[red]{exc.message}[/] ({exc.code})")
        raise typer.Exit(2) from exc
    if detection is None:
        console.print("[red]no router; train it with `clauseguard router train`[/]")
        raise typer.Exit(1)
    typer.echo(json.dumps(detection.as_dict(), indent=2))


def _print_result(result) -> None:
    cfg = load_module_config(result.document_type)
    chosen = " (detected automatically)" if result.type_source == "router" else ""
    console.print(
        f"\n[bold]{cfg.display_name}[/]{chosen} · {result.n_words:,} words · {result.n_units} "
        f"units · model {result.model.run_id}"
    )
    console.print(
        f"Risk score [bold]{result.risk_score}[/] / 100 ([bold]{result.risk_band}[/]) · "
        f"{len(result.findings)} flagged clauses {result.severity_counts}"
    )
    table = Table(show_lines=True)
    for col in ("severity", "category", "page", "clause", "explanation"):
        table.add_column(col, overflow="fold")
    for f in result.findings:
        style = SEVERITY_STYLE.get(f.severity, "")
        names = ", ".join(f"{label.name} ({label.score:.2f})" for label in f.labels)
        table.add_row(f"[{style}]{f.severity}[/]", names, str(f.page or "–"), f.text, f.explanation)
    Console().print(table)
    missing = [c for c in result.protection_check if c.status == "missing"]
    present = [c for c in result.protection_check if c.status == "present"]
    if result.protection_check:
        console.print(f"[bold]Protection check:[/] {len(present)} found, {len(missing)} missing")
        for check in missing:
            console.print(f"  [red]missing[/] {check.name}: {check.why}")
        for check in present:
            console.print(f"  [green]found[/]   {check.name} ({check.evidence.clause_id})")
    for warning in result.warnings:
        console.print(f"[yellow]note:[/] {warning}")


@app.command()
def analyze(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF or text file")],
    doc_type: Annotated[
        str,
        typer.Option(
            "--type",
            "-t",
            help=f"Document type: {', '.join(DOCUMENT_TYPES)}; auto (detect it); or all (run "
            "every analyzer, or a comma-separated list such as tos,privacy)",
        ),
    ] = "auto",
    run: Annotated[str | None, typer.Option(help="Run id (default: selected or best run)")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the JSON report to this file")] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the JSON report to stdout")
    ] = False,
) -> None:
    """Analyse a document. The type is detected unless you give it with --type."""
    from clauseguard.pipeline import analyze as run_analysis
    from clauseguard.pipeline import analyze_combined

    combined = doc_type == "all" or "," in doc_type
    try:
        if combined:
            types = None if doc_type == "all" else [t.strip() for t in doc_type.split(",")]
            result = analyze_combined(types, path=file)
        else:
            result = run_analysis(doc_type, path=file, run_id=run)
    except InputError as exc:
        console.print(f"[red]{exc.message}[/] ({exc.code})")
        raise typer.Exit(2) from exc
    except ModelNotAvailableError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    report = result.model_dump(mode="json")
    if out:
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"report -> {out}")
    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return
    for single in result.results if combined else [result]:
        _print_result(single)
    console.print(f"[dim]{result.disclaimer}[/]")


def _input_error(exc: Exception) -> typer.Exit:
    if isinstance(exc, InputError):
        console.print(f"[red]{exc.message}[/] ({exc.code})")
        return typer.Exit(2)
    console.print(f"[red]{exc}[/]")
    return typer.Exit(1)


@app.command()
def ask(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF or text file")],
    question: Annotated[str, typer.Argument(help="Your question, in quotes")],
    doc_type: Annotated[
        str, typer.Option("--type", "-t", help="tos, privacy, contract or auto")
    ] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Print the JSON answer")] = False,
) -> None:
    """Ask a question about a document; the answer cites the clauses it is based on."""
    from clauseguard.pipeline import ask as run_ask

    try:
        answer = run_ask(doc_type, question, path=file)
    except (InputError, ModelNotAvailableError) as exc:
        raise _input_error(exc) from exc
    if as_json:
        typer.echo(json.dumps(answer.model_dump(mode="json"), indent=2))
        return
    console.print(f"[bold]{answer.answer}[/]")
    for c in answer.citations:
        labels = f" [dim]({', '.join(c.labels)})[/]" if c.labels else ""
        console.print(f"  [cyan]{c.clause_id}[/]{labels} {c.text}")
    for warning in answer.warnings:
        console.print(f"[yellow]note:[/] {warning}")
    source = "Claude" if answer.source == "llm" else "retrieval only (no LLM configured)"
    console.print(
        f"[dim]{source} · {answer.retrieval} · {answer.timings_ms['total']:.0f} ms · "
        f"{answer.disclaimer}[/]"
    )


@app.command()
def compare(
    old: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Old version / document A")
    ],
    new: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="New version / document B")
    ],
    doc_type: Annotated[
        str, typer.Option("--type", "-t", help="tos, privacy, contract or auto")
    ] = "auto",
    show_all: Annotated[
        bool, typer.Option("--all", help="Also list changes that do not affect risk")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the JSON comparison")] = False,
) -> None:
    """Compare two documents (or two versions): clauses added, removed and changed."""
    from clauseguard.pipeline import compare as run_compare

    try:
        result = run_compare(doc_type, old_path=old, new_path=new)
    except (InputError, ModelNotAvailableError) as exc:
        raise _input_error(exc) from exc
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
        return
    console.print(
        f"[bold]Verdict: {result.verdict}[/] ({result.document_type_name}; "
        + ", ".join(f"{v} {k}" for k, v in result.counts.items())
        + ")"
    )
    for line in result.summary:
        console.print(f"  • {line}")
    style = {"worse": "red", "better": "green", "mixed": "yellow", "neutral": "dim"}
    for change in result.changes:
        if not show_all and change.effect == "neutral" and not change.risk_relevant:
            continue
        ids = " → ".join(
            x
            for x in (
                change.old and f"A:{change.old.clause_id}",
                change.new and f"B:{change.new.clause_id}",
            )
            if x
        )
        console.print(
            f"[{style[change.effect]}]{change.kind:8s} {change.effect:8s}[/] "
            f"{ids}  {change.summary}"
        )
        if change.old is not None:
            console.print(f"    [dim]A:[/] {change.old.text}")
        if change.new is not None:
            console.print(f"    [dim]B:[/] {change.new.text}")
    for warning in result.warnings:
        console.print(f"[yellow]note:[/] {warning}")
    console.print(f"[dim]{result.disclaimer}[/]")


@app.command()
def agent(
    message: Annotated[str, typer.Argument(help="What you want to know, in quotes")],
    files: Annotated[
        list[Path],
        typer.Argument(exists=True, dir_okay=False, help="One or two documents (A, then B)"),
    ],
    doc_type: Annotated[
        str, typer.Option("--type", "-t", help="tos, privacy, contract or auto")
    ] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Print the JSON result")] = False,
) -> None:
    """Let the agent plan the analysis of one or two documents for a request."""
    from clauseguard.pipeline import run_agent

    if not 1 <= len(files) <= 2:
        console.print("[red]Give one or two documents.[/]")
        raise typer.Exit(2)
    documents, pdfs = {}, {}
    for doc, path in zip("AB", files, strict=False):
        if path.suffix.lower() == ".pdf":
            pdfs[doc] = path.read_bytes()
        else:
            documents[doc] = path.read_text(encoding="utf-8", errors="replace")
    try:
        run = run_agent(
            message,
            documents=documents,
            pdfs=pdfs,
            document_type=None if doc_type == "auto" else doc_type,
        )
    except (InputError, ModelNotAvailableError) as exc:
        raise _input_error(exc) from exc
    if as_json:
        typer.echo(json.dumps(run.model_dump(mode="json"), indent=2))
        return
    console.print(run.answer)
    console.print()
    for c in run.citations:
        console.print(f"  [cyan]{c.document}:{c.clause_id}[/] {c.text}")
    console.print(
        f"[dim]steps: {' → '.join(s.tool for s in run.steps) or 'none'} · "
        f"{'Claude' if run.source == 'llm' else 'planner (no LLM)'} · "
        f"{run.timings_ms['total'] / 1000:.1f} s[/]"
    )
    for warning in run.warnings:
        console.print(f"[yellow]note:[/] {warning}")
    console.print(f"[dim]{run.disclaimer}[/]")


@retrieval_app.command("download")
def retrieval_download(
    force: Annotated[bool, typer.Option(help="Download again even if present")] = False,
) -> None:
    """Download the sentence embedder and the re-ranker (pinned, checksum-verified)."""
    from clauseguard.assistant.embeddings import download, reset

    for path in download(force=force):
        console.print(f"[green]ok[/] {path}")
    reset()


@retrieval_app.command("status")
def retrieval_status() -> None:
    """Which retrieval models are installed."""
    from clauseguard.assistant.embeddings import MODELS, installed, model_dir

    for model in MODELS:
        mark = "[green]installed[/]" if installed(model) else "[yellow]missing[/]"
        console.print(
            f"{model.name:9s} {mark}  {model.repo}@{model.revision[:8]}  {model_dir(model)}"
        )


@app.command("evaluate-assistant")
def evaluate_assistant() -> None:
    """Evaluate Q&A, comparison, missing protections and latency on eval/ (see
    docs/ASSISTANT.md). Uses Claude when CLAUSEGUARD_LLM=anthropic."""
    from clauseguard.evaluation.assistant import evaluate

    evaluate(log=console.print)


def main() -> None:
    """Console entry point: expected failures print one clear line instead of a traceback."""
    try:
        app()
    except (InputError, ModelNotAvailableError, FileNotFoundError, ValueError, RuntimeError) as exc:
        if os.environ.get("CLAUSEGUARD_DEBUG"):
            raise
        console.print(f"[red]error:[/] {getattr(exc, 'message', exc)}")
        console.print("[dim]set CLAUSEGUARD_DEBUG=1 for the full traceback[/]")
        sys.exit(1)
