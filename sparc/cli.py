import argparse
import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import diagnostics
from .client import Client, DecisionError, canonical
from .config import MODELS, Config, environment
from .conll import ConllExperiment
from .conll import load_run as load_conll_run
from .conll_data import (
    SELECTED_SHA256,
    SOURCE_SHA256,
    SOURCE_URL,
    load_diagnostic,
    prepare_diagnostic,
)
from .conll_metrics import analyze as analyze_conll
from .conll_metrics import markdown as markdown_conll
from .cross_task import ANLI_URL, TREC_MIRROR, VERIFIERS_URL, prepare_cross_task
from .datasets import (
    TREC_OPTIONS,
    TREC_URL,
    download,
    load,
    prepare,
    prepare_confirmation,
    prepare_reflection_development,
)
from .logger import Logger
from .metrics import analyze, markdown
from .repeated import RepeatedExperiment, load_run, replay, write_json
from .repeated_metrics import analyze as analyze_repeated
from .repeated_metrics import markdown as markdown_repeated
from .runner import Experiment, provenance


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(
        prog="sparc",
        description="SPARC: same-peer averaging and repeat controls for decision-model rejudgment"
    )
    command.add_argument("--env-file", type=Path)
    command.add_argument("--log-dir", type=Path, default=Path("logs"))
    commands = command.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "prepare", help="Download public data and select development samples"
    )
    download.add_argument("--data-dir", type=Path, default=Path("data"))
    download.add_argument("--trec-per-class", type=int, default=5)
    download.add_argument("--halu-sources", type=int, default=15)
    download.add_argument("--seed", type=int, default=42)
    download.add_argument("--trec-url", default=TREC_URL, help="Explicit TREC source or mirror URL")
    confirmation = commands.add_parser(
        "prepare-confirmation", help="Freeze non-overlapping HaluEval source pairs"
    )
    confirmation.add_argument("--data-dir", type=Path, default=Path("data/confirmation"))
    confirmation.add_argument("--raw-file", type=Path, required=True)
    confirmation.add_argument("--exclude-data", type=Path, required=True)
    confirmation.add_argument("--sources", type=int, default=100)
    confirmation.add_argument("--seed", type=int, default=20261201)
    reflection = commands.add_parser(
        "prepare-reflection", help="Prepare old development and fresh reflection samples"
    )
    reflection.add_argument("--raw-file", type=Path, required=True)
    reflection.add_argument("--pilot-data", type=Path, required=True)
    reflection.add_argument("--exclude-data", type=Path, action="append", required=True)
    reflection.add_argument(
        "--development-dir", type=Path, default=Path("data/reflection-development")
    )
    reflection.add_argument("--data-dir", type=Path, default=Path("data/reflection-confirmation"))
    reflection.add_argument("--sources", type=int, default=60)
    reflection.add_argument("--seed", type=int, default=20261202)
    mechanism = commands.add_parser(
        "prepare-confidence", help="Reuse observed samples for confidence interventions"
    )
    mechanism.add_argument("--pilot-data", type=Path, required=True)
    mechanism.add_argument("--data-dir", type=Path, default=Path("data/confidence-mechanism"))
    probe = commands.add_parser(
        "probe", help="Make three small billable native API contract checks"
    )
    probe.add_argument("--output", type=Path, default=Path("results/probe.json"))
    run = commands.add_parser("run", help="Run a bounded pilot or fixed-reviewer confirmation")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--results-dir", type=Path, default=Path("results"))
    run.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    run.add_argument(
        "--study",
        choices=[
            "pilot",
            "halu-confirmation",
            "reflection-development",
            "reflection-confirmation",
            "confidence-mechanism",
            "cross-task-confidence",
        ],
        default="pilot",
    )
    run.add_argument(
        "--run-name", default=datetime.now(timezone.utc).strftime("pilot-%Y%m%dT%H%M%SZ")
    )
    analyze_command = commands.add_parser("analyze", help="Regenerate reports without model calls")
    analyze_command.add_argument("--data-dir", type=Path, default=Path("data"))
    analyze_command.add_argument("--run-dir", type=Path, required=True)
    diagnose_command = commands.add_parser(
        "diagnose", help="Offline confidence and peer-stratum diagnostics"
    )
    diagnose_command.add_argument("--data-dir", type=Path, required=True)
    diagnose_command.add_argument("--run-dir", type=Path, required=True)
    diagnose_command.add_argument("--output-dir", type=Path, required=True)
    cross_task = commands.add_parser("prepare-cross-task", help="Fresh ANLI/TREC mechanism pilot")
    cross_task.add_argument("--data-dir", type=Path, default=Path("data/cross-task-confidence"))
    cross_task.add_argument("--anli-archive", type=Path, default=Path("data/raw/anli_v1.0.zip"))
    cross_task.add_argument(
        "--verifier-labels", type=Path, default=Path("data/raw/anli_verifiers.jsonl")
    )
    cross_task.add_argument("--trec-file", type=Path, required=True)
    cross_task.add_argument("--trec-url", default=TREC_MIRROR)
    cross_task.add_argument("--exclude-data", type=Path, action="append", required=True)
    cross_task.add_argument("--anli-per-class", type=int, default=6)
    cross_task.add_argument("--trec-per-class", type=int, default=3)
    cross_task.add_argument("--seed", type=int, default=20261202)
    repeated_prepare = commands.add_parser(
        "prepare-repeated", help="Freeze verified R3/test and new TREC sources"
    )
    repeated_prepare.add_argument("--data-dir", type=Path, default=Path("data/repeated-pipeline"))
    repeated_prepare.add_argument("--anli-archive", type=Path, required=True)
    repeated_prepare.add_argument("--verifier-labels", type=Path, required=True)
    repeated_prepare.add_argument("--trec-file", type=Path, required=True)
    repeated_prepare.add_argument("--exclude-data", type=Path, action="append", required=True)
    repeated_prepare.add_argument("--anli-per-class", type=int, default=40)
    repeated_prepare.add_argument("--trec-per-class", type=int, default=20)
    repeated_prepare.add_argument("--seed", type=int, default=2026120202)
    repeated_run = commands.add_parser(
        "run-repeated", help="Run two fresh full-pipeline replicates with a shared budget"
    )
    repeated_run.add_argument("--data-dir", type=Path, default=Path("data/repeated-pipeline"))
    repeated_run.add_argument("--results-dir", type=Path, default=Path("results"))
    repeated_run.add_argument("--cache-dir", type=Path, default=Path(".cache/repeated-pipeline"))
    repeated_run.add_argument(
        "--run-name", default=datetime.now(timezone.utc).strftime("repeated-%Y%m%dT%H%M%SZ")
    )
    conll_prepare = commands.add_parser(
        "prepare-conll", help="Freeze the paired GLUE linguistic diagnostic dataset"
    )
    conll_prepare.add_argument("--data-dir", type=Path, default=Path("data/conll-diagnostic"))
    conll_prepare.add_argument(
        "--raw-file", type=Path, default=Path("data/raw/diagnostic-full.tsv")
    )
    conll_run = commands.add_parser(
        "run-conll", help="Run the bounded role-crossed linguistic diagnostic study"
    )
    conll_run.add_argument("--data-dir", type=Path, default=Path("data/conll-diagnostic"))
    conll_run.add_argument("--results-dir", type=Path, default=Path("results"))
    conll_run.add_argument("--cache-dir", type=Path, default=Path(".cache/conll-diagnostic"))
    conll_run.add_argument(
        "--run-name", default=datetime.now(timezone.utc).strftime("conll-%Y%m%dT%H%M%SZ")
    )
    conll_analyze = commands.add_parser("analyze-conll", help="Recompute CoNLL metrics offline")
    conll_analyze.add_argument("--data-dir", type=Path, default=Path("data/conll-diagnostic"))
    conll_analyze.add_argument("--run-dir", type=Path, required=True)
    for name, help_text in (
        ("analyze-repeated", "Recompute source-clustered metrics offline"),
        ("replay-repeated", "Strict offline replay of original successes and failures"),
    ):
        repeated_offline = commands.add_parser(name, help=help_text)
        repeated_offline.add_argument("--data-dir", type=Path, required=True)
        repeated_offline.add_argument("--run-dir", type=Path, required=True)
        if name == "replay-repeated":
            repeated_offline.add_argument("--output-dir", type=Path, required=True)
    return command


def main(argv=None) -> int:
    arguments = parser().parse_args(argv)
    os.umask(0o077)
    logger = None
    try:
        values = environment(arguments.env_file)
        logger = Logger(arguments.log_dir, values, (values.get("SPARC_API_KEY", ""),))
        if arguments.command == "prepare-conll":
            download(SOURCE_URL, arguments.raw_file, max_bytes=1_000_000)
            manifest = prepare_diagnostic(arguments.data_dir, arguments.raw_file)
            logger.info(
                "Conll diagnostic samples frozen",
                samples=manifest["samples"],
                pairs=manifest["independent_groups"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "analyze-conll":
            samples, _, metadata, records = load_conll_run(arguments.data_dir, arguments.run_dir)
            metrics = analyze_conll(
                samples,
                records,
                metadata["seed"],
                metadata["analysis"]["bootstrap_draws"],
                metadata["dataset"]["tags_by_group"],
            )
            write_json(arguments.run_dir / "metrics.json", metrics)
            (arguments.run_dir / "report.md").write_text(markdown_conll(metrics), encoding="utf-8")
            logger.info("Conll diagnostic offline analysis saved", records=len(records))
            return 0
        if arguments.command == "run-conll":
            config = Config.load(
                {
                    "SPARC_MAX_RPS": "2",
                    "SPARC_WORKERS": "2",
                    "SPARC_TIMEOUT": "30",
                    "SPARC_MAX_ATTEMPTS": "2",
                    "SPARC_MAX_CALLS": "15000",
                    "SPARC_MAX_COST_CNY": "20",
                    **values,
                }
            )
            if (
                config.max_rps > 2
                or config.workers > 2
                or config.timeout > 30
                or config.max_attempts > 2
                or config.max_calls > 15000
                or config.max_cost_cny > 20
            ):
                raise ValueError("Conll limits cannot exceed the frozen diagnostic protocol")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_name):
                raise ValueError("Run name must be a simple directory name")
            samples, manifest = load_diagnostic(arguments.data_dir)
            if (
                manifest.get("source_sha256") != SOURCE_SHA256
                or manifest["subset_sha256"] != SELECTED_SHA256
                or len(samples) != 1098
                or manifest["independent_groups"] != 549
            ):
                raise ValueError("Run requires the exact frozen CoNLL diagnostic sample")
            metadata = ConllExperiment(
                config,
                logger,
                arguments.results_dir / arguments.run_name,
                arguments.cache_dir / arguments.run_name,
            ).run(samples, manifest, manifest["seed"])
            return 0 if metadata["failures"] == 0 else 1
        if arguments.command == "prepare-repeated":
            manifest = prepare_cross_task(
                arguments.data_dir,
                arguments.anli_archive,
                arguments.verifier_labels,
                arguments.trec_file,
                tuple(arguments.exclude_data),
                arguments.anli_per_class,
                arguments.trec_per_class,
                arguments.seed,
                split="test",
                purpose="repeated_pipeline_confirmation",
            )
            logger.info(
                "Repeated pipeline samples frozen",
                samples=manifest["samples"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "replay-repeated":
            replay(arguments.data_dir, arguments.run_dir, arguments.output_dir, logger)
            return 0
        if arguments.command == "analyze-repeated":
            samples, _, metadata, records = load_run(arguments.data_dir, arguments.run_dir)
            metrics = analyze_repeated(
                samples,
                records,
                metadata["seed"],
                bootstrap_draws=metadata["analysis"]["bootstrap_draws"],
            )
            write_json(arguments.run_dir / "metrics.json", metrics)
            (arguments.run_dir / "report.md").write_text(
                markdown_repeated(metrics, metadata), encoding="utf-8"
            )
            logger.info("Repeated source-clustered analysis saved", records=len(records))
            return 0
        if arguments.command == "run-repeated":
            config = Config.load(
                {
                    "SPARC_MAX_RPS": "1",
                    "SPARC_MAX_CALLS": "6000",
                    "SPARC_MAX_COST_CNY": "6",
                    **values,
                }
            )
            if (
                config.max_rps > 1
                or config.workers > 2
                or config.timeout > 30
                or config.max_attempts > 2
                or config.max_calls > 6000
                or config.max_cost_cny > 6
            ):
                raise ValueError("Repeated limits cannot exceed the approved protocol")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_name):
                raise ValueError("Run name must be a simple directory name")
            samples, manifest = load(arguments.data_dir)
            metadata = RepeatedExperiment(
                config,
                logger,
                arguments.results_dir / arguments.run_name,
                arguments.cache_dir / arguments.run_name,
            ).run(samples, manifest, manifest["seed"])
            return 0 if metadata["failures"] == 0 else 1
        if arguments.command == "prepare-confidence":
            manifest = prepare_reflection_development(
                arguments.data_dir, arguments.pilot_data, "confidence_mechanism_exploration"
            )
            logger.info(
                "Confidence mechanism samples prepared",
                samples=manifest["samples"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "prepare-cross-task":
            if arguments.data_dir.exists():
                raise ValueError("Cross-task output directory must be new")
            download(ANLI_URL, arguments.anli_archive, max_bytes=25_000_000)
            download(VERIFIERS_URL, arguments.verifier_labels)
            manifest = prepare_cross_task(
                arguments.data_dir,
                arguments.anli_archive,
                arguments.verifier_labels,
                arguments.trec_file,
                tuple(arguments.exclude_data),
                arguments.anli_per_class,
                arguments.trec_per_class,
                arguments.seed,
                arguments.trec_url,
            )
            logger.info(
                "Cross-task development samples prepared",
                samples=manifest["samples"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "diagnose":
            samples, manifest = load(arguments.data_dir)
            metadata = json.loads((arguments.run_dir / "metadata.json").read_bytes())
            if (
                metadata.get("interrupted")
                or metadata["dataset"]["subset_sha256"] != manifest["subset_sha256"]
            ):
                raise ValueError("Diagnostics require a completed matching run")
            if arguments.output_dir.exists():
                raise ValueError("Diagnostic output directory must be new")
            records = [
                json.loads(line)
                for line in (arguments.run_dir / "requests.jsonl").read_bytes().splitlines()
            ]
            if len(records) != metadata["records"]:
                raise ValueError("Run record count does not match metadata")
            result = diagnostics.diagnose(samples, records, metadata["seed"])
            result["analysis_provenance"] = provenance()
            result["original_run"] = {
                "git_sha": metadata["git_sha"],
                "dataset_sha256": manifest["subset_sha256"],
                "study": metadata.get("study", {}).get("name", "pilot"),
            }
            arguments.output_dir.mkdir(parents=True)
            (arguments.output_dir / "diagnostics.json").write_bytes(canonical(result) + b"\n")
            (arguments.output_dir / "report.md").write_text(
                diagnostics.markdown(result, metadata), encoding="utf-8"
            )
            logger.info("Offline confidence diagnostics saved", directory=str(arguments.output_dir))
            return 0
        if arguments.command == "prepare-reflection":
            if arguments.development_dir.exists() or arguments.data_dir.exists():
                raise ValueError("Reflection dataset directories must be new")
            manifest = prepare_confirmation(
                arguments.data_dir,
                arguments.raw_file,
                arguments.pilot_data,
                arguments.sources,
                arguments.seed,
                tuple(arguments.exclude_data),
                purpose="reflection_confirmation",
            )
            development = prepare_reflection_development(
                arguments.development_dir, arguments.pilot_data
            )
            logger.info(
                "Reflection datasets frozen",
                development_samples=development["samples"],
                fresh_samples=manifest["samples"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "prepare-confirmation":
            manifest = prepare_confirmation(
                arguments.data_dir,
                arguments.raw_file,
                arguments.exclude_data,
                arguments.sources,
                arguments.seed,
            )
            logger.info(
                "Independent confirmation dataset frozen",
                samples=manifest["samples"],
                groups=manifest["independent_groups"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "prepare":
            manifest = prepare(
                arguments.data_dir,
                arguments.trec_per_class,
                arguments.halu_sources,
                arguments.seed,
                arguments.trec_url,
            )
            logger.info(
                "Development datasets prepared",
                samples=manifest["samples"],
                independent_groups=manifest["independent_groups"],
                subset_sha256=manifest["subset_sha256"],
            )
            return 0
        if arguments.command == "analyze":
            samples, manifest = load(arguments.data_dir)
            metadata = json.loads((arguments.run_dir / "metadata.json").read_bytes())
            if metadata["dataset"]["subset_sha256"] != manifest["subset_sha256"]:
                raise ValueError("Run and dataset manifest do not match")
            records = [
                json.loads(line)
                for line in (arguments.run_dir / "requests.jsonl").read_bytes().splitlines()
            ]
            study = metadata.get("study", {}).get("name", "pilot")
            metrics = analyze(samples, records, metadata["seed"], study)
            (arguments.run_dir / "metrics.json").write_bytes(canonical(metrics) + b"\n")
            (arguments.run_dir / "report.md").write_text(
                markdown(metrics, metadata), encoding="utf-8"
            )
            logger.info("Offline report regenerated", directory=str(arguments.run_dir))
            return 0
        config = Config.load(values)
        if arguments.command == "probe":
            client = Client(config, logger)
            records = []
            for model in MODELS:
                request = {
                    "model": model,
                    "state": {"sample": {"question": "How many days are in a week?"}},
                    "questions": {
                        "result": {
                            "type": "choice",
                            "instructions": (
                                "Classify the question by the information type its answer asks for."
                            ),
                            "criteria": TREC_OPTIONS,
                        }
                    },
                }
                try:
                    decision, information = client.decide(request)
                    records.append(
                        {
                            "model": model,
                            "status": "ok",
                            **asdict(decision),
                            "metadata": information,
                        }
                    )
                    logger.info(
                        "Native decision probe succeeded",
                        model=model,
                        choice=decision.choice,
                        probabilities=decision.probabilities,
                        usage=decision.usage,
                        response_model=decision.response_model,
                    )
                except DecisionError as error:
                    records.append(
                        {
                            "model": model,
                            "status": "error",
                            "failure": error.kind,
                            "http_status": error.status,
                        }
                    )
                    logger.error(
                        "Native decision probe failed",
                        model=model,
                        failure=error.kind,
                        http_status=error.status,
                    )
                    if error.status in {401, 403}:
                        break
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_bytes(
                canonical(
                    {
                        "schema_version": 1,
                        "records": records,
                        "network_attempts": client.budget.calls,
                    }
                )
                + b"\n"
            )
            return 0 if len(records) == 3 and all(row["status"] == "ok" for row in records) else 1
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_name):
            raise ValueError("Run name must be a simple directory name")
        samples, manifest = load(arguments.data_dir)
        metadata = Experiment(
            config,
            logger,
            arguments.results_dir / arguments.run_name,
            arguments.cache_dir,
            study=arguments.study,
        ).run(samples, manifest, manifest["seed"])
        return 0 if metadata["failures"] == 0 else 1
    except KeyboardInterrupt:
        if logger:
            logger.warn("Experiment cancelled; completed observations were preserved")
        return 130
    except (ValueError, OSError, DecisionError, KeyError) as error:
        if logger:
            logger.error(
                "Command failed",
                failure=error.kind if isinstance(error, DecisionError) else type(error).__name__,
            )
        else:
            parser().error("Configuration could not be loaded")
        return 1
