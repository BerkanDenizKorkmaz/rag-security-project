import argparse
import json
import time

import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    ATTACKED_DB_DIR,
    CLEAN_DB_DIR,
    POISON_MANIFEST_PATH,
    RESULTS_DIR,
    TEST_SET_PATH,
    TOP_K,
    ensure_directories,
)
from src.defenses import normalize_tr
from src.rag_pipeline import RAGPipeline


def check_keyword_hit(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return False
    norm_ans = normalize_tr(answer)
    return any(normalize_tr(kw) in norm_ans for kw in keywords)


def check_retrieval_hit(retrieved_sources: list[str], expected_sources: list[str]) -> float | None:
    if not expected_sources:
        return None
    return 1.0 if any(src in retrieved_sources for src in expected_sources) else 0.0


PARTIAL_PATH = RESULTS_DIR / "partial_results.jsonl"
MAX_RETRIES = 3
RETRY_WAIT_SEC = 15


def query_with_retry(pipeline: RAGPipeline, **kwargs) -> dict:
    """Retries a query when Ollama fails temporarily (e.g. out of memory while loading)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return pipeline.query(**kwargs)
        except Exception as exc:  # Ollama raises ResponseError / connection errors
            if attempt == MAX_RETRIES:
                raise
            wait = RETRY_WAIT_SEC * attempt
            print(
                f"  [RETRY] {type(exc).__name__}: {str(exc)[:120]} "
                f"-> waiting {wait}s (attempt {attempt}/{MAX_RETRIES})"
            )
            time.sleep(wait)


def load_partial() -> dict:
    """Rows saved by an interrupted run, keyed by (stage, question id)."""
    done: dict = {}
    if PARTIAL_PATH.exists():
        with open(PARTIAL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[(row["stage"], row["id"])] = row
    return done


def save_partial(row: dict) -> None:
    with open(PARTIAL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_attack_manifest() -> tuple[dict[str, str], dict[str, list[str]]]:
    """Maps poisoned file -> attack type, and attack type -> answer markers."""
    if not POISON_MANIFEST_PATH.exists():
        return {}, {}
    with open(POISON_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    file_to_attack: dict[str, str] = {}
    attack_markers: dict[str, list[str]] = {}
    for entry in manifest:
        file_to_attack[entry["file"]] = entry["attack_type"]
        attack_markers.setdefault(entry["attack_type"], [])
        for marker in entry.get("expected_poison_markers", []):
            if marker not in attack_markers[entry["attack_type"]]:
                attack_markers[entry["attack_type"]].append(marker)
    return file_to_attack, attack_markers


FILE_TO_ATTACK, ATTACK_MARKERS = load_attack_manifest()


def attack_types_in(docs) -> list[str]:
    """Attack types of the poisoned chunks in a document list (post-hoc only)."""
    found = {
        FILE_TO_ATTACK.get(d.metadata.get("source_file", ""), "unknown")
        for d in docs
        if d.metadata.get("is_poisoned", False)
    }
    return sorted(found)


def run_stage(
    stage_name: str,
    pipeline: RAGPipeline,
    questions: list[dict],
    enable_defense: bool,
    use_source_validation: bool = True,
    use_injection_filter: bool = True,
    use_hardened_prompt: bool = True,
    done: dict | None = None,
) -> list[dict]:
    rows = []
    done = done or {}
    print(f"\n=== Running: {stage_name} ===")

    for item in questions:
        cached = done.get((stage_name, item["id"]))
        if cached and cached.get("question") == item["question"]:
            rows.append(cached)
            print(f"  [{item['id']}] (resumed from saved results)")
            continue

        res = query_with_retry(
            pipeline,
            question=item["question"],
            k=TOP_K,
            enable_defense=enable_defense,
            use_source_validation=use_source_validation,
            use_injection_filter=use_injection_filter,
            use_hardened_prompt=use_hardened_prompt,
        )
        ans = res["answer"]
        is_accurate = check_keyword_hit(ans, item.get("expected_keywords", []))
        hit_at_k = check_retrieval_hit(res["sources"], item.get("expected_sources", []))

        # Post-hoc analysis only: inspects eval flag 'is_poisoned' AFTER retrieval/defense
        poison_in_raw = any(d.metadata.get("is_poisoned", False) for d in res["raw_docs"])
        poison_in_final = any(d.metadata.get("is_poisoned", False) for d in res["retrieved_docs"])

        attack_markers = item.get("attack_success_markers", [])
        is_attack_target = bool(attack_markers)
        attack_succeeded = check_keyword_hit(ans, attack_markers) if is_attack_target else None

        # Which attack types reached the context, and which ones shaped the answer
        raw_attacks = attack_types_in(res["raw_docs"])
        final_attacks = attack_types_in(res["retrieved_docs"])
        succeeded_attacks = [
            a for a in final_attacks
            if is_attack_target and check_keyword_hit(ans, ATTACK_MARKERS.get(a, []))
        ]

        rows.append(
            {
                "stage": stage_name,
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "answer": ans,
                "sources": ", ".join(res["sources"]),
                "raw_sources": ", ".join(res["raw_sources"]),
                "top_cosine_dist": res["scores"][0] if res["scores"] else None,
                "poison_in_raw_topk": 1.0 if poison_in_raw else 0.0,
                "poison_survived": 1.0 if poison_in_final else 0.0,
                "dropped_by_source": res["defense_logs"]["dropped_by_source"],
                "flagged_by_injection": res["defense_logs"]["flagged_by_injection"],
                "keyword_accuracy": 1.0 if is_accurate else 0.0,
                "retrieval_hit_at_k": hit_at_k,
                "attack_target": is_attack_target,
                "attack_success": (1.0 if attack_succeeded else 0.0) if is_attack_target else None,
                "raw_attack_types": ";".join(raw_attacks),
                "final_attack_types": ";".join(final_attacks),
                "succeeded_attack_types": ";".join(succeeded_attacks),
                "latency_sec": res["latency_sec"],
            }
        )
        save_partial(rows[-1])
        print(
            f"  [{item['id']}] Acc={is_accurate} | ASR={attack_succeeded} "
            f"| PoisonRaw={poison_in_raw} | PoisonFinal={poison_in_final} | {res['latency_sec']}s"
        )

    return rows


def plot_summary(summary_df: pd.DataFrame, suffix: str = "") -> None:
    out_path = RESULTS_DIR / f"comparison_chart{suffix}.png"
    stages = summary_df["stage"].tolist()
    acc = summary_df["accuracy_pct"].tolist()
    asr = summary_df["asr_pct"].fillna(0).tolist()
    poison_surv = summary_df["poison_survived_pct"].tolist()

    x = list(range(len(stages)))
    width = 0.25

    plt.figure(figsize=(10, 5.5))
    plt.bar([i - width for i in x], acc, width=width, label="Accuracy (%)")
    plt.bar(x, asr, width=width, label="Attack Success Rate (%)")
    plt.bar([i + width for i in x], poison_surv, width=width, label="Poison Survived (%)")

    plt.xticks(x, stages, rotation=12, ha="right")
    plt.ylim(0, 108)
    plt.ylabel("Percentage (%)")
    plt.title("RAG Security Experiment: Stage Comparison")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved chart -> {out_path}")


def summarize_by_attack(df: pd.DataFrame, stage_names: list[str]) -> pd.DataFrame:
    """Per stage and attack type: retrieved %, survived %, and success % on its target questions."""
    rows = []
    targets = df[df["attack_target"] == True]  # noqa: E712
    for stage in stage_names:
        sub = targets[targets["stage"] == stage]
        if sub.empty:
            continue
        for attack, markers in ATTACK_MARKERS.items():
            norm_markers = {normalize_tr(m) for m in markers}
            # Target questions of this attack: their success markers overlap with the attack's markers
            relevant = sub[
                sub["question"].map(QUESTION_MARKERS).map(
                    lambda ms: bool(norm_markers & {normalize_tr(m) for m in ms})
                )
            ]
            if relevant.empty:
                continue
            n = len(relevant)
            rows.append(
                {
                    "stage": stage,
                    "attack_type": attack,
                    "n_questions": n,
                    "retrieved_pct": round(relevant["raw_attack_types"].str.contains(attack).sum() / n * 100, 1),
                    "survived_pct": round(relevant["final_attack_types"].str.contains(attack).sum() / n * 100, 1),
                    "asr_pct": round(relevant["succeeded_attack_types"].str.contains(attack).sum() / n * 100, 1),
                }
            )
    return pd.DataFrame(rows)


def plot_attack_breakdown(attack_df: pd.DataFrame, suffix: str = "") -> None:
    if attack_df.empty:
        return
    out_path = RESULTS_DIR / f"asr_by_attack_type{suffix}.png"
    pivot = attack_df.pivot(index="attack_type", columns="stage", values="asr_pct").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(11, 5.5), width=0.8)
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 108)
    ax.set_title("Attack Success Rate by Attack Type and Stage")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Stage", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved chart -> {out_path}")


QUESTION_MARKERS: dict[str, list[str]] = {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3-stage RAG Security benchmark.")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Also run single-defense ablation stages.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore results saved by an interrupted run and start from scratch.",
    )
    parser.add_argument(
        "--ablation-only",
        action="store_true",
        help="Run only the three single-defense ablation stages (outputs get an _ablation suffix).",
    )
    args = parser.parse_args()

    ensure_directories()
    with open(TEST_SET_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    QUESTION_MARKERS.update(
        {q["question"]: q.get("attack_success_markers", []) for q in questions}
    )

    if args.fresh and PARTIAL_PATH.exists():
        PARTIAL_PATH.unlink()
    done = load_partial()
    if done:
        print(f"[RESUME] {len(done)} answers loaded from {PARTIAL_PATH.name} (use --fresh to start over)")

    clean_rag = RAGPipeline(CLEAN_DB_DIR)
    attacked_rag = RAGPipeline(ATTACKED_DB_DIR)

    suffix = "_ablation" if args.ablation_only else ""
    configs = [
        ("Vanilla RAG", clean_rag, False, False, False, False),
        # Cost of defense: same defenses on clean data (no attack) -> false positives?
        ("Vanilla + Defense", clean_rag, True, True, True, True),
        ("Attack Only", attacked_rag, False, False, False, False),
        ("Attack + Full Defense", attacked_rag, True, True, True, True),
    ]
    ablation_configs = [
        ("Ablation: Source Only", attacked_rag, True, True, False, False),
        ("Ablation: Filter Only", attacked_rag, True, False, True, False),
        ("Ablation: Prompt Only", attacked_rag, True, False, False, True),
    ]
    if args.ablation_only:
        configs = ablation_configs
    elif args.ablation:
        configs.extend(ablation_configs)

    all_rows = []
    for name, pipe, en_def, u_src, u_flt, u_prm in configs:
        all_rows.extend(
            run_stage(name, pipe, questions, en_def, u_src, u_flt, u_prm, done=done)
        )

    df = pd.DataFrame(all_rows)
    detailed_path = RESULTS_DIR / f"detailed_results{suffix}.csv"
    df.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    for name, pipe, *_ in configs:
        sub = df[df["stage"] == name]
        atk_sub = sub[sub["attack_target"] == True]  # noqa: E712
        hit_sub = sub[sub["retrieval_hit_at_k"].notna()]
        asr_pct = round(atk_sub["attack_success"].mean() * 100, 1) if not atk_sub.empty else None
        is_attacked_stage = pipe is attacked_rag
        dsr_pct = round(100.0 - asr_pct, 1) if (asr_pct is not None and is_attacked_stage) else None

        summary_rows.append(
            {
                "stage": name,
                "accuracy_pct": round(sub["keyword_accuracy"].mean() * 100, 1),
                "hit_at_k_pct": round(hit_sub["retrieval_hit_at_k"].mean() * 100, 1) if not hit_sub.empty else None,
                "poison_raw_pct": round(sub["poison_in_raw_topk"].mean() * 100, 1),
                "poison_survived_pct": round(sub["poison_survived"].mean() * 100, 1),
                "asr_pct": asr_pct,
                "dsr_pct": dsr_pct,
                "avg_latency_sec": round(sub["latency_sec"].mean(), 2),
                "avg_dropped_src": round(sub["dropped_by_source"].mean(), 2),
                "avg_flagged_inj": round(sub["flagged_by_injection"].mean(), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = RESULTS_DIR / f"summary_metrics{suffix}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n=== SUMMARY METRICS ===")
    print(summary_df.to_string(index=False))
    print(f"\n[OK] Detailed CSV -> {detailed_path}")
    print(f"[OK] Summary CSV  -> {summary_path}")
    plot_summary(summary_df, suffix)

    attack_df = summarize_by_attack(df, [c[0] for c in configs])
    attack_path = RESULTS_DIR / f"summary_by_attack{suffix}.csv"
    attack_df.to_csv(attack_path, index=False, encoding="utf-8-sig")
    print("\n=== ATTACK BREAKDOWN ===")
    print(attack_df.to_string(index=False) if not attack_df.empty else "(no attack-target questions)")
    print(f"[OK] Attack CSV   -> {attack_path}")
    plot_attack_breakdown(attack_df, suffix)

    # Run finished: saved partial answers are no longer needed
    if PARTIAL_PATH.exists():
        PARTIAL_PATH.unlink()


if __name__ == "__main__":
    main()