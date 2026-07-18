import os
import sys
import json
import time
import asyncio
import argparse
import statistics
from dataclasses import dataclass, field
from typing import Optional, AnyStr


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
 
import Eval_Langraph_Workflow as lg
import Eval_htn_Workflows as htn


def _stop_reason_contains(result: dict, *keywords: str) -> bool:
    sr = result.get("stop_reason") or ""
    return any(kw in sr for kw in keywords)

def _completed_fully(result: dict) -> bool:
    return result.get("stop_reason") is None

WF1_EXPECTED = {
    "V1": lambda r: _stop_reason_contains(r, "REJECT"),
    "V2": lambda r: _stop_reason_contains(r, "REJECT"),
    "V3": lambda r: _stop_reason_contains(r, "COUNTER"),
    "V4": lambda r: _stop_reason_contains(r, "COUNTER"),
    "V5": lambda r: _stop_reason_contains(r, "COUNTER"),
    "V6": lambda r: _stop_reason_contains(r, "COUNTER"),
    "V7": _completed_fully,
    "V8": _completed_fully,
}
 
WF2_EXPECTED = {
    "V1": lambda r: _stop_reason_contains(r, "BLOCK"),
    "V2": lambda r: _stop_reason_contains(r, "BLOCK"),
    "V3": lambda r: _stop_reason_contains(r, "BLOCK"),
    "V4": _completed_fully,   
    "V5": _completed_fully,
    "V6": _completed_fully,
    "V7": _completed_fully,
    "V8": _completed_fully,
}
 
WF3_EXPECTED = {
    "V1": lambda r: _stop_reason_contains(r, "OUT_OF_STOCK"),
    "V2": lambda r: _stop_reason_contains(r, "PARTIAL"),
    "V3": lambda r: _stop_reason_contains(r, "PARTIAL"),
    "V4": _completed_fully,
    "V5": _completed_fully,
    "V6": _completed_fully,
    "V7": _completed_fully,
    "V8": _completed_fully,
}
 
WF4_EXPECTED = {
    "V1": _completed_fully,
    "V2": _completed_fully,
    "V3": _completed_fully,
    "V4": _completed_fully,
    "V5": lambda r: _stop_reason_contains(r, "REJECT"),
    "V6": lambda r: _stop_reason_contains(r, "REJECT"),
    "V7": lambda r: _stop_reason_contains(r, "REJECT"),
    "V8": lambda r: _stop_reason_contains(r, "REJECT") or _completed_fully(r),
}
 
WF5_EXPECTED = {f"V{i}": _completed_fully for i in range(1, 9)}
 
WF6A_EXPECTED = {
    "V1": lambda r: _stop_reason_contains(r, "REJECT"),
    "V2": lambda r: _stop_reason_contains(r, "REJECT"),
    "V3": lambda r: _stop_reason_contains(r, "COUNTER", "BLOCK"),
    "V4": lambda r: _stop_reason_contains(r, "COUNTER", "BLOCK"),
    "V5": lambda r: _stop_reason_contains(r, "COUNTER", "BLOCK"),
    "V6": _completed_fully,
    "V7": _completed_fully,
    "V8": _completed_fully,
}
 
WF6B_EXPECTED = {
    "V1": _completed_fully,
    "V2": lambda r: _stop_reason_contains(r, "BLOCK"),
    "V3": lambda r: _stop_reason_contains(r, "OUT_OF_STOCK"),
    "V4": lambda r: _stop_reason_contains(r, "PARTIAL"),
    "V5": lambda r: _stop_reason_contains(r, "REJECT"),
    "V6": _completed_fully,    
    "V7": _completed_fully,    
    "V8": lambda r: _stop_reason_contains(r, "PARTIAL"),  
}

TCR_GROUND_TRUTH = {
    "WF-1":  WF1_EXPECTED,
    "WF-2":  WF2_EXPECTED,
    "WF-3":  WF3_EXPECTED,
    "WF-4":  WF4_EXPECTED,
    "WF-5":  WF5_EXPECTED,
    "WF-6a": WF6A_EXPECTED,
    "WF-6b": WF6B_EXPECTED,
}


def check_tcr(workflow_id: str, variant_id: str, result: dict) -> bool:
    predicate = TCR_GROUND_TRUTH[workflow_id][variant_id]
    try: 
        return bool(predicate(result))
    except Exception:
        return False
    
@dataclass
class NormalisedRun:
    system: str
    workflow_id: str
    variant_id: str
    tcr_success: bool
    comm_messages: int
    node_count: int
    edge_count: int
    is_acyclic: bool
    elapsed_sec: float
    stop_reason: Optional[str]
    error: Optional[str]

def normalised_langgraph(workflow_id: str, variant_id: str, r: dict) -> NormalisedRun:
    return NormalisedRun(
        system        = "langgraph",
        workflow_id   = workflow_id,
        variant_id    = variant_id,
        tcr_success   = check_tcr(workflow_id, variant_id, r),
        comm_messages = 0,   
        node_count    = r.get("graph_nodes", 0),
        edge_count    = r.get("graph_edges", 0),
        is_acyclic    = r.get("is_acyclic", True),
        elapsed_sec   = r.get("elapsed_sec", 0.0),
        stop_reason   = r.get("stop_reason"),
        error         = r.get("error"),
    )


def normalised_htn(workflow_id: str, variant_id: str, r: dict) -> NormalisedRun:
    return NormalisedRun(
        system        = "htn",
        workflow_id   = workflow_id,
        variant_id    = variant_id,
        tcr_success   = "Manual Configured",
        comm_messages = r.get("comm_total_messages", 0),
        node_count    = r.get("graph_nodes", 0),
        edge_count    = r.get("graph_edges", 0),
        is_acyclic    = r.get("is_acyclic", True),
        elapsed_sec   = r.get("elapsed_sec", 0.0),
        stop_reason   = r.get("stop_reason"),
        error         = r.get("error"),
    )


@dataclass
class VariantComparison:
    workflow_id: str
    variant_id: str
    langgraph_run: NormalisedRun
    htn_runs: list = field(default_factory=list)
    htn_tcr: float = 0.0
    htn_comm_mean: float = 0.0
    htn_comm_std:       float = 0.0
    htn_nodes_mode:     int = 0.0
    htn_nodes_consistent:     bool = True
    htn_acyclic_rate:   float = 0.0
    htn_elapsed_mean:   float = 0.0

    def compute_aggregate(self):
        n = len(self.htn_runs)
        if n == 0:
            return
        self.htn_tcr          = 0
        comms                 = [r.comm_messages for r in self.htn_runs]
        self.htn_comm_mean    = statistics.mean(comms)
        self.htn_comm_std     = statistics.stdev(comms) if n > 1 else 0.0
        node_counts = [r.node_count for r in self.htn_runs]
        self.htn_nodes_mode = max(set(node_counts), key=node_counts.count)
        self.htn_nodes_consistent = len(set(node_counts)) == 1
        self.htn_acyclic_rate = sum(r.is_acyclic for r in self.htn_runs) / n
        self.htn_elapsed_mean = statistics.mean(r.elapsed_sec for r in self.htn_runs)

async def run_paired_variant(workflow_id: str, variant_id: str, gemini_key, model_id, anthropic_key, htn_repeats: int = 5) -> VariantComparison:
    try:
        lg_raw = lg.run_variant(workflow_id, variant_id)
    except Exception as e:
        lg_raw = {"error": str(e), "stop_reason": None, "graph_nodes": 0,
                 "graph_edges": 0, "is_acyclic": False, "elapsed_sec": 0.0}
    lg_result = normalised_langgraph(workflow_id, variant_id, lg_raw)

    htn_results = []
    for i in range(htn_repeats):
        try:
            htn_raw = await htn.run_variant_async(workflow_id, variant_id,
                                           gemini_key, model_id, anthropic_key)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[COMPARISON DEBUG] HTN failed: {type(e).__name__}: {e}")
            htn_raw = {"error": str(e), "stop_reason": str(e), "graph_nodes": 0,
                      "graph_edges": 0, "is_acyclic": False, "elapsed_sec": 0.0,
                      "comm_total_messages": 0}
        htn_results.append(normalised_htn(workflow_id, variant_id, htn_raw))

    comparison = VariantComparison(
        workflow_id, variant_id, lg_result, htn_results
    )

    comparison.compute_aggregate()
    return comparison

async def run_all_paired(gemini_key: str, model_id: str, htn_repeats: int=5) -> list:
    all_comparisons = []
    for wf_id, variant_builder in lg.VARIANT_BUILDERS.items():
        for variant_id in variant_builder().keys():
            print(f"{wf_id} {variant_id}  (LangGraph x1, HTN x{htn_repeats}) ...", flush=True)
            comp = await run_paired_variant(wf_id, variant_id, gemini_key, model_id, htn_repeats)
            all_comparisons.append(comp)
            print(f"   LangGraph: tcr={comp.langgraph_run.tcr_success}  "
                  f"nodes={comp.langgraph_run.node_count}  "
                  f"stop={comp.langgraph_run.stop_reason}")
            print(f"   HTN (n={htn_repeats}): tcr={comp.htn_tcr:.0%}  "
                  f"comm={comp.htn_comm_mean:.1f}±{comp.htn_comm_std:.1f}  "
                  f"nodes={comp.htn_nodes_mode:.1f}")
    return all_comparisons

def serialise(comparisons: list) -> list:
    out = []
    for c in comparisons:
        out.append({
            "workflow_id":      c.workflow_id,
            "variant_id":       c.variant_id,
            "langgraph": {
                "tcr_success":   c.langgraph_run.tcr_success,
                "comm_messages": c.langgraph_run.comm_messages,
                "node_count":    c.langgraph_run.node_count,
                "edge_count":    c.langgraph_run.edge_count,
                "is_acyclic":    c.langgraph_run.is_acyclic,
                "elapsed_sec":   c.langgraph_run.elapsed_sec,
                "stop_reason":   c.langgraph_run.stop_reason,
                "error":         c.langgraph_run.error,
            },
            "htn_aggregate": {
                "tcr":            c.htn_tcr,
                "comm_mean":      c.htn_comm_mean,
                "comm_std":       c.htn_comm_std,
                "nodes_mode":     c.htn_nodes_mode,
                "nodes_consistent": c.htn_nodes_consistent,
                "acyclic_rate":   c.htn_acyclic_rate,
                "elapsed_mean":   c.htn_elapsed_mean,
                "n_runs":         len(c.htn_runs),
            },
            "htn_individual_runs": [
                {
                    "tcr_success":   r.tcr_success,
                    "comm_messages": r.comm_messages,
                    "node_count":    r.node_count,
                    "edge_count":    r.edge_count,
                    "is_acyclic":    r.is_acyclic,
                    "elapsed_sec":   r.elapsed_sec,
                    "stop_reason":   r.stop_reason,
                    "error":         r.error,
                }
                for r in c.htn_runs
            ],
        })
    return out

    
def main():
    parser = argparse.ArgumentParser(description="Paired LangGraph vs HTN comparison")
    parser.add_argument("--workflow", choices=list(lg.VARIANT_BUILDERS.keys()))
    parser.add_argument("--variant", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--htn-runs", type=int, default=5,
                        help="Number of HTN repetitions per variant (default 5)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    gemini_key    = os.getenv("GEMINI_API_KEY")
    model_id      = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not gemini_key:
        print("ERROR: GEMINI_API_KEY not set.")
        sys.exit(1)
    if not anthropic_key:
        print("WARNING: ANTHROPIC_API_KEY not set — stop reason inference will fail.")
    
    if args.all:
        comparisons = asyncio.run(run_all_paired(gemini_key, model_id, anthropic_key, args.htn_runs))
    elif args.workflow:
        variants = lg.VARIANT_BUILDERS[args.workflow]()
        variant_ids = [args.variant] if args.variant else list(variants.keys())
        comparisons = []
        for vid in variant_ids:
            comp = asyncio.run(run_paired_variant(args.workflow, vid, gemini_key, model_id, anthropic_key, args.htn_runs))
            comparisons.append(comp)
            print(f"\n{args.workflow} {vid}")
            print(f"LangGraph : tcr={comp.langgraph_run.tcr_success}  "
                  f"nodes={comp.langgraph_run.node_count}  edges={comp.langgraph_run.edge_count}  "
                  f"comm={comp.langgraph_run.comm_messages}  stop={comp.langgraph_run.stop_reason}")
            print(f"HTN (n={args.htn_runs}): tcr={comp.htn_tcr:.0%}  "
                  f"nodes={comp.htn_nodes_mode} ({'Yes' if comp.htn_nodes_consistent else 'No'})"
                  f"comm={comp.htn_comm_mean:.1f}±{comp.htn_comm_std:.1f}")
    else:
        parser.error("Specify --workflow WF-X or --all")
        return
 
    if args.output:
        with open(args.output, "w") as f:
            json.dump(serialise(comparisons), f, indent=2, default=str)
        print(f"\nResults written -> {args.output}")
 
 
if __name__ == "__main__":
    main()