"""LLMForge Day 7. Run from the extracted directory or import plot_benchmarks."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def plot_benchmarks(slo_analysis, output="plots"):
    d = slo_analysis.sort_values("concurrency").reset_index(drop=True)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    ink, gray, blue, orange = "#142f47", "#48637a", "#007f78", "#c54a1a"
    limits = {"p95_ttft_ms": 200, "p95_tpot_ms": 6, "p95_e2e_ms": 1000}
    passes = d[list(limits)].le(pd.Series(limits)).all(axis=1)

    def chart(name, title, panels, note):
        fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.8), facecolor="white")
        fig.subplots_adjust(left=.075, right=.975, top=.70, bottom=.19, wspace=.24)
        fig.text(.035, .91, "LLMFORGE     /     Qwen2.5-1.5B-Instruct     •     RTX 4090     •     100 requests per level",
                 color=gray, fontsize=10, weight="bold")
        fig.text(.035, .81, title, fontsize=18, weight="bold", color=ink)
        for i, (ax, panel) in enumerate(zip(axes, panels)):
            key, label, fmt = panel
            values = d[key]
            limit = limits.get(key)
            ceiling = max(values.max(), limit or 0)
            ax.set_xlim(0, ceiling * 1.33)
            ax.set_ylim(len(d)-.5, -.5)
            ax.set_yticks(d.index, labels=d.concurrency if i==0 else [])
            ax.set_xticks([])
            ax.tick_params(length=0, pad=10, labelcolor=ink, labelsize=11)
            if i==0:
                ax.set_ylabel("Concurrency", color=gray, labelpad=10)
            ax.spines[:].set_visible(False)
            ax.set_title(label, loc="left", color=ink, weight="bold", fontsize=11, pad=10)
            for j, value in values.items():
                over = value > limit if limit else (key=="throughput" and not passes[j])
                color = orange if over else blue
                ax.barh(j, value, height=.49, color=color)
                ax.text(value+.025*ceiling, j, format(value, fmt), va="center", color=ink, fontsize=10, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
            if limit:
                ax.axvline(limit, ls="--", lw=1.4, color=ink)
                ax.text(limit, 4.95, f"{limit:,} ms", ha="center", color=gray, fontsize=9)
        fig.text(.035, .047, note, color=gray, fontsize=10)
        fig.savefig(folder / (name+".png"), dpi=180, facecolor="white")
        plt.show()
        plt.close(fig)

    chart("throughput_scaling", "Throughput and first-token latency by concurrency",
          [("throughput","Output tokens per second",",.0f"),
           ("p95_ttft_ms","P95 time to first token (ms)",".1f")],
          "Orange throughput bars indicate a missed latency target. The dashed line marks the example first-token target.")
    chart("latency_scaling", "P95 latency against three example targets",
          [("p95_ttft_ms","P95 first token (ms)",".1f"),
           ("p95_tpot_ms","P95 time per output token (ms)",".2f"),
           ("p95_e2e_ms","P95 end-to-end latency (ms)",",.0f")],
          "Dashed lines mark the example targets. Each panel has its own scale. The three percentiles are measured separately.")
    chart("gpu_metrics", "GPU activity, memory use and KV cache occupancy",
          [("avg_gpu_util","Mean GPU utilization (%)",".1f"),
           ("avg_memory_mib","GPU memory used (MiB)",",.0f"),
           ("peak_kv_pct","Peak sampled KV pool use (%)",".2f")],
          "Approximate measurement windows. Short tests provide few samples and can miss brief peaks.")

if __name__ == "__main__":
    plot_benchmarks(pd.read_csv("task5_metrics.csv"))
