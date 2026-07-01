"""End to end: generate data, classify, evaluate by walk-forward, and plot."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from demand_engine import generate, DemandForecaster, walk_forward, metrics
from demand_engine import classify as C

ASSETS = pathlib.Path(__file__).resolve().parents[1] / "assets"

def main():
    demand, items = generate()
    f = DemandForecaster()
    buckets = f.classify(demand)
    items = items.assign(bucket=items["item_id"].map(buckets))
    print("Bucket counts:\n", items["bucket"].value_counts().to_string(), "\n")

    # Quadrant scatter (established items)
    est = items[items["bucket"] != C.NEW].copy()
    est["adi"] = est["item_id"].map(lambda i: C.adi(demand[demand.item_id==i]["demand"].values))
    est["cv2"] = est["item_id"].map(lambda i: C.cv2(demand[demand.item_id==i]["demand"].values))
    colors = {"smooth":"#0055FF","erratic":"#E2AD28","intermittent":"#4CAE4F","lumpy":"#E92063"}
    plt.figure(figsize=(7,5.2))
    for b,c in colors.items():
        s = est[est.bucket==b]
        plt.scatter(s["adi"], s["cv2"], s=22, c=c, label=b, alpha=0.8, edgecolors="none")
    plt.axvline(C.ADI_CUT, color="#1A1A1A", lw=1, ls="--"); plt.axhline(C.CV2_CUT, color="#1A1A1A", lw=1, ls="--")
    plt.xlabel("ADI (average demand interval)"); plt.ylabel("CV2 (variability of nonzero demand)")
    plt.title("Demand-pattern quadrant (Syntetos-Boylan-Croston)")
    plt.legend(frameon=False); plt.xlim(0.8, est["adi"].quantile(0.98)); plt.ylim(0, est["cv2"].quantile(0.98))
    plt.tight_layout(); plt.savefig(ASSETS/"quadrant.png", dpi=130); plt.close()

    # Walk-forward evaluation
    pred = walk_forward(demand, items, horizon=4)
    m = metrics(pred)
    print("Walk-forward metrics (horizon 4 weeks):\n", m.to_string(), "\n")
    m.to_csv(ASSETS/"metrics.csv")

    # Forecast vs actual, one representative item per bucket
    panel = ["smooth", "erratic", "intermittent", "lumpy", "new"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.4))
    for ax, b in zip(axes, panel):
        cand = pred[pred.bucket == b]
        if cand.empty:
            continue
        item = cand.groupby("item_id")["y_true"].mean().idxmax()
        hist = demand[demand.item_id == item].sort_values("week_index")
        fc = pred[pred.item_id == item].sort_values("week_index")
        ax.plot(hist["week_index"], hist["demand"], color="#1A1A1A", lw=1.3, label="actual")
        ax.plot(fc["week_index"], fc["y_pred"], color="#0055FF", lw=0, marker="o", ms=6, label="forecast")
        ax.set_title(f"{b}", fontsize=11)
        ax.set_xlabel("week"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("demand"); axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("One-step forecast vs actual, by demand bucket", y=1.04, fontsize=12)
    plt.tight_layout(); plt.savefig(ASSETS/"forecast_examples.png", dpi=130, bbox_inches="tight"); plt.close()

    print("Saved assets/quadrant.png, assets/metrics.csv, assets/forecast_examples.png")

if __name__ == "__main__":
    main()
