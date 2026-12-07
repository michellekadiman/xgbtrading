import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import xgboost as xgb

STRATEGY_COLOR = "#257de0"
BENCHMARK_COLOR = "#f47230"
OTHER_COLOR = "#b5b5b5"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

class Plotter():
    def __init__(self):
        pass

    def plot_tuning(self,
                    tune_result,
                    best_params,
                    file_name="1_tuning.png",
                    ):
        n_list = sorted(tune_result["n_estimators"].unique())
        ss_list = sorted(tune_result["subsample"].unique())
        vmin, vmax = tune_result["rmse"].min(), tune_result["rmse"].max()

        fig, axes = plt.subplots(len(ss_list), len(n_list), figsize=(9, 3.9 * len(ss_list)),
                                 squeeze=False, gridspec_kw={"hspace": 0.45})
        for i, ss in enumerate(ss_list):
            for j, n in enumerate(n_list):
                ax = axes[i, j]
                sub = tune_result[(tune_result["n_estimators"] == n) & (tune_result["subsample"] == ss)]
                table = sub.pivot(index="max_depth", columns="learning_rate", values="rmse")
                im = ax.imshow(table.values, cmap="Blues_r", vmin=vmin, vmax=vmax, aspect="auto")
                ax.set_xticks(range(table.shape[1]), [f"{c:g}" for c in table.columns])
                ax.set_yticks(range(table.shape[0]), table.index)
                ax.set_xlabel("learning_rate")
                ax.set_ylabel("max_depth")
                ax.grid(False)
                ax.set_title(f"n_estimators={n}, subsample={ss:g}")
                for r in range(table.shape[0]):
                    for c in range(table.shape[1]):
                        value = table.values[r, c]
                        color = "white" if (value - vmin) < 0.5 * (vmax - vmin) else TEXT_PRIMARY
                        ax.text(c, r, f"{value:.4f}", ha="center", va="center", fontsize=9, color=color)
                if n == best_params["n_estimators"] and ss == best_params["subsample"]:
                    r = list(table.index).index(best_params["max_depth"])
                    c = list(table.columns).index(best_params["learning_rate"])
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                               edgecolor=BENCHMARK_COLOR, linewidth=2.5))
        cbar = fig.colorbar(im, ax=axes, shrink=0.8)
        cbar.set_label("validation RMSE, lower is better")
        fig.suptitle("Hyperparameter tuning: validation RMSE (orange box = chosen)",
                     color=TEXT_PRIMARY, fontweight="bold", x=0.45)
        fig.savefig(file_name)
        plt.close(fig)

    def plot_backtest(self,
                      dates,
                      daily_ret,
                      benchmark_ret,
                      performance,
                      file_name="2_backtest.png",
                      ):
        def cal_nav(ret):
            return np.cumprod(1 + np.asarray(ret))

        def cal_drawdown(nav):
            return nav / np.maximum.accumulate(nav) - 1

        nav_s, nav_b = cal_nav(daily_ret), cal_nav(benchmark_ret)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                       gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(dates, (nav_s - 1) * 100, color=STRATEGY_COLOR, linewidth=2, label="XGBoost long/cash")
        ax1.plot(dates, (nav_b - 1) * 100, color=BENCHMARK_COLOR, linewidth=2, label="S&P 500 buy & hold")
        ax1.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax1.set_ylabel("cumulative return (%)")
        ax1.set_title("Test-period backtest")
        ax1.legend(loc="upper left")
        for nav, color in [(nav_s, STRATEGY_COLOR), (nav_b, BENCHMARK_COLOR)]:
            ax1.annotate(f"{(nav[-1] - 1) * 100:.1f}%", (dates[-1], (nav[-1] - 1) * 100),
                         xytext=(6, 0), textcoords="offset points", va="center", color=TEXT_PRIMARY)

        text = "\n".join([
            f"{'':<14}{'Strategy':>10}{'B&H':>10}",
            f"{'Cum. return':<14}{performance.loc['total_ret', 'strategy']:>10.1%}{performance.loc['total_ret', 'buy_and_hold']:>10.1%}",
            f"{'Sharpe':<14}{performance.loc['sharpe', 'strategy']:>10.2f}{performance.loc['sharpe', 'buy_and_hold']:>10.2f}",
            f"{'Max drawdown':<14}{performance.loc['max_drawdown', 'strategy']:>10.1%}{performance.loc['max_drawdown', 'buy_and_hold']:>10.1%}",
        ])
        ax1.text(0.99, 0.04, text, transform=ax1.transAxes, ha="right", va="bottom",
                 family="monospace", fontsize=9, color=TEXT_PRIMARY,
                 bbox=dict(facecolor="white", edgecolor=GRID_COLOR, boxstyle="round,pad=0.5"))

        ax2.plot(dates, cal_drawdown(nav_s) * 100, color=STRATEGY_COLOR, linewidth=1.5)
        ax2.plot(dates, cal_drawdown(nav_b) * 100, color=BENCHMARK_COLOR, linewidth=1.5)
        ax2.set_ylabel("drawdown (%)")
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.savefig(file_name)
        plt.close(fig)

    def plot_param_analysis(self,
                            analysis,
                            dates,
                            all_daily_ret,
                            benchmark_ret,
                            best_idx,
                            file_name="3_param_analysis.png",
                            ):
        other = analysis.drop(index=best_idx)
        best = analysis.loc[best_idx]
        alt_idx = analysis["valid_sharpe"].idxmax()

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

        panels = [
            (axes[0, 0], "rmse", "test_total_ret", "validation RMSE", "test cumulative return",
             "Validation RMSE vs test cumulative return"),
            (axes[0, 1], "rmse", "test_sharpe", "validation RMSE", "test Sharpe",
             "Validation RMSE vs test Sharpe"),
            (axes[1, 0], "valid_sharpe", "test_sharpe", "validation Sharpe", "test Sharpe",
             "Alternative rule: pick by validation Sharpe"),
        ]
        bench_values = {"test_total_ret": analysis["bench_total_ret"].iloc[0],
                        "test_sharpe": analysis["bench_sharpe"].iloc[0]}
        for ax, x, y, x_label, y_label, title in panels:
            for n, marker in zip(sorted(analysis["n_estimators"].unique()), ["o", "s", "^"]):
                sub = other[other["n_estimators"] == n]
                ax.scatter(sub[x], sub[y], s=42, color=OTHER_COLOR, marker=marker,
                           edgecolor="white", linewidth=1, label=f"other ({n} iters)")
            ax.scatter(best[x], best[y], s=110, color=STRATEGY_COLOR, marker="o",
                       edgecolor="white", linewidth=2, zorder=3, label="chosen (lowest RMSE)", )
            if x == "valid_sharpe":
                alt = analysis.loc[alt_idx]
                ax.scatter(alt[x], alt[y], s=130, color="none", marker="o", edgecolor=TEXT_PRIMARY,
                           linewidth=1.5, zorder=4, label="highest validation Sharpe")
            ax.axhline(bench_values[y], color=BENCHMARK_COLOR, linestyle="--", linewidth=1.5,
                       label="S&P 500 buy & hold")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(title)
            if y == "test_total_ret":
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        axes[0, 0].legend(loc="best", fontsize=8)

        ax = axes[1, 1]
        for k, ret in enumerate(all_daily_ret):
            if k != best_idx:
                ax.plot(dates, (np.cumprod(1 + ret) - 1) * 100, color=OTHER_COLOR, linewidth=0.8, alpha=0.7)
        ax.plot(dates, (np.cumprod(1 + all_daily_ret[best_idx]) - 1) * 100, color=STRATEGY_COLOR,
                linewidth=2, label="chosen")
        ax.plot(dates, (np.cumprod(1 + np.asarray(benchmark_ret)) - 1) * 100, color=BENCHMARK_COLOR,
                linewidth=2, label="S&P 500 buy & hold")
        ax.plot([], [], color=OTHER_COLOR, label="other hyperparameters")
        ax.set_ylabel("cumulative return (%)")
        ax.set_title("Test cumulative return, every hyperparameter set")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(loc="upper left", fontsize=8)

        fig.suptitle("Parameter analysis: does a different hyperparameter set do better?",
                     color=TEXT_PRIMARY, fontweight="bold")
        fig.tight_layout()
        fig.savefig(file_name)
        plt.close(fig)

    def plot_convergence(self,
                         tune_result,
                         models,
                         zero_rmse,
                         file_name="4_convergence.png",
                         ):
        curves = {}
        for k, model in enumerate(models):
            curves[k] = np.asarray(model.evals_result()["validation_0"]["rmse"])
        max_round = max(len(c) for c in curves.values())

        best_curve = np.full(max_round, np.inf)
        for c in curves.values():
            best_curve[:len(c)] = np.minimum(best_curve[:len(c)], c)

        n_list = sorted(int(n) for n in tune_result["n_estimators"].unique())
        best_n = [tune_result.loc[tune_result["n_estimators"] == n, "rmse"].min() for n in n_list]
        change = (best_n[-1] / best_n[0] - 1) * 100

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
        rounds = np.arange(1, max_round + 1)
        ax1.plot(rounds, best_curve, color=STRATEGY_COLOR, linewidth=2,
                 label="best validation RMSE across the grid")
        ax1.axhline(zero_rmse, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2,
                    label="predict training-mean return every day")
        for r in n_list:
            ax1.axvline(r, color=GRID_COLOR, linewidth=1.5, zorder=0)
            ax1.annotate(f"{r}: {best_curve[r - 1]:.4f}", (r, best_curve[r - 1]),
                         xytext=(-8, 10), textcoords="offset points", ha="right", color=TEXT_PRIMARY)
            ax1.scatter(r, best_curve[r - 1], s=40, color=STRATEGY_COLOR, edgecolor="white", zorder=3)
        ax1.set_xlabel("boosting iteration")
        ax1.set_ylabel("validation RMSE")
        ax1.set_title("Best validation RMSE vs number of iterations")
        ax1.legend(loc="center right")

        ax2.plot(n_list, best_n, color=STRATEGY_COLOR, linewidth=2,
                 marker="o", markersize=9, markeredgecolor="white", markeredgewidth=2)
        for n, v in zip(n_list, best_n):
            ax2.annotate(f"{v:.4f}", (n, v), xytext=(0, 10), textcoords="offset points",
                         ha="center", color=TEXT_PRIMARY)
        ax2.axhline(zero_rmse, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2)
        ax2.set_ylim(ax1.get_ylim())
        ax2.set_xlim(n_list[0] - 50, n_list[-1] + 50)
        ax2.set_xticks(n_list)
        ax2.set_xlabel("n_estimators (best of the grid)")
        ax2.set_ylabel("best validation RMSE")
        ax2.set_title(f"{n_list[-1]} vs {n_list[0]} iterations: {change:+.3f}%")
        ax2.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(file_name)
        plt.close(fig)

    def plot_tree(self,
                  model,
                  tree_idx=0,
                  file_name="5_tree.png",
                  ):
        # xgboost >= 3.0 names the argument tree_idx; older versions call it num_trees
        major = int(xgb.__version__.split(".")[0])
        tree_arg = {"tree_idx": tree_idx} if major >= 3 else {"num_trees": tree_idx}

        fig, ax = plt.subplots(figsize=(16, 8))
        xgb.plot_tree(model, rankdir="TB", ax=ax, **tree_arg)
        ax.set_title(f"Tree {tree_idx} of the chosen model "
                     f"(of {model.get_booster().num_boosted_rounds()} trees)")
        fig.savefig(file_name, dpi=300)
        plt.close(fig)

    def plot_all_trees(self,
                       model,
                       file_name="6_all_trees.pdf",
                       ):
        # one page per tree; same xgboost-version handling as plot_tree
        from matplotlib.backends.backend_pdf import PdfPages
        major = int(xgb.__version__.split(".")[0])
        n_trees = model.get_booster().num_boosted_rounds()

        with PdfPages(file_name) as pdf:
            for tree_idx in range(n_trees):
                tree_arg = {"tree_idx": tree_idx} if major >= 3 else {"num_trees": tree_idx}
                fig, ax = plt.subplots(figsize=(16, 5))
                xgb.plot_tree(model, rankdir="TB", ax=ax, **tree_arg)
                ax.set_title(f"Tree {tree_idx} of {n_trees}")
                pdf.savefig(fig, dpi=200)
                plt.close(fig)
