import logging
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from mt_ssl.utils.open import find_file, opencsv_plot
from mt_ssl.utils.training import plot_lr

from mt_ubarn_res.read import create_latex_name, extract_hp_module
from src.mt_ubarn_res.constant import MLP_DEFAULT_RCPARAMS

my_logger = logging.getLogger(__name__)


def plot_losses_lr_params(
    sub_df: pd.DataFrame,
    fold,
    alpha_lr,
    ex_dir,
    path_dir,
    height_ratios=None,
    figsize=(10, 7),
    metrics=None,
    extension=".pdf",
    log_y=True,
) -> tuple[Figure, str, pd.DataFrame]:
    if metrics is None:
        metrics = ["loss"]
    if height_ratios is None:
        height_ratios = [0.65, 0.35]
    file_subname = ""
    df_params = pd.DataFrame()
    with mpl.rc_context(MLP_DEFAULT_RCPARAMS):
        fig = plt.figure(figsize=figsize)
        subfigs = fig.subfigures(nrows=2, ncols=1, height_ratios=height_ratios)
        subfig0 = subfigs[0]
        ax0 = subfig0.subplots(nrows=1, ncols=2, sharey=True)
        subfig1 = subfigs[1]
        ax1 = subfig1.subplots(nrows=1, ncols=1)
        #    fig,ax=plt.subplots(1,2,figsize=(10,5),sharey=True)
        leg = []
        for i, line in sub_df.iterrows():
            if fold is not None:
                p = find_file(
                    path_dir,
                    os.path.join(line["Training"], line[fold]),
                    "metrics.csv",
                    opt_dir="lightning_logs",
                )
                config = find_file(
                    path_dir,
                    os.path.join(line["Training"], line[fold]),
                    "config.yaml",
                    opt_dir=".hydra",
                )
            else:
                p = find_file(
                    path_dir,
                    line["Training"],
                    "metrics.csv",
                    opt_dir="lightning_logs",
                )
                my_logger.info(p)
                config = find_file(
                    path_dir,
                    os.path.join(line["Training"], line[fold]),
                    "config.yaml",
                    opt_dir=".hydra",
                )
            df_one_model = extract_hp_module(config)
            df_params = pd.concat([df_params, df_one_model])
            model_name = create_latex_name(df_one_model.iloc[0])
            for metric in metrics:
                subfig0, ax0, loaded = opencsv_plot(
                    p,
                    metric_name=metric,
                    title="",
                    fig=subfig0,
                    ax=ax0,
                    logy=log_y,
                )
                # print(loaded)
            if loaded:
                file_subname += f"{model_name}_"
                leg += [metric]
                subfig1, ax1, _ = plot_lr(
                    p,
                    title="",
                    fig=subfig1,
                    ax=ax1,
                    alpha=alpha_lr,
                    logy=log_y,
                )
                subfig1.suptitle(f"Learning rate {model_name}")

    ax0[0].legend(leg)
    ax0[1].legend(leg)
    ax1.legend(leg)
    filen = os.path.join(
        ex_dir,
        f"{fold}_{metrics}_plot_{file_subname}".replace("/", "-") + extension,
    )
    fig.suptitle(f"Comparison of {metrics}")
    return fig, filen, df_params
