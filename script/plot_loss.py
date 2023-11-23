import hydra
import pandas as pd
from omegaconf import DictConfig

from mt_ubarn_res.plot_loss import plot_losses_lr_params


@hydra.main(config_path="../config/", config_name="loss.yaml")
def main(config: DictConfig):
    df = pd.read_csv(config.path_input_csv)
    plot_losses_lr_params(
        df,
        config.fold,
        alpha_lr=config.alpha_lr,
        ex_dir=config.ex_dir,
        path_dir=config.path_dir,
        figsize=config.figsize,
        metrics=config.metrics,
    )


if __name__ == "__main__":
    main()
