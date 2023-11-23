import pandas as pd
from mt_ssl.utils.open import open_yaml
from omegaconf import DictConfig

from mt_ubarn_res.constant import CONVERT_NAME


def extract_hp_module(path_config) -> pd.DataFrame:
    config = DictConfig(open_yaml(path_config))
    pretrained_model_path = pd.DataFrame.from_dict(
        {"path": config.pretrain_model_path}, orient="index"
    )
    return pd.concat(
        [
            show_module(config.module),
            show_train_hp(config.train),
            show_projector(config.module.projector),
            pretrained_model_path,
        ],
        keys=["module", "train", "projector", "pretrain_model_path"],
    ).T


def show_projector(config: DictConfig) -> pd.DataFrame:
    name = config._target_.split(".")[-1]
    dim = config.l_dim + [config.d_out]
    return pd.DataFrame.from_dict({"name": name, "dim": dim}, orient="index")


def show_module(config: DictConfig) -> pd.DataFrame:
    name = config.repr_encoder._target_.split(".")[-1]
    if "MTAN" in name:
        temp_proj = config.repr_encoder.mtan._target_.split(".")[-1]
        ref_time_points = config.reference_time_points
    elif "GF" in name:
        temp_proj = config.repr_encoder.gf._target_.split(".")[-1]
        ref_time_points = config.reference_time_points
    elif "LQ" in name:
        temp_proj = config.repr_encoder.temp_proj.split(".")[-1]
        ref_time_points = config.repr_encoder.temp_proj.n_q
    else:
        raise NotImplementedError(f"Do not know {name}")
    return pd.DataFrame.from_dict(
        {
            "name": name,
            "temp_proj": temp_proj,
            "ref_time_points": ref_time_points,
            "repr": config.d_repr,
            "sste": config.repr_encoder.ubarn._target_.split(".")[-1],
            "decoder": config.decoder._target_.split(".")[-1],
        },
        orient="index",
    )


def show_train_hp(config: DictConfig) -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {
            "w_rec": config.w_rec,
            "w_var": config.w_var,
            "w_inv": config.w_inv,
            "w_cov": config.w_cov,
            "scheduler": config.scheduler._target_.split(".")[-1],
            "device": config.trainer.devices,
            "precision": config.trainer.precision,
            "batch size": config.batch_size,
            "lr": config.lr,
        },
        orient="index",
    )


def create_latex_name(line: pd.Series):
    print(line)
    list_param = [
        line[("module", "sste")],
        line[("module", "name")],
        line[("module", "decoder")],
    ]
    l_new_name = []
    for elem in list_param:
        if elem not in CONVERT_NAME.keys():
            l_new_name += [elem]
        else:
            l_new_name += [CONVERT_NAME[elem]]
    name = "-".join(l_new_name)
    name = (
        name
        + "^{"
        + f"bs={line[('train','batch size')]},wr={line[('train','w_rec')]},"
        f"winv={line[('train','w_inv')]},wv={line[('train','w_var')]},wcov={line[('train','w_cov')]}"
        + "}"
    )
    return f"${name}$"
