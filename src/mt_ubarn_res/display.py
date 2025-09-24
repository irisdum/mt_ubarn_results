from dataclasses import dataclass

d_keys = ["Name", "Training", "checkpoint", "LegendName", "Fold_1", "Fold_2"]


@dataclass
class HPMVSSL:
    layer: int
    dmodel: int
    dhidden: int
    nq: int
    tw: int
    wrec: float
    winv: float
    wcov: float
    proj: int
    bs: int
    prec: str
    tpnh: int


def extract_batch_precision(path_trainings: str):
    out = path_trainings.split("bs_")[1].split("/")[0]
    if "_" in out:
        bs, prec = out.split("_")
    else:
        bs = out
        prec = 16
    return bs, prec


def extract_nq_tpnh(path_training):
    if "tpnh" in path_training:
        tpnh = path_training.split("tpnh")[1].split("/")[0]
        nq = path_training.split("nq")[1].split("_")[0]
    else:
        tpnh = "2"
        nq = nq = path_training.split("nq")[1].split("/")[0]
    return nq, tpnh


def extract_hp_from_path(path_training: str):
    layer = path_training.split("alise_lay")[1][0]
    dmodel = path_training.split("dmodel")[1].split("_")[0]
    dhid = path_training.split("hid")[1].split("lq")[0]
    # nq=path_training.split("nq")[1].split("/")[0]
    tw = path_training.split("max_len")[1].split("/")[0].split("w")[1]
    wrec = path_training.split("wrec_")[1].split("_")[0]
    winv = path_training.split("winv_")[1].split("_")[0]
    wcov = path_training.split("wcov_")[1].split("_")[0]
    # bs=path_training.split("bs_")[1].split("/")[0]
    bs, prec = extract_batch_precision(path_training)
    proj_size = path_training.split("_proj")[1].split("/")[0]
    nq, tpnh = extract_nq_tpnh(path_training)
    return HPMVSSL(
        layer=int(layer),
        dmodel=int(dmodel),
        dhidden=int(dhid),
        nq=int(nq),
        tw=int(tw),
        wrec=float(wrec),
        winv=float(winv),
        wcov=float(wcov),
        proj=int(proj_size),
        bs=int(bs),
        tpnh=tpnh,
        prec=prec,
    )


def create_name(hp_conf: HPMVSSL):
    return f"MV-ALISE-W{hp_conf.tw}-REC{hp_conf.wrec}-INV{hp_conf.winv}-COV{hp_conf.wcov}-D{hp_conf.dmodel}-L{hp_conf.layer}-NQ{hp_conf.nq}-PROJ{hp_conf.proj}"


def create_latex_name(hp_conf: HPMVSSL):
    hp_str = f"tw={hp_conf.tw},wrec={hp_conf.wrec},winv={hp_conf.winv},wcov={hp_conf.wcov},d={hp_conf.dmodel},nq={hp_conf.nq},proj={hp_conf.proj},prec={hp_conf.prec},tpnh={hp_conf.tpnh},bs={hp_conf.bs}"
    return f"$MV-ALISE^{hp_str}$"


def create_line(
    path_training, path_fold1="", path_fold2="", checkpoint="loss"
):
    d_keys = [
        "Name",
        "Training",
        "checkpoint",
        "LegendName",
        "Fold_1",
        "Fold_2",
    ]
    # assert Path(path_training).exists()
    # assert Path(path_training).joinpath(path_fold1)
    # assert Path(path_training).joinpath(path_fold2)
    hp_conf = extract_hp_from_path(path_training)
    return dict(
        zip(
            d_keys,
            [
                create_name(hp_conf),
                path_training,
                checkpoint,
                create_latex_name(hp_conf),
                path_fold1,
                path_fold2,
            ],
        )
    )
