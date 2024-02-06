from dataclasses import dataclass

d_keys=["Name","Training","checkpoint","LegendName","Fold_1","Fold_2"]
@dataclass
class HPMVSSL:
    layer: int
    dmodel: int
    dhidden: int
    nq: int
    tw:int
    wrec: float
    winv: float
    wcov: float
    proj:int 
def extract_hp_from_path(path_training:str):
    layer=path_training.split("alise_lay")[1][0]
    dmodel=path_training.split("dmodel")[1].split("_")[0]
    dhid=path_training.split("hid")[1].split("lq")[0]
    nq=path_training.split("nq")[1].split("/")[0]
    tw=path_training.split("max_len")[1].split("/")[0].split("w")[1]
    wrec=path_training.split("wrec_")[1].split("_")[0]
    winv=path_training.split("winv_")[1].split("_")[0]
    wcov=path_training.split("wcov_")[1].split("_")[0]
    bs=path_training.split("bs_")[1].split("/")[0]
    proj_size=path_training.split("_proj")[1].split("/")[0]
    return HPMVSSL(layer=layer,dmodel=dmodel,dhidden=dhid,nq=nq,tw=tw,wrec=wrec,winv=winv,wcov=wcov,proj=proj_size)
def create_name(hp_conf:HPMVSSL):
    return f"MV-ALISE-W{hp_conf.tw}-REC{hp_conf.wrec}-INV{hp_conf.winv}-COV{hp_conf.wcov}-D{hp_conf.dmodel}-L{hp_conf.layer}-NQ{hp_conf.nq}-PROJ{hp_conf.proj}"
def create_latex_name(hp_conf:HPMVSSL):
    hp_str=f"tw={hp_conf.tw},wrec={hp_conf.wrec},winv={hp_conf.winv},wcov={hp_conf.wcov},d={hp_conf.dmodel},nq={hp_conf.nq},proj={hp_conf.proj}"
    return f"$MV-ALISE^{hp_str}$"
def create_line(path_training,path_fold1="",path_fold2="",checkpoint="loss"):
    d_keys=["Name","Training","checkpoint","LegendName","Fold_1","Fold_2"]
    #assert Path(path_training).exists()
    #assert Path(path_training).joinpath(path_fold1)
    #assert Path(path_training).joinpath(path_fold2)
    hp_conf=extract_hp_from_path(path_training)
    return dict(zip(d_keys,[create_name(hp_conf),path_training,checkpoint,create_latex_name(hp_conf),path_fold1,path_fold2]))