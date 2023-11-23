import pandas as pd

from mt_ubarn_res.read import create_latex_name, extract_hp_module


def test_extract_hp_module():
    out = extract_hp_module("./test_config.yaml")
    print(out.T)
    print(out.iloc[0][("module", "name")])
    print(create_latex_name(out.iloc[0]))
    print(pd.concat([out, out]))
