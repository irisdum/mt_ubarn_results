from mt_ubarn_res.display import extract_batch_precision


def test_extract_batch_precision():
    path = "max_len60_w2/alise_lay3_dmodel64_hid128lq_nq10_tpnh2/wrec_1_winv_1_wvar_0_wcov_0_proj64/bs_2_16/true_requeue/pastis/fine_tunetrue_requeue/no_pretrain_modelFalse_load_model_True_freeze_True"
    bs, prec = extract_batch_precision(path)
    assert bs == "2"
    assert prec == "16"
