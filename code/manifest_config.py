from types import SimpleNamespace

DEFAULTS = {
    "epochs": 80,
    "batch_size": None,
    "seed": 42,
    "lr_main": 2e-3,
    "AM": "VILLIAN",
    "AN": 1,
    "AL": "C",
    "DM": "XDM_DU",
    "protocol": "legacy_full",
    "act": True,
    "bottomModel_output_dim": 50,
    "image_bottom_arch": "auto",
    "train_augment": "none",
    "top_model_arch": "legacy",
    "party_dropout_p": 0.0,
    "party_dropout_mode": "independent",
    "label": 0,
    "shap_alpha": None,
    "threshold_mode": "fixed_alpha",
    "detector_mode": "joint_fisher",
    "skip_shapley_distribution_plots": False,
    "shapley_value_function": "predicted_probability",
    "dual_value_union": False,
    "dual_value_mode": "union",
    "reference_conditioning": "class",
    "active_party_evidence": "enabled",
    "dual_union_target_fpr": 0.03,
    "dual_union_calibration_folds": 5,
    "dual_union_calibration_max_samples": 0,
    "repair_mode": "selective_mae",
    "drop_baseline": "zero",
    "passive_multiplicity": "by",
    "alpha_active": 0.05,
    "alpha_family": 0.05,
    "alpha0": None,
    "reference_alpha": None,
    "mc_alpha_base": None,
    "lambda_skew": 1.0,
    "n0": 30.0,
    "mc_max_pairs": 200000,
    "abl_gamma": 0.5,
    "abl_percent": 0.01,
    "abl_turn_epoch": 20,
    "copur_delta": 0.0,
    "copur_tau": 1.0,
    "copur_iter": 200,
    "ubd_val_ratio": 0.05,
    "ubd_min_val_per_class": 8,
    "ubd_max_val_per_class": 512,
    "ubd_max_lcc_per_class": 5000,
    "ubd_kmeans_iters": 20,
    "ubd_trigger_scale": 1.0,
    "ubd_lp_epochs": 5,
    "ubd_lp_batch_size": None,
    "ubd_lp_lr": 1e-3,
    "ubd_lambda_clean": 1.0,
    "ubd_lambda_filter": 0.1,
    "ubd_lambda_maintain": 1.0,
    "ubd_lambda_bn": 1.0,
    "bti_val_ratio": 0.05,
    "bti_min_val_per_class": 8,
    "bti_max_val_per_class": 512,
    "bti_mask_epochs": 5,
    "bti_gen_epochs": 5,
    "bti_unlearn_epochs": 5,
    "bti_batch_size": None,
    "bti_mask_lr": 1e-2,
    "bti_gen_lr": 1e-3,
    "bti_unlearn_lr": 1e-4,
    "bti_gen_hidden": 512,
    "bti_gen_dropout": 0.0,
    "bti_norm_bound": 0.5,
    "bti_mask_l1": 0.01,
    "bti_lambda_benign": 0.1,
    "bti_lambda_backdoor": 1.0,
    "bti_lambda_norm": 0.1,
    "bti_lambda_clean": 1.0,
    "bti_lambda_gen_ce": 1.0,
    "bti_lambda_anti_target": 1.0,
    "bti_lambda_target": 1.0,
    "bti_lambda_distill": 0.1,
    "bti_lambda_bn": 0.0,
    "bti_poison_fraction": 0.1,
    "bti_party_aware": True,
    "bti_use_known_label": False,
    "bti_p_epochs": 10,
    "bti_p_lr": 1e-3,
    "bti_p_norm_bound": 0.5,
    "bti_lambda_p_clean": 1.0,
    "bti_lambda_p_gen": 2.0,
    "bti_lambda_p_identity": 1.0,
    "bti_lambda_p_anti_target": 1.0,
    "bti_lambda_p_benign": 0.1,
    "mae_dim": 256,
    "mae_epochs": 20,
    "k_cos": 0.01,
    "swd_proj": 128,
    "vflmonitor_fast_eval": False,
    "vflmonitor_fast_batch_size": 64,
    "tie_rand_seed": None,
    "detection_signal_benchmark": False,
    "detection_signal_max_samples_per_split": 0,
    "detection_signal_paired_sampling": False,
    "detection_signal_same_ids": False,
    "detection_signal_sampling_seed": 0,
    "detection_signal_save_records": False,
    "detection_signal_oracle_record_actions": False,
    "detection_signal_save_embeddings": False,
    "repair_mae_artifact": None,
    "detection_signal_clean_fpr": 0.05,
    "post_detection_quarantine_eval": False,
    "quarantine_split_fraction": 0.5,
    "quarantine_policy": "top_risk",
    "quarantine_candidate_parties": "passive",
    "quarantine_top_k": 1,
    "quarantine_actions": "mask_zero,repair_mae",
    "quarantine_include_bounds": False,
    "train_time_shapley_repair": False,
    "train_time_shapley_action": "mask_zero",
    "train_time_shapley_start_epoch": -1,
    "train_time_shapley_update_interval": 5,
    "train_time_shapley_calibration_batches": 4,
    "train_time_shapley_calibration_max_samples_per_batch": 0,
    "train_time_shapley_top_k": 1,
    "train_time_shapley_lambda": 0.5,
    "train_time_shapley_consistency_lambda": 0.0,
    "adaptive_attack_mode": "none",
    "adaptive_attack_steps": 20,
    "adaptive_attack_warmup_steps": 5,
    "adaptive_attack_restarts": 1,
    "adaptive_attack_restart_seed": 0,
    "adaptive_attack_restart_scale": 0.25,
    "adaptive_attack_step_size": 0.0,
    "adaptive_attack_target_margin": 1.0,
    "adaptive_attack_evasion_weight": 1.0,
    "adaptive_attack_safe_score": 1.0,
    "adaptive_attack_budget_scale": 1.0,
    "adaptive_attack_norm": "l2",
    "adaptive_attack_max_samples": 0,
    "adaptive_attack_subset_chunk_size": 0,
    "poison_ratio": None,
    "badvfl_rn": None,
    "badvfl_selection": "optimal",
    "badvfl_label_source": "surrogate",
    "badvfl_probe_top_k": 1,
    "badvfl_forced_source_classes": None,
    "badvfl_forced_target_class": None,
    "badvfl_min_target_pool": 0,
    "badvfl_target_pool_fallback": "top_score",
    "badvfl_aux_per_class": None,
    "badvfl_window_size": 5,
    "badvfl_trigger_strength": 1.0,
    "badvfl_trigger_objective": "targeted_embedding",
    "badvfl_trigger_steps": 3,
    "badvfl_trigger_lr": 0.5,
    "badvfl_target_loss_weight": 0.25,
    "badvfl_eval_scope": "source",
    "badvfl_eval_trigger_mode": "legacy",
    "badvfl_eval_trigger_batch_size": 64,
    "badvfl_eval_trigger_verify_samples": 0,
    "badvfl_eval_trigger_verify_atol": 1e-5,
    "badvfl_disable_eval_cache": False,
    "badvfl_eval_cache_root": None,
    "badvfl_surrogate_epochs": 40,
    "badvfl_surrogate_hidden": 128,
    "badvfl_tabular_trigger_fraction": 0.5,
    "badvfl_tabular_trigger_std_mult": 3.0,
    "badvfl_class_pair_max_samples": 256,
    "badvfl_poison_count": 0,
    "badvfl_budget_min_target_ratio": 0.8,
    "badvfl_budget_min_source_ratio": 0.0,
    "badvfl_budget_min_poison_count": 0,
    "tecb_target_class": None,
    "tecb_known_target_count": 4,
    "tecb_known_target_ratio": 0.001,
    "tecb_known_target_id_count": None,
    "tecb_cbp_start_epoch": 0,
    "tecb_cbp_epochs": 50,
    "tecb_enable_tga": False,
    "tecb_tga_start_epoch": -1,
    "tecb_tga_epochs": 20,
    "tecb_lambda_tga": 10.0,
    "tecb_tga_poison_multiplier": 1.0,
    "tecb_tga_loss_mode": "target_ce",
    "tecb_eps": 1.0,
    "tecb_alpha": 0.05,
    "tecb_delta_init": "zero",
    "tecb_eval_scope": "non_target",
    "tecb_delta_parties": None,
    "tecb_payload": None,
    "bm_alloc": "active_gets_dur",
    "center_loss_weight": None,
}

def _manifest_value_or_default(manifest, key, default):
                                                                              
    value = manifest.get(key, default)
    return default if value is None else value

def _args_from_manifest(manifest):
    args = SimpleNamespace()
    for key, value in DEFAULTS.items():
        setattr(args, key, value)

    args.D = manifest["dataset"]
    args.P = int(manifest["parties"])
    args.epochs = int(manifest.get("epochs", DEFAULTS["epochs"]))
    args.batch_size = manifest.get("batch_size")
    args.seed = int(manifest.get("seed", DEFAULTS["seed"]))
    args.lr_main = float(manifest.get("lr_main", DEFAULTS["lr_main"]))
    args.AM = manifest.get("attack", DEFAULTS["AM"])
    args.AN = int(manifest.get("attacker_count", DEFAULTS["AN"]))
    args.AL = manifest.get("attacker_location", DEFAULTS["AL"])
    args.attacker_list = manifest.get("attacker_list")
    args.active_party = manifest.get("active_party")
    args.passive_party = manifest.get("passive_party")
    args.DM = manifest.get("defense", DEFAULTS["DM"])
    args.protocol = manifest.get("protocol", DEFAULTS["protocol"])
    args.act = bool(manifest.get("act", DEFAULTS["act"]))
    args.bottomModel_output_dim = int(manifest.get("bottomModel_output_dim", DEFAULTS["bottomModel_output_dim"]))
    args.image_bottom_arch = manifest.get("image_bottom_arch", DEFAULTS["image_bottom_arch"])
    args.train_augment = manifest.get("train_augment", DEFAULTS["train_augment"])
    args.top_model_arch = manifest.get("top_model_arch", DEFAULTS["top_model_arch"])
    args.party_dropout_p = float(
        _manifest_value_or_default(manifest, "party_dropout_p", DEFAULTS["party_dropout_p"])
    )
    args.party_dropout_mode = _manifest_value_or_default(
        manifest, "party_dropout_mode", DEFAULTS["party_dropout_mode"]
    )
    args.label = int(manifest.get("target_label", DEFAULTS["label"]))
    args.shap_alpha = manifest.get("shap_alpha", DEFAULTS["shap_alpha"])
    args.threshold_mode = manifest.get("threshold_mode", DEFAULTS["threshold_mode"])
    args.detector_mode = manifest.get("detector_mode", DEFAULTS["detector_mode"])
    args.skip_shapley_distribution_plots = bool(
        manifest.get(
            "skip_shapley_distribution_plots",
            DEFAULTS["skip_shapley_distribution_plots"],
        )
    )
    args.shapley_value_function = manifest.get(
        "shapley_value_function",
        DEFAULTS["shapley_value_function"],
    )
    args.dual_value_union = bool(
        manifest.get("dual_value_union", DEFAULTS["dual_value_union"])
    )
    args.dual_value_mode = manifest.get(
        "dual_value_mode", DEFAULTS["dual_value_mode"]
    )
    args.reference_conditioning = manifest.get(
        "reference_conditioning", DEFAULTS["reference_conditioning"]
    )
    args.active_party_evidence = manifest.get(
        "active_party_evidence", DEFAULTS["active_party_evidence"]
    )
    args.dual_union_target_fpr = float(
        manifest.get(
            "dual_union_target_fpr",
            DEFAULTS["dual_union_target_fpr"],
        )
    )
    args.dual_union_calibration_folds = int(
        manifest.get(
            "dual_union_calibration_folds",
            DEFAULTS["dual_union_calibration_folds"],
        )
    )
    args.dual_union_calibration_max_samples = int(
        manifest.get(
            "dual_union_calibration_max_samples",
            DEFAULTS["dual_union_calibration_max_samples"],
        )
    )
    args.repair_mode = manifest.get("repair_mode", DEFAULTS["repair_mode"])
    args.drop_baseline = manifest.get("drop_baseline", DEFAULTS["drop_baseline"])
    args.passive_multiplicity = manifest.get("passive_multiplicity", DEFAULTS["passive_multiplicity"])
    args.alpha_active = float(manifest.get("alpha_active", DEFAULTS["alpha_active"]))
    args.alpha_family = float(manifest.get("alpha_family", DEFAULTS["alpha_family"]))
    args.alpha0 = manifest.get("alpha0", DEFAULTS["alpha0"])
    args.reference_alpha = manifest.get("reference_alpha", DEFAULTS["reference_alpha"])
    args.mc_alpha_base = manifest.get("mc_alpha_base", DEFAULTS["mc_alpha_base"])
    args.lambda_skew = manifest.get("lambda_skew_arg", DEFAULTS["lambda_skew"])
    args.n0 = manifest.get("n0_arg", DEFAULTS["n0"])
    args.mc_max_pairs = int(manifest.get("mc_max_pairs", DEFAULTS["mc_max_pairs"]))
    args.abl_gamma = float(manifest.get("abl_gamma", DEFAULTS["abl_gamma"]))
    args.abl_percent = float(manifest.get("abl_percent", DEFAULTS["abl_percent"]))
    args.abl_turn_epoch = int(
        _manifest_value_or_default(
            manifest,
            "abl_turn_epoch",
            DEFAULTS["abl_turn_epoch"],
        )
    )
    args.copur_delta = float(manifest.get("copur_delta", DEFAULTS["copur_delta"]))
    args.copur_tau = float(manifest.get("copur_tau", DEFAULTS["copur_tau"]))
    args.copur_iter = int(manifest.get("copur_iter", DEFAULTS["copur_iter"]))
    args.ubd_val_ratio = float(manifest.get("ubd_val_ratio", DEFAULTS["ubd_val_ratio"]))
    args.ubd_min_val_per_class = int(manifest.get("ubd_min_val_per_class", DEFAULTS["ubd_min_val_per_class"]))
    args.ubd_max_val_per_class = int(manifest.get("ubd_max_val_per_class", DEFAULTS["ubd_max_val_per_class"]))
    args.ubd_max_lcc_per_class = int(manifest.get("ubd_max_lcc_per_class", DEFAULTS["ubd_max_lcc_per_class"]))
    args.ubd_kmeans_iters = int(manifest.get("ubd_kmeans_iters", DEFAULTS["ubd_kmeans_iters"]))
    args.ubd_trigger_scale = float(manifest.get("ubd_trigger_scale", DEFAULTS["ubd_trigger_scale"]))
    args.ubd_lp_epochs = int(manifest.get("ubd_lp_epochs", DEFAULTS["ubd_lp_epochs"]))
    args.ubd_lp_batch_size = manifest.get("ubd_lp_batch_size", DEFAULTS["ubd_lp_batch_size"])
    if args.ubd_lp_batch_size is not None:
        args.ubd_lp_batch_size = int(args.ubd_lp_batch_size)
    args.ubd_lp_lr = float(manifest.get("ubd_lp_lr", DEFAULTS["ubd_lp_lr"]))
    args.ubd_lambda_clean = float(manifest.get("ubd_lambda_clean", DEFAULTS["ubd_lambda_clean"]))
    args.ubd_lambda_filter = float(manifest.get("ubd_lambda_filter", DEFAULTS["ubd_lambda_filter"]))
    args.ubd_lambda_maintain = float(manifest.get("ubd_lambda_maintain", DEFAULTS["ubd_lambda_maintain"]))
    args.ubd_lambda_bn = float(manifest.get("ubd_lambda_bn", DEFAULTS["ubd_lambda_bn"]))
    args.bti_val_ratio = float(manifest.get("bti_val_ratio", DEFAULTS["bti_val_ratio"]))
    args.bti_min_val_per_class = int(manifest.get("bti_min_val_per_class", DEFAULTS["bti_min_val_per_class"]))
    args.bti_max_val_per_class = int(manifest.get("bti_max_val_per_class", DEFAULTS["bti_max_val_per_class"]))
    args.bti_mask_epochs = int(manifest.get("bti_mask_epochs", DEFAULTS["bti_mask_epochs"]))
    args.bti_gen_epochs = int(manifest.get("bti_gen_epochs", DEFAULTS["bti_gen_epochs"]))
    args.bti_unlearn_epochs = int(manifest.get("bti_unlearn_epochs", DEFAULTS["bti_unlearn_epochs"]))
    args.bti_batch_size = manifest.get("bti_batch_size", DEFAULTS["bti_batch_size"])
    if args.bti_batch_size is not None:
        args.bti_batch_size = int(args.bti_batch_size)
    args.bti_mask_lr = float(manifest.get("bti_mask_lr", DEFAULTS["bti_mask_lr"]))
    args.bti_gen_lr = float(manifest.get("bti_gen_lr", DEFAULTS["bti_gen_lr"]))
    args.bti_unlearn_lr = float(manifest.get("bti_unlearn_lr", DEFAULTS["bti_unlearn_lr"]))
    args.bti_gen_hidden = int(manifest.get("bti_gen_hidden", DEFAULTS["bti_gen_hidden"]))
    args.bti_gen_dropout = float(manifest.get("bti_gen_dropout", DEFAULTS["bti_gen_dropout"]))
    args.bti_norm_bound = float(manifest.get("bti_norm_bound", DEFAULTS["bti_norm_bound"]))
    args.bti_mask_l1 = float(manifest.get("bti_mask_l1", DEFAULTS["bti_mask_l1"]))
    args.bti_lambda_benign = float(manifest.get("bti_lambda_benign", DEFAULTS["bti_lambda_benign"]))
    args.bti_lambda_backdoor = float(manifest.get("bti_lambda_backdoor", DEFAULTS["bti_lambda_backdoor"]))
    args.bti_lambda_norm = float(manifest.get("bti_lambda_norm", DEFAULTS["bti_lambda_norm"]))
    args.bti_lambda_clean = float(manifest.get("bti_lambda_clean", DEFAULTS["bti_lambda_clean"]))
    args.bti_lambda_gen_ce = float(manifest.get("bti_lambda_gen_ce", DEFAULTS["bti_lambda_gen_ce"]))
    args.bti_lambda_anti_target = float(manifest.get("bti_lambda_anti_target", DEFAULTS["bti_lambda_anti_target"]))
    args.bti_lambda_target = float(manifest.get("bti_lambda_target", DEFAULTS["bti_lambda_target"]))
    args.bti_lambda_distill = float(manifest.get("bti_lambda_distill", DEFAULTS["bti_lambda_distill"]))
    args.bti_lambda_bn = float(manifest.get("bti_lambda_bn", DEFAULTS["bti_lambda_bn"]))
    args.bti_poison_fraction = float(manifest.get("bti_poison_fraction", DEFAULTS["bti_poison_fraction"]))
    args.bti_party_aware = bool(manifest.get("bti_party_aware", DEFAULTS["bti_party_aware"]))
    args.bti_use_known_label = bool(manifest.get("bti_use_known_label", DEFAULTS["bti_use_known_label"]))
    args.bti_p_epochs = int(manifest.get("bti_p_epochs", DEFAULTS["bti_p_epochs"]))
    args.bti_p_lr = float(manifest.get("bti_p_lr", DEFAULTS["bti_p_lr"]))
    args.bti_p_norm_bound = float(manifest.get("bti_p_norm_bound", DEFAULTS["bti_p_norm_bound"]))
    args.bti_lambda_p_clean = float(manifest.get("bti_lambda_p_clean", DEFAULTS["bti_lambda_p_clean"]))
    args.bti_lambda_p_gen = float(manifest.get("bti_lambda_p_gen", DEFAULTS["bti_lambda_p_gen"]))
    args.bti_lambda_p_identity = float(manifest.get("bti_lambda_p_identity", DEFAULTS["bti_lambda_p_identity"]))
    args.bti_lambda_p_anti_target = float(manifest.get("bti_lambda_p_anti_target", DEFAULTS["bti_lambda_p_anti_target"]))
    args.bti_lambda_p_benign = float(manifest.get("bti_lambda_p_benign", DEFAULTS["bti_lambda_p_benign"]))
    args.mae_dim = int(manifest.get("mae_dim", DEFAULTS["mae_dim"]))
    default_mae_epochs = 50 if args.D == "Imagenette" else DEFAULTS["mae_epochs"]
    args.mae_epochs = int(
        _manifest_value_or_default(manifest, "mae_epochs", default_mae_epochs)
    )
    args.k_cos = float(manifest.get("k_cos", DEFAULTS["k_cos"]))
    args.swd_proj = int(manifest.get("swd_proj", DEFAULTS["swd_proj"]))
    args.vflmonitor_fast_eval = bool(manifest.get("vflmonitor_fast_eval", DEFAULTS["vflmonitor_fast_eval"]))
    args.vflmonitor_fast_batch_size = int(manifest.get("vflmonitor_fast_batch_size", DEFAULTS["vflmonitor_fast_batch_size"]))
    args.tie_rand_seed = manifest.get("tie_rand_seed", None)
    args.detection_signal_benchmark = bool(manifest.get("detection_signal_benchmark", DEFAULTS["detection_signal_benchmark"]))
    args.detection_signal_max_samples_per_split = int(manifest.get("detection_signal_max_samples_per_split", DEFAULTS["detection_signal_max_samples_per_split"]))
    args.detection_signal_paired_sampling = bool(manifest.get("detection_signal_paired_sampling", DEFAULTS["detection_signal_paired_sampling"]))
    args.detection_signal_same_ids = bool(manifest.get("detection_signal_same_ids", DEFAULTS["detection_signal_same_ids"]))
    args.detection_signal_sampling_seed = int(manifest.get("detection_signal_sampling_seed", DEFAULTS["detection_signal_sampling_seed"]))
    args.detection_signal_save_records = bool(manifest.get("detection_signal_save_records", DEFAULTS["detection_signal_save_records"]))
    args.detection_signal_oracle_record_actions = bool(manifest.get("detection_signal_oracle_record_actions", DEFAULTS["detection_signal_oracle_record_actions"]))
    args.detection_signal_save_embeddings = bool(manifest.get("detection_signal_save_embeddings", DEFAULTS["detection_signal_save_embeddings"]))
    args.detection_signal_clean_fpr = float(manifest.get("detection_signal_clean_fpr", DEFAULTS["detection_signal_clean_fpr"]))
    args.post_detection_quarantine_eval = bool(manifest.get("post_detection_quarantine_eval", DEFAULTS["post_detection_quarantine_eval"]))
    args.quarantine_split_fraction = float(manifest.get("quarantine_split_fraction", DEFAULTS["quarantine_split_fraction"]))
    args.quarantine_policy = manifest.get("quarantine_policy", DEFAULTS["quarantine_policy"])
    args.quarantine_candidate_parties = manifest.get("quarantine_candidate_parties", DEFAULTS["quarantine_candidate_parties"])
    args.quarantine_top_k = int(manifest.get("quarantine_top_k", DEFAULTS["quarantine_top_k"]))
    args.quarantine_actions = manifest.get("quarantine_actions", DEFAULTS["quarantine_actions"])
    args.quarantine_include_bounds = bool(manifest.get("quarantine_include_bounds", DEFAULTS["quarantine_include_bounds"]))
    args.train_time_shapley_repair = bool(manifest.get("train_time_shapley_repair", DEFAULTS["train_time_shapley_repair"]))
    args.train_time_shapley_action = manifest.get("train_time_shapley_action", DEFAULTS["train_time_shapley_action"])
    args.train_time_shapley_start_epoch = int(manifest.get("train_time_shapley_start_epoch", DEFAULTS["train_time_shapley_start_epoch"]))
    args.train_time_shapley_update_interval = int(manifest.get("train_time_shapley_update_interval", DEFAULTS["train_time_shapley_update_interval"]))
    args.train_time_shapley_calibration_batches = int(manifest.get("train_time_shapley_calibration_batches", DEFAULTS["train_time_shapley_calibration_batches"]))
    args.train_time_shapley_calibration_max_samples_per_batch = int(manifest.get("train_time_shapley_calibration_max_samples_per_batch", DEFAULTS["train_time_shapley_calibration_max_samples_per_batch"]))
    args.train_time_shapley_top_k = int(manifest.get("train_time_shapley_top_k", DEFAULTS["train_time_shapley_top_k"]))
    args.train_time_shapley_lambda = float(manifest.get("train_time_shapley_lambda", DEFAULTS["train_time_shapley_lambda"]))
    args.train_time_shapley_consistency_lambda = float(manifest.get("train_time_shapley_consistency_lambda", DEFAULTS["train_time_shapley_consistency_lambda"]))
    args.adaptive_attack_mode = _manifest_value_or_default(
        manifest, "adaptive_attack_mode", DEFAULTS["adaptive_attack_mode"]
    )
    for key in (
        "adaptive_attack_steps",
        "adaptive_attack_warmup_steps",
        "adaptive_attack_restarts",
        "adaptive_attack_restart_seed",
        "adaptive_attack_max_samples",
        "adaptive_attack_subset_chunk_size",
    ):
        setattr(
            args,
            key,
            int(_manifest_value_or_default(manifest, key, DEFAULTS[key])),
        )
    for key in (
        "adaptive_attack_step_size",
        "adaptive_attack_target_margin",
        "adaptive_attack_evasion_weight",
        "adaptive_attack_safe_score",
        "adaptive_attack_budget_scale",
        "adaptive_attack_restart_scale",
    ):
        setattr(
            args,
            key,
            float(_manifest_value_or_default(manifest, key, DEFAULTS[key])),
        )
    args.adaptive_attack_norm = _manifest_value_or_default(
        manifest, "adaptive_attack_norm", DEFAULTS["adaptive_attack_norm"]
    )
    args.poison_ratio = manifest.get("poison_ratio", DEFAULTS["poison_ratio"])
    args.badvfl_rn = manifest.get("badvfl_rn", DEFAULTS["badvfl_rn"])
    args.badvfl_selection = manifest.get("badvfl_selection", DEFAULTS["badvfl_selection"])
    args.badvfl_label_source = manifest.get("badvfl_label_source", DEFAULTS["badvfl_label_source"])
    args.badvfl_probe_top_k = int(manifest.get("badvfl_probe_top_k", DEFAULTS["badvfl_probe_top_k"]))
    args.badvfl_forced_source_classes = manifest.get(
        "badvfl_forced_source_classes",
        DEFAULTS["badvfl_forced_source_classes"],
    )
    forced_target = manifest.get("badvfl_forced_target_class", DEFAULTS["badvfl_forced_target_class"])
    args.badvfl_forced_target_class = None if forced_target in (None, "") else int(forced_target)
    args.badvfl_min_target_pool = int(manifest.get("badvfl_min_target_pool", DEFAULTS["badvfl_min_target_pool"]))
    args.badvfl_target_pool_fallback = manifest.get(
        "badvfl_target_pool_fallback",
        DEFAULTS["badvfl_target_pool_fallback"],
    )
    args.badvfl_aux_per_class = manifest.get("badvfl_aux_per_class", DEFAULTS["badvfl_aux_per_class"])
    args.badvfl_window_size = int(manifest.get("badvfl_window_size", DEFAULTS["badvfl_window_size"]))
    args.badvfl_trigger_strength = float(manifest.get("badvfl_trigger_strength", DEFAULTS["badvfl_trigger_strength"]))
    args.badvfl_trigger_objective = manifest.get("badvfl_trigger_objective", DEFAULTS["badvfl_trigger_objective"])
    args.badvfl_trigger_steps = int(manifest.get("badvfl_trigger_steps", DEFAULTS["badvfl_trigger_steps"]))
    args.badvfl_trigger_lr = float(manifest.get("badvfl_trigger_lr", DEFAULTS["badvfl_trigger_lr"]))
    args.badvfl_target_loss_weight = float(manifest.get("badvfl_target_loss_weight", DEFAULTS["badvfl_target_loss_weight"]))
    args.badvfl_eval_scope = manifest.get("badvfl_eval_scope", DEFAULTS["badvfl_eval_scope"])
    args.badvfl_eval_trigger_mode = manifest.get(
        "badvfl_eval_trigger_mode",
        DEFAULTS["badvfl_eval_trigger_mode"],
    )
    args.badvfl_eval_trigger_batch_size = int(
        manifest.get(
            "badvfl_eval_trigger_batch_size",
            DEFAULTS["badvfl_eval_trigger_batch_size"],
        )
    )
    args.badvfl_eval_trigger_verify_samples = int(
        manifest.get(
            "badvfl_eval_trigger_verify_samples",
            DEFAULTS["badvfl_eval_trigger_verify_samples"],
        )
    )
    args.badvfl_eval_trigger_verify_atol = float(
        manifest.get(
            "badvfl_eval_trigger_verify_atol",
            DEFAULTS["badvfl_eval_trigger_verify_atol"],
        )
    )
    args.badvfl_disable_eval_cache = bool(manifest.get("badvfl_disable_eval_cache", DEFAULTS["badvfl_disable_eval_cache"]))
    args.badvfl_eval_cache_root = manifest.get(
        "badvfl_eval_cache_root",
        DEFAULTS["badvfl_eval_cache_root"],
    )
    args.badvfl_surrogate_epochs = int(manifest.get("badvfl_surrogate_epochs", DEFAULTS["badvfl_surrogate_epochs"]))
    args.badvfl_surrogate_hidden = int(manifest.get("badvfl_surrogate_hidden", DEFAULTS["badvfl_surrogate_hidden"]))
    args.badvfl_tabular_trigger_fraction = float(manifest.get("badvfl_tabular_trigger_fraction", DEFAULTS["badvfl_tabular_trigger_fraction"]))
    args.badvfl_tabular_trigger_std_mult = float(manifest.get("badvfl_tabular_trigger_std_mult", DEFAULTS["badvfl_tabular_trigger_std_mult"]))
    args.badvfl_class_pair_max_samples = int(manifest.get("badvfl_class_pair_max_samples", DEFAULTS["badvfl_class_pair_max_samples"]))
    args.badvfl_poison_count = int(manifest.get("badvfl_poison_count", DEFAULTS["badvfl_poison_count"]))
    args.badvfl_budget_min_target_ratio = float(manifest.get("badvfl_budget_min_target_ratio", DEFAULTS["badvfl_budget_min_target_ratio"]))
    args.badvfl_budget_min_source_ratio = float(manifest.get("badvfl_budget_min_source_ratio", DEFAULTS["badvfl_budget_min_source_ratio"]))
    args.badvfl_budget_min_poison_count = int(manifest.get("badvfl_budget_min_poison_count", DEFAULTS["badvfl_budget_min_poison_count"]))
    tecb_target = manifest.get("tecb_target_class", DEFAULTS["tecb_target_class"])
    args.tecb_target_class = None if tecb_target in (None, "") else int(tecb_target)
    args.tecb_known_target_count = int(manifest.get("tecb_known_target_count", DEFAULTS["tecb_known_target_count"]))
    args.tecb_known_target_ratio = float(manifest.get("tecb_known_target_ratio", DEFAULTS["tecb_known_target_ratio"]))
    tecb_id_count = manifest.get("tecb_known_target_id_count", DEFAULTS["tecb_known_target_id_count"])
    args.tecb_known_target_id_count = None if tecb_id_count is None else int(tecb_id_count)
    args.tecb_cbp_start_epoch = int(manifest.get("tecb_cbp_start_epoch", DEFAULTS["tecb_cbp_start_epoch"]))
    args.tecb_cbp_epochs = int(manifest.get("tecb_cbp_epochs", DEFAULTS["tecb_cbp_epochs"]))
    args.tecb_enable_tga = bool(manifest.get("tecb_enable_tga", DEFAULTS["tecb_enable_tga"]))
    args.tecb_tga_start_epoch = int(manifest.get("tecb_tga_start_epoch", DEFAULTS["tecb_tga_start_epoch"]))
    args.tecb_tga_epochs = int(manifest.get("tecb_tga_epochs", DEFAULTS["tecb_tga_epochs"]))
    args.tecb_lambda_tga = float(manifest.get("tecb_lambda_tga", DEFAULTS["tecb_lambda_tga"]))
    args.tecb_tga_poison_multiplier = float(manifest.get("tecb_tga_poison_multiplier", DEFAULTS["tecb_tga_poison_multiplier"]))
    args.tecb_tga_loss_mode = _manifest_value_or_default(
        manifest,
        "tecb_tga_loss_mode",
        DEFAULTS["tecb_tga_loss_mode"],
    )
    args.tecb_eps = float(manifest.get("tecb_eps", DEFAULTS["tecb_eps"]))
    args.tecb_alpha = float(manifest.get("tecb_alpha", DEFAULTS["tecb_alpha"]))
    args.tecb_delta_init = manifest.get("tecb_delta_init", DEFAULTS["tecb_delta_init"])
    args.tecb_eval_scope = manifest.get("tecb_eval_scope", DEFAULTS["tecb_eval_scope"])
    args.tecb_delta_parties = manifest.get("tecb_delta_parties", DEFAULTS["tecb_delta_parties"])
    args.tecb_payload = manifest.get("tecb_payload", DEFAULTS["tecb_payload"])
    args.bm_alloc = manifest.get("bm_alloc", DEFAULTS["bm_alloc"])
    args.center_loss_weight = manifest.get("center_loss_weight", DEFAULTS["center_loss_weight"])

    args.run_timestamp = manifest.get("run_timestamp")
    args.run_name = manifest.get("run_name")
    args.run_suffix = manifest.get("run_suffix")
    args.output_root = manifest.get("output_root")
    args.base_run_dir = manifest.get("base_run_dir")
    args.base_run_name = manifest.get("base_run_name")
    args.base_run_suffix = manifest.get("base_run_suffix")
    args.base_checkpoint_path = manifest.get("base_checkpoint_path")
    args.checkpoint_path = manifest.get("checkpoint_path")
    return args
