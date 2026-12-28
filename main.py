import argparse

from experiment import Experiment, RandomExperiment, ProbabilitiesExperiment, FExperiment
from experiments import EXPERIMENTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_name", type=str, help="Experiment name, e.g., EXP1")
    parser.add_argument("mode", type=str,
                        choices=["brute", "brute_prob", "oe", "parallel", "astar", "probe","probe_bigram", "probe_brute_bigram", "probe_brute", "oe_no_bit_mask", "llm_zero_shot",
                                 "llm_few_shot", "llm_zero_shot_cot", "llm_few_shot_cot", "random", "probe_no_hash", "probe_probs_no_restart_no_hash", "probe_probs_with_restart_no_hash",
                                 "oe_no_hash", "probe_probs_no_restart", "probe_probs_no_restart_bigram", "probe_probs_with_restart", "probe_probs_with_restart_bigram", "greedy", "fprobe","fprobe_probs_no_restart", "fprobe_probs_with_restart"],
                        help="Which mode to run: brute OE or probe")
    args = parser.parse_args()
    config = EXPERIMENTS.get(args.exp_name)
    if config is None:
        raise ValueError(f"Experiment {args.exp_name} not found. Available: {list(EXPERIMENTS.keys())}")
    if args.mode == "random":
        experiment = RandomExperiment(
            df=config["df"],
            transformations_dict=config["transformations_dict"],
            common_causes=config["common_causes"],
            target_ate=config["target_ate"],
            epsilon=config["epsilon"],
            sequence_length=config["sequence_length"],
            legal_ops_by_type=config["legal_ops_by_type"],
            whole_df_ops=config['whole_df_ops']
        )
        experiment.run_random()
    if args.mode in ["probe_probs_no_restart", "probe_probs_with_restart", "probe_probs_no_restart_bigram", "probe_probs_with_restart_bigram", "greedy", "brute_prob", "probe_brute", "probe_brute_bigram", "probe_probs_no_restart_no_hash", "probe_probs_with_restart_no_hash"]:
        experiment = ProbabilitiesExperiment(
            df=config["df"],
            transformations_dict=config["transformations_dict"],
            common_causes=config["common_causes"],
            target_ate=config["target_ate"],
            epsilon=config["epsilon"],
            max_sequence_length=config["max_length"],
            op_probs=config["op_probs"],
            whole_df_ops=config.get("whole_df_ops", None),
            legal_ops_by_type=config.get("legal_ops_by_type", None),
            fill_by_type=config.get("legal_fill_by_type", None)
        )
        if args.mode == "probe_probs_no_restart":
            experiment.run_probe_no_restart()
        if args.mode == "probe_probs_with_restart":
            experiment.run_probe()
        if args.mode == "probe_probs_no_restart_bigram":
            experiment.run_probe_no_restart_bigram()
        if args.mode == "probe_probs_with_restart_bigram":
            experiment.run_probe()
        if args.mode == "probe_probs_no_restart_no_hash":
            experiment.run_probe_no_restart_no_hash()
        if args.mode == "probe_probs_with_restart_no_hash":
            experiment.run_probe_no_hash()
        if args.mode == "greedy":
            experiment.run_greedy()
        if args.mode == "brute_prob":
            experiment.run_brute_prob()
        if args.mode == "probe_brute":
            experiment.run_probe_brute()
        if args.mode == "probe_brute_bigram":
            experiment.run_probe_brute_bigram()
    if args.mode in ["fprobe","fprobe_probs_no_restart", "fprobe_probs_with_restart"]:
        experiment = FExperiment(
            df=config["df"],
            transformations_dict=config["transformations_dict"],
            common_causes=config["common_causes"],
            target_ate=config["target_ate"],
            epsilon=config["epsilon"],
            max_sequence_length=config["max_length"],
            op_probs=config["op_probs"],
            i=config["i"],
            seed=config["seed"],
            solution_sequence=config["solution_sequence"],
            whole_df_ops=config.get("whole_df_ops", None)
        )
        if args.mode == "fprobe":
            experiment.run_probe_uniform()
        if args.mode == "fprobe_probs_with_restart":
            experiment.run_probe_probs_with_restart()
        if args.mode == "fprobe_probs_no_restart":
            experiment.run_probe_probs_with_no_restart()
    else:
        experiment = Experiment(
            df=config["df"],
            transformations_dict=config["transformations_dict"],
            common_causes=config["common_causes"],
            target_ate=config["target_ate"],
            epsilon=config["epsilon"],
            max_length=config["max_length"],
            whole_df_ops=config.get("whole_df_ops", None),
            legal_ops_by_type=config.get("legal_ops_by_type", None),
            fill_by_type=config.get("legal_fill_by_type", None)
        )
        # Call the correct run method
        if args.mode == "brute":
            experiment.run_brute()
        # if args.mode == "oe":
        #     experiment.run_prune()
        # if args.mode == "astar":
        #     experiment.run_AStar()
        if args.mode == "probe":
            experiment.run_probe()
        if args.mode == "probe_bigram":
            experiment.run_probe_bigram()
        if args.mode == "probe_no_hash":
            experiment.run_probe_no_hash()
        # if args.mode == "oe_no_hash":
        #     experiment.run_prune_no_hash()
        # if args.mode == "oe_no_bit_mask":
        #     experiment.run_prune_no_bit_mask()
        if args.mode == "llm_zero_shot":
            experiment.run_llm_zero_shot()
        if args.mode == "llm_few_shot":
            experiment.run_llm_few_shot()
        if args.mode == "llm_zero_shot_cot":
            experiment.run_llm_zero_shot(True)
        elif args.mode == "llm_few_shot_cot":
            experiment.run_llm_few_shot(True)
