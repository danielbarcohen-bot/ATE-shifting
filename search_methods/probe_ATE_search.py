import math
import time
from abc import ABC, abstractmethod
from typing import List, Callable, Set, Tuple, Optional, Dict

import pandas as pd

from utils import apply_data_preparations_seq, calculate_ate_linear_regression_lstsq, \
    df_signature_fast, calculate_ate_with_uncertainty, get_fill_combinations, get_fill_options, calculate_ate_dml, \
    get_min_treatment_counts, check_positivity_retention


class ProbManager:
    START_STATE = 'START'

    def __init__(self,
                 operations,  # not fill just ops, format [op_name]
                 columns,
                 op_probs: Optional[Dict[str, float]] = None,
                 F_elements=None,
                 whole_df_ops=None,
                 legal_ops_by_type=None,
                 legal_fill_by_type=None,
                 col_types=None,
                 fill_columns=None,
                 transition_probs: Optional[Dict[str, Dict[str, float]]] = None,
                 op_to_family: Optional[Dict[str, str]] = None):
        self.use_transitions = transition_probs is not None
        self.probs = {}
        self.costs = {}
        self.fill_probs: Dict[Tuple[str, str], float] = {}
        self.fill_costs: Dict[Tuple[str, str], int] = {}

        self.whole_df_ops = whole_df_ops or []
        self.col_types = col_types or {}
        self.legal_ops_by_type = legal_ops_by_type or {}
        self.legal_fill_by_type = legal_fill_by_type or {}
        self.fill_columns = fill_columns or []

        fill_ops = get_fill_options(fill_columns, col_types, self.legal_fill_by_type)
        legal_operations = [
            (op, col) for op in operations for col in columns
            if not op.startswith('fill_') and op in legal_ops_by_type[col_types[col]]
        ]
        legal_operations += [(op, 'TABLE') for op in self.whole_df_ops if not op.startswith('fill_')]
        if F_elements is not None:
            legal_operations = list(filter(lambda op_col: op_col[0] + "#" + op_col[1] in F_elements, legal_operations))

        # Fast O(1) lookup mapping full operation name -> family name.
        # Defaults first, so a partial op_to_family only overrides what it lists.
        self.op_to_family = {op: op.split("_")[0] for op, _ in legal_operations}
        self.op_to_family.update(op_to_family or {})

        if self.use_transitions:
            self._initialize_transition_weights(legal_operations, fill_ops, transition_probs)
        else:
            self._initialize_unigram_weights(legal_operations, fill_ops, op_probs)

    def get_family(self, func_name: str) -> str:
        return self.op_to_family.get(func_name, func_name.split("_")[0])

    def get_sequence_cost(self, sequence) -> int:
        if not self.use_transitions:
            return sum(self.costs[(func_name, col)] for func_name, col in sequence)

        total_cost = 0
        prev_family = self.START_STATE
        for func_name, col in sequence:
            if func_name.startswith('fill_'):
                total_cost += self.fill_costs[(func_name, col)]
            else:
                total_cost += self.costs[prev_family][(func_name, col)]
                prev_family = self.get_family(func_name)
        return total_cost

    def _initialize_unigram_weights(self,
                                    operations: List[Tuple[str, str]],
                                    fill_ops: List[Tuple[str, str]],
                                    op_probs: Optional[Dict[str, float]] = None) -> None:
        elements_to_add = operations + fill_ops
        for op, col in elements_to_add:
            if op_probs is None:
                prob = 1.0 / len(elements_to_add)
            else:
                op_elements = [elem for elem in elements_to_add if elem[0] == op]
                prob = op_probs[op] / len(op_elements)
            self.probs[(op, col)] = prob

        total = sum(self.probs.values())
        self.probs = {k: v / total for k, v in self.probs.items()}
        for f_elem, p in self.probs.items():
            self.costs[f_elem] = self._calculate_cost(p)

    def _initialize_transition_weights(self,
                                       operations: List[Tuple[str, str]],
                                       fill_ops: List[Tuple[str, str]],
                                       transition_probs: Dict[str, Dict[str, float]]) -> None:
        if fill_ops:
            uniform_fill = 1.0 / len(fill_ops)
            for f_op in fill_ops:
                self.fill_probs[f_op] = uniform_fill
                self.fill_costs[f_op] = self._calculate_cost(uniform_fill)

        elements_by_family: Dict[str, List[Tuple[str, str]]] = {}
        for op, col in operations:
            fam = self.get_family(op)
            elements_by_family.setdefault(fam, []).append((op, col))

        all_prev_states = [self.START_STATE] + list(elements_by_family.keys())

        for prev_fam in all_prev_states:
            row_probs: Dict[Tuple[str, str], float] = {}
            for next_fam, fam_elements in elements_by_family.items():
                fam_trans_prob = transition_probs.get(prev_fam, {}).get(next_fam, 0.0)
                elem_prob = fam_trans_prob / len(fam_elements)
                for op_col in fam_elements:
                    row_probs[op_col] = elem_prob

            row_total = sum(row_probs.values())
            if row_total > 0:
                row_probs = {k: v / row_total for k, v in row_probs.items()}
            elif operations:
                row_probs = {k: 1.0 / len(operations) for k in operations}

            self.probs[prev_fam] = row_probs
            self.costs[prev_fam] = {op_col: self._calculate_cost(p) for op_col, p in row_probs.items()}

    def _calculate_cost(self, prob: float) -> int:
        if prob <= 0.0:
            return 10 ** 9
        return int(math.ceil(-math.log2(prob)))

    def get_sequence_probability(self, sequence) -> float:
        if not self.use_transitions:
            probability = 1.0
            for func_name, col in sequence:
                probability *= self.probs[(func_name, col)]
            return probability

        probability = 1.0
        prev_family = self.START_STATE
        for func_name, col in sequence:
            if func_name.startswith('fill_'):
                probability *= self.fill_probs[(func_name, col)]
            else:
                probability *= self.probs[prev_family][(func_name, col)]
                prev_family = self.get_family(func_name)
        return probability

    def update_weights(self, probe_sequence, alpha=0.2) -> None:
        if not self.use_transitions:
            rule_counts = {}
            for op, col in probe_sequence:
                rule_counts[(op, col)] = rule_counts.get((op, col), 0) + 1

            total = sum(rule_counts.values())
            new_probs = {
                rule_key: (1.0 - alpha) * self.probs[rule_key] + alpha * (rule_counts.get(rule_key, 0) / total)
                for rule_key in self.probs.keys()
            }
            total = sum(new_probs.values())
            self.probs = {k: v / total for k, v in new_probs.items()}
            for rule_key, p in self.probs.items():
                self.costs[rule_key] = self._calculate_cost(p)
            return

        transition_counts: Dict[str, Dict[Tuple[str, str], int]] = {}
        prev_family = self.START_STATE
        for op, col in probe_sequence:
            if op.startswith('fill_'):
                continue
            transition_counts.setdefault(prev_family, {})
            transition_counts[prev_family][(op, col)] = transition_counts[prev_family].get((op, col), 0) + 1
            prev_family = self.get_family(op)

        for prev_fam, counts in transition_counts.items():
            total_row_counts = sum(counts.values())
            if total_row_counts == 0 or prev_fam not in self.probs:
                continue

            new_row = {
                op_col: (1.0 - alpha) * curr_p + alpha * (counts.get(op_col, 0) / total_row_counts)
                for op_col, curr_p in self.probs[prev_fam].items()
            }
            row_total = sum(new_row.values())
            self.probs[prev_fam] = {k: v / row_total for k, v in new_row.items()}
            self.costs[prev_fam] = {op_col: self._calculate_cost(p) for op_col, p in self.probs[prev_fam].items()}


class DuplicateDetector(ABC):
    """Strategy for detecting duplicate dataframes during search.

    `state` is whatever else affects the cost of future moves: the last op family
    in transition mode, None in unigram mode.
    """

    @abstractmethod
    def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]],
                   state: Optional[str] = None) -> bool:
        pass

    @abstractmethod
    def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
        pass


class NullDuplicateDetector(DuplicateDetector):
    def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]],
                   state: Optional[str] = None) -> bool:
        return True

    def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
        pass


class HashDuplicateDetector(DuplicateDetector):
    def __init__(self, func_prefixes: set[str], confounders: List[str]):
        self.seen_dfs: Set[Tuple] = set()
        self.func_prefixes = {f: i for i, f in enumerate(tuple(func_prefixes))}
        self.col_masks = {c: 1 << i for i, c in enumerate(['TABLE', *confounders])}

    def _make_key(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]],
                  state: Optional[str] = None) -> tuple:
        signature = df_signature_fast(df, common_causes)
        families = [0] * len(self.func_prefixes)
        for (f, c) in used_families:
            if f in self.func_prefixes and c in self.col_masks:
                families[self.func_prefixes[f]] |= self.col_masks[c]
        return (signature, state) + tuple(families)

    def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]],
                   state: Optional[str] = None) -> bool:
        key = self._make_key(df, common_causes, used_families, state)
        if key in self.seen_dfs:
            return False
        self.seen_dfs.add(key)
        return True

    def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
        self.seen_dfs = {self._make_key(df, common_causes, [])}


class EqualityDuplicateDetector(DuplicateDetector):
    def __init__(self, func_prefixes: set[str]):
        self.seen_dfs: List[Tuple[Optional[str], frozenset, pd.DataFrame]] = []

    def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]],
                   state: Optional[str] = None) -> bool:
        fam_set = frozenset(used_families)
        if any(state == seen_state and fam_set == seen_fams and df.equals(seen)
               for seen_state, seen_fams, seen in self.seen_dfs):
            return False
        self.seen_dfs.append((state, fam_set, df))
        return True

    def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
        self.seen_dfs = [(None, frozenset(), df)]


class ProbeATESearch:
    def __init__(self, use_restart=True, op_probs=None, is_brute=False, use_hash=True,
                 seq_ates_writer=None, transition_probs=None, op_to_family: Optional[Dict[str, str]] = None):
        self.use_restart = use_restart
        self.op_probs = op_probs
        self.transition_probs = transition_probs
        self.op_to_family = op_to_family
        self.is_brute = is_brute
        self.use_hash = use_hash
        self._duplicate_detector = None
        self.transformations_dict = None
        self.F_elements = None
        self.whole_df_ops = None
        self.fill_by_type = None
        self.fill_columns = None
        self.seq_ates_writer = seq_ates_writer

    def _create_duplicate_detector(self, is_brute: bool, use_hash: bool, func_prefixes: set[str],
                                   confounders: List[str]) -> DuplicateDetector:
        if is_brute:
            return NullDuplicateDetector()
        elif use_hash:
            return HashDuplicateDetector(func_prefixes, confounders)
        else:
            return EqualityDuplicateDetector(func_prefixes)

    def search(self, df: pd.DataFrame, common_causes: List[str], target_ate: float, epsilon: float,
               transformations_dict: dict[str, Callable], time_out_sec: int = 14400,
               F_elements: List[str] = None, whole_df_ops: List[str] = None, legal_ops_by_type=None,
               fill_by_type=None):
        self.transformations_dict = transformations_dict
        self.F_elements = F_elements
        self.whole_df_ops = whole_df_ops
        self.legal_ops_by_type = legal_ops_by_type
        self.fill_by_type = fill_by_type
        self.col_types = df.attrs.get('col_types', None)
        self.fill_columns = [col for col in df.columns if df[col].isna().any()]

        prob_manager = ProbManager(
            list(transformations_dict.keys()),
            common_causes,
            op_probs=self.op_probs,
            F_elements=F_elements,
            whole_df_ops=whole_df_ops,
            legal_ops_by_type=self.legal_ops_by_type,
            legal_fill_by_type=self.fill_by_type,
            col_types=self.col_types,
            fill_columns=self.fill_columns,
            transition_probs=self.transition_probs,
            op_to_family=self.op_to_family
        )
        op_to_family = prob_manager.op_to_family

        self._duplicate_detector = self._create_duplicate_detector(
            self.is_brute, self.use_hash, set(op_to_family.values()), common_causes
        )
        df_ = df.copy()
        min_counts = get_min_treatment_counts(df, treatment_col='treatment')

        if self.fill_columns:
            print(f'No start ate, there are {len(self.fill_columns)} columns with missing values')
        else:
            print(f"START ATE IS: {calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome', common_causes)}")

        bank, init_distance, best_init = self._init_bank(df_, common_causes, target_ate, prob_manager)
        if init_distance < epsilon:
            print(f"FOUND SOLUTION WITH NO NEED OF DATA PREP\nsequence is: {best_init}", flush=True)
            return best_init

        cost = 1
        best_ate_error = init_distance
        smallest_distance_from_target = init_distance
        distances_at_time_from_target = [(smallest_distance_from_target, 0)]
        checked = 0
        start_time = time.time()

        while True:
            if time.time() - start_time > time_out_sec:
                print("\n\n*** TIMED OUT!! ***\n")
                print(f"distances from ATE (with time):\n{distances_at_time_from_target}", flush=True)
                break

            should_restart = False
            if cost not in bank:
                bank[cost] = []

            for prev_family, move, move_cost in self.moves_under_cost(cost, prob_manager):
                if should_restart:
                    break

                if (cost - move_cost) not in bank:
                    continue

                for seq in bank[cost - move_cost]:
                    if prev_family is not None:
                        last_family = (
                            ProbManager.START_STATE
                            if (len(seq) == 0 or seq[-1][0].startswith('fill_'))
                            else op_to_family[seq[-1][0]]
                        )
                        if prev_family != last_family:
                            continue

                    func_name, col = move
                    new_seq = seq + ((func_name, col),)

                    # Enforce operation repetition rules (same family per column / TABLE)
                    curr_family = op_to_family[func_name]
                    if any(op_to_family.get(f_n) == curr_family for f_n, c in seq if c == col):
                        continue

                    curr_df = apply_data_preparations_seq(df_, new_seq, transformations_dict)
                    if not check_positivity_retention(curr_df, treatment_col='treatment', min_counts=min_counts):
                        continue
                    checked += 1

                    new_ate = calculate_ate_linear_regression_lstsq(curr_df, 'treatment', 'outcome', common_causes)
                    current_error = abs(new_ate - target_ate)
                    if self.seq_ates_writer is not None:
                        self.seq_ates_writer.writerow((new_seq, new_ate))

                    if current_error < smallest_distance_from_target:
                        smallest_distance_from_target = current_error
                        distances_at_time_from_target.append((current_error, time.time() - start_time))

                    if current_error < epsilon:
                        self._print_solution(
                            new_seq,
                            calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome', common_causes)
                            if not self.fill_columns else 'N/A',
                            new_ate, prob_manager, curr_df, common_causes, checked, start_time,
                            distances_at_time_from_target
                        )
                        return new_seq

                    used_families = [(op_to_family[f_n], c) for f_n, c in new_seq if f_n in op_to_family]
                    # In transition mode the last family decides future costs, so it is part of the state
                    state = curr_family if prob_manager.use_transitions else None
                    if not self._duplicate_detector.add_if_new(curr_df, common_causes, used_families, state):
                        continue

                    bank[cost].append(new_seq)

                    if self.use_restart and current_error < best_ate_error * 0.9:
                        print(
                            f"PROBE TRIGGERED! Error reduced from {best_ate_error:.3f} to {current_error:.3f} (ATE went to {new_ate})."
                        )
                        prob_manager.update_weights(new_seq)
                        bank, smallest_distance_from_target, _ = self._init_bank(
                            df_, common_causes, target_ate, prob_manager
                        )
                        distances_at_time_from_target.append((smallest_distance_from_target, time.time() - start_time))
                        cost = 1
                        should_restart = True
                        best_ate_error = current_error

                    if should_restart:
                        break

            if not should_restart:
                cost += 1

    def _init_bank(self, df_: pd.DataFrame, common_causes: List[str], target_ate: float,
                   prob_manager: 'ProbManager') -> Tuple[Dict[int, List[Tuple]], float, Tuple]:
        self._duplicate_detector.reset(df_, common_causes)

        if self.fill_by_type is None or not df_.isnull().values.any():
            baseline_ate = calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome', common_causes)
            return {0: [()]}, abs(baseline_ate - target_ate), ()

        fill_methods = [
            (seq, prob_manager.get_sequence_cost(seq))
            for seq in get_fill_combinations(df_, self.col_types, self.fill_by_type)
        ]
        fill_methods.sort(key=lambda x: x[1])
        print(f"{len(fill_methods)} options to fill missing")
        bank = {}
        smallest_distance_from_target = None
        best_init = None
        for fill_sequence, fill_cost in fill_methods:
            filled_df = apply_data_preparations_seq(df_, fill_sequence, self.transformations_dict)
            if not self._duplicate_detector.add_if_new(filled_df, common_causes, []):
                continue
            new_ate = calculate_ate_linear_regression_lstsq(filled_df, 'treatment', 'outcome', common_causes)
            if fill_cost not in bank:
                bank[fill_cost] = []
            bank[fill_cost].append(fill_sequence)
            if smallest_distance_from_target is None or abs(new_ate - target_ate) < smallest_distance_from_target:
                smallest_distance_from_target = abs(new_ate - target_ate)
                best_init = fill_sequence
        return bank, smallest_distance_from_target, best_init

    def _print_solution(self, solution_seq: Tuple, baseline_ate: float | str, new_ate: float,
                        prob_manager: 'ProbManager', curr_df: pd.DataFrame, common_causes: List[str],
                        checked: int, start_time: float, distances_at_time_from_target: List) -> None:
        print(f"""***
FINISHED
ATE before: {baseline_ate}
ATE now is: {new_ate}
sequence is: {solution_seq}
***""", flush=True)

        print(f"Execution time: {time.time() - start_time:.3f} sec")
        print(f"distances from ATE (with time):\n{distances_at_time_from_target}", flush=True)

        if self.use_restart:
            temp_prob_manager = ProbManager(
                list(self.transformations_dict.keys()),
                common_causes,
                op_probs=self.op_probs,
                F_elements=self.F_elements,
                whole_df_ops=self.whole_df_ops,
                legal_ops_by_type=self.legal_ops_by_type,
                legal_fill_by_type=self.fill_by_type,
                col_types=self.col_types,
                fill_columns=self.fill_columns,
                transition_probs=self.transition_probs,
                op_to_family=self.op_to_family
            )
            if self.op_probs is None:
                print("the probe is uniform-based, not prob! compare yourself.")
            print(
                f"(REAL, NOT adjusted by restarts) probability of this sequence is: {temp_prob_manager.get_sequence_probability(solution_seq)}"
            )
        else:
            print(f"probability of this sequence is: {prob_manager.get_sequence_probability(solution_seq)}")

        try:
            print(
                f"uncertainty:\n{calculate_ate_with_uncertainty(curr_df.copy(), 'treatment', 'outcome', common_causes)}"
            )
        except Exception as e:
            print(f"Failed to calculate uncertainty:\n{e}")

        print(f"checked:\n{checked}", flush=True)

    def moves_under_cost(self, cost: int, prob_manager: 'ProbManager') -> List[
        Tuple[Optional[str], Tuple[str, str], int]]:
        if not prob_manager.use_transitions:
            return [
                (None, op_col, fcost)
                for op_col, fcost in prob_manager.costs.items()
                if fcost <= cost and not op_col[0].startswith('fill_')
            ]

        moves = []
        for prev_family, row_costs in prob_manager.costs.items():
            for op_col, fcost in row_costs.items():
                if fcost <= cost and not op_col[0].startswith('fill_'):
                    moves.append((prev_family, op_col, fcost))
        return moves
# import math
# import time
# from abc import ABC, abstractmethod
# from typing import List, Callable, Set, Tuple, Optional, Dict
#
# import pandas as pd
#
# from utils import apply_data_preparations_seq, calculate_ate_linear_regression_lstsq, \
#     df_signature_fast, calculate_ate_with_uncertainty, get_fill_combinations, get_fill_options, calculate_ate_dml, \
#     get_min_treatment_counts, check_positivity_retention
#
#
# class ProbManager:
#     def __init__(self,
#                  operations,  # not fill just ops, format [(op,col)]
#                  columns,
#                  op_probs=None,
#                  F_elements=None,
#                  whole_df_ops=None,
#                  legal_ops_by_type=None,
#                  legal_fill_by_type=None,
#                  col_types=None, fill_columns=None):
#         self.probs = {}
#         self.costs = {}
#         self.whole_df_ops = whole_df_ops or []
#         self.col_types = col_types or {}
#         self.legal_ops_by_type = legal_ops_by_type or {}
#         self.legal_fill_by_type = legal_fill_by_type or {}
#         fill_ops = get_fill_options(fill_columns, col_types, self.legal_fill_by_type)
#         operations = [(op, col) for op in operations for col in columns if op in legal_ops_by_type[col_types[col]]]
#         operations += [(op, 'TABLE') for op in whole_df_ops]
#         if F_elements is not None:
#             operations = list(filter(lambda op_col: op_col[0] + "#" + op_col[1] in F_elements, operations))
#         self.fill_columns = fill_columns or []
#         self._initialize_weights(
#             operations,
#             fill_ops,
#             columns,
#             op_probs
#         )
#
#     def get_sequence_cost(self, sequence) -> int:
#         return sum(self.costs[(func_name, col)] for func_name, col in sequence)
#
#     def _initialize_weights(self,
#                             operations: List[Tuple[str, str]],
#                             fill_ops: List[Tuple[str, str]],
#                             columns: List[str],
#                             op_probs: Optional[Dict[str, float]] = None
#                             ) -> None:
#
#         elements_to_add = operations + fill_ops
#
#         # Step 2: Assign probabilities and costs to each element
#         for op, col in elements_to_add:
#             if op_probs is None:
#                 # Uniform: each element gets equal probability
#                 prob = 1.0 / len(elements_to_add)
#             else:
#                 # Weighted: distribute operation's probability among its elements
#                 op_elements = [elem for elem in elements_to_add if elem[0] == op]
#                 num_op_elements = len(op_elements)
#
#                 # Each element of this operation gets equal share of op's probability
#                 prob = op_probs[op] / num_op_elements
#
#             self.probs[(op, col)] = prob
#
#         # Step 3: Normalize so all elements (fills included) sum to 1, then derive costs
#         total = sum(self.probs.values())
#         self.probs = {k: v / total for k, v in self.probs.items()}
#         for f_elem in self.probs:
#             self.costs[f_elem] = self._calculate_cost(f_elem)
#
#     def _parse_element(self, f_elem: str) -> tuple:
#         op, col = f_elem.split("#", 1)  # split on first # only
#         return op, col
#
#     def _calculate_cost(self, rule_name: str):
#         return int(math.ceil(-math.log2(self.probs[rule_name])))
#
#     def get_sequence_probability(self, sequence):
#         probability = 1
#         for func_name, col in sequence:
#             probability *= self.probs[(func_name, col)]
#         return probability
#
#     def update_weights(self, probe_sequence, alpha=0.2):
#         rule_counts = {}
#         for op, col in probe_sequence:
#             rule_counts[(op, col)] = rule_counts.get((op, col), 0) + 1
#
#         empirical = {r: 0.0 for r in self.probs.keys()}
#         total = sum(rule_counts.values())
#         for rule_key, count in rule_counts.items():
#             empirical[rule_key] = count / total
#
#         new_probs = {}
#         for rule_key in self.probs.keys():
#             new_probs[rule_key] = (1.0 - alpha) * self.probs[rule_key] + alpha * empirical.get(rule_key, 0.0)
#
#         total = sum(new_probs.values())
#         self.probs = {k: v / total for k, v in new_probs.items()}
#
#         for rule_key in self.probs.keys():
#             self.costs[rule_key] = self._calculate_cost(rule_key)
#
#
# class DuplicateDetector(ABC):
#     """Strategy for detecting duplicate dataframes during search."""
#
#     @abstractmethod
#     def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]]) -> bool:
#         """
#         Check if df was seen. If NOT seen, register it and return True.
#         If already seen, return False.
#         """
#         pass
#
#     @abstractmethod
#     def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
#         """Clear seen states and reinitialize."""
#         pass
#
#
# class NullDuplicateDetector(DuplicateDetector):
#     """Brute-force: always considers states as new (never stores them)."""
#
#     def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]]) -> bool:
#         return True
#
#     def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
#         pass
#
#
# class HashDuplicateDetector(DuplicateDetector):
#     """Use fast hash signatures to detect duplicates."""
#
#     def __init__(self, func_prefixes: set[str], confounders: List[str]):
#         self.seen_dfs: Set[Tuple] = set()
#         self.func_prefixes = {f: i for i, f in enumerate(tuple(func_prefixes))}
#         # One bit per column; 'TABLE' is the column name of whole-table ops
#         self.col_masks = {c: 1 << i for i, c in enumerate(['TABLE', *confounders])}
#
#     def _make_key(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]]) -> tuple:
#         signature = df_signature_fast(df, common_causes)
#         families = [0] * len(self.func_prefixes)
#         for (f, c) in used_families:
#             if f in self.func_prefixes and c in self.col_masks:
#                 families[self.func_prefixes[f]] |= self.col_masks[c]
#         return (signature,) + tuple(families)
#
#     def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]]) -> bool:
#         # Signature is calculated ONLY ONCE per dataframe
#         key = self._make_key(df, common_causes, used_families)
#         if key in self.seen_dfs:
#             return False
#
#         self.seen_dfs.add(key)
#         return True
#
#     def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
#         key = self._make_key(df, common_causes, [])
#         self.seen_dfs = {key}
#
#
# class EqualityDuplicateDetector(DuplicateDetector):
#     """Use dataframe equality checks to detect duplicates."""
#
#     def __init__(self, func_prefixes: set[str]):
#         self.seen_dfs: List[pd.DataFrame] = []
#
#     def add_if_new(self, df: pd.DataFrame, common_causes: List[str], used_families: List[Tuple[str, str]]) -> bool:
#         if any(df.equals(seen) for seen in self.seen_dfs):
#             return False
#
#         self.seen_dfs.append(df)
#         return True
#
#     def reset(self, df: pd.DataFrame, common_causes: List[str]) -> None:
#         self.seen_dfs = [df]
#
#
# class ProbeATESearch:
#     def __init__(self, use_restart=True, op_probs=None, is_brute=False, use_hash=True,
#                  seq_ates_writer=None):
#         self.use_restart = use_restart
#         self.op_probs = op_probs
#         self.is_brute = is_brute
#         self.use_hash = use_hash
#         self._duplicate_detector = None
#         self.transformations_dict = None  # Will be set during search
#         self.F_elements = None
#         self.whole_df_ops = None
#         self.fill_by_type = None
#         self.fill_columns = None
#         self.seq_ates_writer = seq_ates_writer
#
#     def _create_duplicate_detector(self, is_brute: bool, use_hash: bool, func_prefixes: set[str],
#                                    confounders: List[str]) -> DuplicateDetector:
#         """Factory method to create the appropriate duplicate detector."""
#         if is_brute:
#             return NullDuplicateDetector()
#         elif use_hash:
#             return HashDuplicateDetector(func_prefixes, confounders)
#         else:
#             return EqualityDuplicateDetector(func_prefixes)
#
#     def search(self, df: pd.DataFrame, common_causes: List[str], target_ate: float, epsilon: float,
#                transformations_dict: dict[str, Callable], time_out_sec: int = 14400,
#                F_elements: List[str] = None, whole_df_ops: List[str] = None, legal_ops_by_type=None,
#                fill_by_type=None):
#         # Store for access in helper methods
#         self.transformations_dict = transformations_dict
#         self.F_elements = F_elements
#         self.whole_df_ops = whole_df_ops
#         self.legal_ops_by_type = legal_ops_by_type
#         self.fill_by_type = fill_by_type
#         self.col_types = df.attrs.get('col_types', None)
#         self.fill_columns = [col for col in df.columns if df[col].isna().any()]
#         # Precompute function prefixes once at startup
#         func_prefixes = {func_name: func_name.split("_")[0] for func_name in transformations_dict.keys()}
#         self._duplicate_detector = self._create_duplicate_detector(
#             self.is_brute, self.use_hash, set(func_prefixes.values()), common_causes
#         )
#         df_ = df.copy()
#
#         prob_manager = ProbManager(list(transformations_dict.keys()),
#                                    common_causes, self.op_probs, F_elements, whole_df_ops, self.legal_ops_by_type,
#                                    legal_fill_by_type=self.fill_by_type, col_types=self.col_types,
#                                    fill_columns=self.fill_columns)
#
#         min_counts = get_min_treatment_counts(df, treatment_col='treatment')
#
#         if self.fill_columns:
#             print(f'No start ate, there are {len(self.fill_columns)} columns with missing values')
#         else:
#             print(f"START ATE IS: {calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome', common_causes)}")
#
#         bank, init_distance, best_init = self._init_bank(df_, common_causes, target_ate, prob_manager)
#         if init_distance < epsilon:
#             print(f"FOUND SOLUTION WITH NO NEED OF DATA PREP\nsequence is: {best_init}", flush=True)
#             return best_init
#
#         cost = 1
#         best_ate_error = init_distance
#
#         smallest_distance_from_target = init_distance
#         distances_at_time_from_target = [(smallest_distance_from_target, 0)]
#         checked = 0
#         start_time = time.time()
#
#         while True:
#             if time.time() - start_time > time_out_sec:
#                 print("\n\n*** TIMED OUT!! ***\n")
#                 print(f"distances from ATE (with time):\n{distances_at_time_from_target}", flush=True)
#                 break
#
#             should_restart = False
#             if cost not in bank:
#                 bank[cost] = []
#
#             for move in self.moves_under_cost(cost, prob_manager):
#                 if should_restart:
#                     break
#
#                 if (cost - prob_manager.costs[move]) not in bank:
#                     continue
#
#                 for seq in bank[cost - prob_manager.costs[move]]:
#                     func_name, col = move
#                     new_seq = seq + ((func_name, col),)
#
#                     # Enforce operation repetition rules
#                     if whole_df_ops and func_name in whole_df_ops:
#                         if any(f_n == func_name for f_n, c in seq):
#                             continue
#                     curr_prefix = func_prefixes[func_name]
#                     if any(func_prefixes[f_n] == curr_prefix for f_n, c in seq if c == col):
#                         continue
#
#                     curr_df = apply_data_preparations_seq(df_, new_seq, transformations_dict)
#                     if not check_positivity_retention(curr_df, treatment_col='treatment', min_counts=min_counts):
#                         # Prune this pipeline path
#                         continue
#                     checked += 1
#
#                     new_ate = calculate_ate_linear_regression_lstsq(curr_df, 'treatment', 'outcome', common_causes)
#                     current_error = abs(new_ate - target_ate)
#                     if self.seq_ates_writer is not None:
#                         self.seq_ates_writer.writerow((new_seq, new_ate))
#
#                     # Track progress
#                     if current_error < smallest_distance_from_target:
#                         smallest_distance_from_target = current_error
#                         distances_at_time_from_target.append((current_error, time.time() - start_time))
#
#                     # Found solution within tolerance
#                     if current_error < epsilon:
#                         self._print_solution(new_seq,
#                                              calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome',
#                                                                                    common_causes) if not self.fill_columns else 'N/A',
#                                              new_ate, prob_manager,
#                                              curr_df, common_causes, checked, start_time,
#                                              distances_at_time_from_target)
#                         return new_seq
#
#                     # Skip if we've seen this state before
#                     used_families = [(func_prefixes[f_n], c) for f_n, c in new_seq if f_n in func_prefixes]
#                     if not self._duplicate_detector.add_if_new(curr_df, common_causes, used_families):
#                         continue
#
#                     bank[cost].append(new_seq)
#
#                     # Probe trigger: found significant improvement
#                     if self.use_restart and current_error < best_ate_error * 0.9:
#                         print(
#                             f"PROBE TRIGGERED! Error reduced from {best_ate_error:.3f} to {current_error:.3f} (ATE went to {new_ate}).")
#                         prob_manager.update_weights(new_seq)
#
#                         # Reset for restart
#                         bank, smallest_distance_from_target, _ = self._init_bank(df_, common_causes, target_ate,
#                                                                                  prob_manager)
#                         distances_at_time_from_target.append((smallest_distance_from_target, time.time() - start_time))
#
#                         cost = 1
#                         should_restart = True
#                         best_ate_error = current_error
#
#                     if should_restart:
#                         break
#
#             if not should_restart:
#                 cost += 1
#
#     def _init_bank(self, df_: pd.DataFrame, common_causes: List[str], target_ate: float,
#                    prob_manager: 'ProbManager') -> Tuple[Dict[int, List[Tuple]], float, Tuple]:
#         """Reset the duplicate detector and build the initial bank.
#         Returns (bank, smallest distance from target among the initial sequences, best initial sequence)."""
#         self._duplicate_detector.reset(df_, common_causes)
#
#         if self.fill_by_type is None or not df_.isnull().values.any():
#             baseline_ate = calculate_ate_linear_regression_lstsq(df_, 'treatment', 'outcome', common_causes)
#             return {0: [()]}, abs(baseline_ate - target_ate), ()  # init with the empty sequence
#
#         fill_methods = [(seq, prob_manager.get_sequence_cost(seq)) for seq in
#                         get_fill_combinations(df_, self.col_types, self.fill_by_type)]
#         fill_methods.sort(key=lambda x: x[1])
#         print(f"{len(fill_methods)} options to fill missing")
#         bank = {}
#         smallest_distance_from_target = None
#         best_init = None
#         for fill_sequence, fill_cost in fill_methods:
#             filled_df = apply_data_preparations_seq(df_, fill_sequence, self.transformations_dict)
#             if not self._duplicate_detector.add_if_new(filled_df, common_causes, []):  # OE on the fill sequences
#                 continue
#             new_ate = calculate_ate_linear_regression_lstsq(filled_df, 'treatment', 'outcome', common_causes)
#             if fill_cost not in bank:
#                 bank[fill_cost] = []
#             bank[fill_cost].append(fill_sequence)
#             if smallest_distance_from_target is None or abs(new_ate - target_ate) < smallest_distance_from_target:
#                 smallest_distance_from_target = abs(new_ate - target_ate)
#                 best_init = fill_sequence
#         return bank, smallest_distance_from_target, best_init
#
#     def _print_solution(self, solution_seq: Tuple, baseline_ate: float | str, new_ate: float,
#                         prob_manager: 'ProbManager', curr_df: pd.DataFrame, common_causes: List[str],
#                         checked: int, start_time: float, distances_at_time_from_target: List) -> None:
#         """Print the solution details."""
#         print(f"""***
# FINISHED
# ATE before: {baseline_ate}
# ATE now is: {new_ate}
# sequence is: {solution_seq}
# ***""", flush=True)
#
#         print(f"Execution time: {time.time() - start_time:.3f} sec")
#         print(f"distances from ATE (with time):\n{distances_at_time_from_target}", flush=True)
#
#         if self.use_restart:
#             temp_prob_manager = ProbManager(
#                 list(self.transformations_dict.keys()),
#                 common_causes, self.op_probs, self.F_elements, self.whole_df_ops, self.legal_ops_by_type,
#                 legal_fill_by_type=self.fill_by_type, col_types=self.col_types, fill_columns=self.fill_columns)
#             print(
#                 f"(REAL, NOT adjusted by restarts) probability of this sequence is: {temp_prob_manager.get_sequence_probability(solution_seq)}")
#         else:
#             print(f"probability of this sequence is: {prob_manager.get_sequence_probability(solution_seq)}")
#
#         try:
#             print(
#                 f"uncertainty:\n{calculate_ate_with_uncertainty(curr_df.copy(), 'treatment', 'outcome', common_causes)}")
#         except Exception as e:
#             print(f"Failed to calculate uncertainty:\n{e}")
#
#         print(f"checked:\n{checked}", flush=True)
#
#     def moves_under_cost(self, cost: int, prob_manager: 'ProbManager') -> List[str]:
#         return [f for (f, fcost) in prob_manager.costs.items() if fcost <= cost and not f[0].startswith('fill_')]
