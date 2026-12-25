import random
from collections import defaultdict
from typing import Callable, List

import pandas as pd

from utils import (
    apply_data_preparations_seq,
    calculate_ate_linear_regression_lstsq,
    get_fill_combinations,
    get_min_treatment_counts,
    check_positivity_retention
)


class RandomSearch:
    def search(self,
               df: pd.DataFrame,
               common_causes: List[str],
               transformations_dict: dict[str, Callable],
               whole_table_ops: List[str],
               sequence_length: int,
               legal_ops_by_type,
               sequence_to_extend=None
               ):

        col_types = df.attrs.get('col_types', None)

        min_counts = get_min_treatment_counts(
            df, treatment_col='treatment'
        )

        actions = [
            (col, transformation)
            for col in common_causes
            for transformation in transformations_dict.keys()
            if transformation in legal_ops_by_type[col_types[col]]
            and not transformation.startswith('fill_')
        ] + [
            ('TABLE', op)
            for op in whole_table_ops
            if not op.startswith('fill_')
        ]

        random.shuffle(actions)

        sequence = () if sequence_to_extend is None else sequence_to_extend

        seen_transformation_classes_per_col = defaultdict(set)

        for (op, col) in sequence:
            if op.startswith('fill_'):
                continue

            trans_class = op.split("_")[0]
            seen_transformation_classes_per_col[col].add(trans_class)

        if df.isna().any(axis=None):
            fill_methods = get_fill_combinations(df, col_types, legal_ops_by_type)
            valid_fill_methods = []

            for fill_seq in fill_methods:
                filled_df = apply_data_preparations_seq(
                    df, fill_seq, transformations_dict
                )

                if check_positivity_retention(
                    filled_df, treatment_col='treatment', min_counts=min_counts
                ):
                    valid_fill_methods.append(fill_seq)

            if not valid_fill_methods:
                return None, None

            sequence = random.choice(valid_fill_methods)

        # Check the initial sequence
        curr_df = apply_data_preparations_seq(
            df, sequence, transformations_dict
        )

        if not check_positivity_retention(
            curr_df, treatment_col='treatment', min_counts=min_counts
        ):
            return None, None

        for _ in range(sequence_length):
            found_action = False

            while not found_action and len(actions) > 0:
                col, transformation = actions.pop()
                trans_class = transformation.split("_")[0]

                if trans_class in seen_transformation_classes_per_col[col]:
                    continue

                candidate_sequence = sequence + ((transformation, col),)

                curr_df = apply_data_preparations_seq(
                    df, candidate_sequence, transformations_dict
                )

                if not check_positivity_retention(
                    curr_df, treatment_col='treatment', min_counts=min_counts
                ):
                    continue

                sequence = candidate_sequence
                seen_transformation_classes_per_col[col].add(trans_class)
                found_action = True

        curr_df = apply_data_preparations_seq(
            df, sequence, transformations_dict
        )

        new_ate = calculate_ate_linear_regression_lstsq(
            curr_df, 'treatment', 'outcome', common_causes
        )

        return sequence, new_ate
