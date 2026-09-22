import os, re, sqlite3, threading, tqdm, random, time
from typing import Tuple, Any, List, Set
from itertools import product
from collections import defaultdict
from tasks.database.eval_spider_parse import get_all_preds_for_execution, remove_distinct
from itertools import chain
from utils import print_colored


threadLock = threading.Lock()
TIMEOUT = 10
MAX_COLUMN_PERMUTATIONS = 10_000
EXEC_TMP_DIR = 'tmp/'

def permute_tuple(element: Tuple, perm: Tuple) -> Tuple:
    assert len(element) == len(perm)
    return tuple([element[i] for i in perm])


def unorder_row(row: Tuple) -> Tuple:
    return tuple(sorted(row, key=lambda x: str(x) + str(type(x))))


# unorder each row in the table
# [result_1 and result_2 has the same bag of unordered row]
# is a necessary condition of
# [result_1 and result_2 are equivalent in denotation]
def quick_rej(result1: List[Tuple], result2: List[Tuple], order_matters: bool) -> bool:
    s1 = [unorder_row(row) for row in result1]
    s2 = [unorder_row(row) for row in result2]
    if order_matters:
        return s1 == s2
    else:
        return set(s1) == set(s2)


# return whether two bag of relations are equivalent
def multiset_eq(l1: List, l2: List) -> bool:
    if len(l1) != len(l2):
        return False
    d = defaultdict(int)
    for e in l1:
        d[e] = d[e] + 1
    for e in l2:
        d[e] = d[e] - 1
        if d[e] < 0:
            return False
    return True


def get_constraint_permutation(tab1_sets_by_columns: List[Set], result2: List[Tuple]):
    num_cols = len(result2[0])
    perm_constraints = [{i for i in range(num_cols)} for _ in range(num_cols)]
    if num_cols <= 3:
        return product(*perm_constraints)

    # we sample 20 rows and constrain the space of permutations
    for _ in range(20):
        random_tab2_row = random.choice(result2)

        for tab1_col in range(num_cols):
            for tab2_col in set(perm_constraints[tab1_col]):
                if random_tab2_row[tab2_col] not in tab1_sets_by_columns[tab1_col]:
                    perm_constraints[tab1_col].remove(tab2_col)
    return product(*perm_constraints)


# check whether two denotations are correct
def result_eq(result1: List[Tuple], result2: List[Tuple], order_matters: bool) -> bool:
    if len(result1) == 0 and len(result2) == 0:
        return True

    # if length is not the same, then they are definitely different bag of rows
    if len(result1) != len(result2):
        return False

    num_cols = len(result1[0])

    # if the results do not have the same number of columns, they are different
    if len(result2[0]) != num_cols:
        return False

    # unorder each row and compare whether the denotation is the same
    # this can already find most pair of denotations that are different
    if not quick_rej(result1, result2, order_matters):
        return False

    # the rest of the problem is in fact more complicated than one might think
    # we want to find a permutation of column order and a permutation of row order,
    # s.t. result_1 is the same as result_2
    # we return true if we can find such column & row permutations
    # and false if we cannot
    tab1_sets_by_columns = [{row[i] for row in result1} for i in range(num_cols)]

    # on a high level, we enumerate all possible column permutations that might make result_1 == result_2
    # we decrease the size of the column permutation space by the function get_constraint_permutation
    # if one of the permutation make result_1, result_2 equivalent, then they are equivalent
    for permutation_index, perm in enumerate(
        get_constraint_permutation(tab1_sets_by_columns, result2)
    ):
        if permutation_index >= MAX_COLUMN_PERMUTATIONS:
            raise RuntimeError(
                f"column permutation search exceeded {MAX_COLUMN_PERMUTATIONS} candidates"
            )
        if len(perm) != len(set(perm)):
            continue
        if num_cols == 1:
            result2_perm = result2
        else:
            result2_perm = [permute_tuple(element, perm) for element in result2]
        if order_matters:
            if result1 == result2_perm:
                return True
        else:
            # in fact the first condition must hold if the second condition holds
            # but the first is way more efficient implementation-wise
            # and we use it to quickly reject impossible candidates
            if set(result1) == set(result2_perm) and multiset_eq(result1, result2_perm):
                return True
    return False


def replace_cur_year(query: str) -> str:
    return re.sub(
        r"YEAR\s*\(\s*CURDATE\s*\(\s*\)\s*\)\s*", "2020", query, flags=re.IGNORECASE
    )


def exec_on_db(
    sqlite_path: str, query: str, timeout: float = TIMEOUT
) -> Tuple[str, Any]:
    query = replace_cur_year(query)
    if not os.path.exists(sqlite_path):
        return "exception", FileNotFoundError(sqlite_path)
    deadline = time.monotonic() + timeout
    try:
        with sqlite3.connect(sqlite_path, timeout=timeout) as connection:
            connection.execute("PRAGMA query_only = ON")
            connection.set_progress_handler(
                lambda: int(time.monotonic() >= deadline),
                10_000,
            )
            connection.text_factory = lambda b: b.decode(errors="ignore")
            return "result", connection.execute(query).fetchall()
    except Exception as error:
        return "exception", error


# postprocess the model predictions to avoid execution errors
# e.g. removing spaces between ">" and "="
def postprocess(query: str) -> str:
    query = query.replace('> =', '>=').replace('< =', '<=').replace('! =', '!=')
    return query


# approximate whether p_str and g_str are semantically equivalent
# db is the database path
# we are going to evaluate whether they are equivalent in all the databases
# that are in the same directory as db
# 0 if denotationally equivalent
# 1 otherwise
# the meaning of each auxillary argument can be seen in the parser definition in evaluation.py
def eval_exec_match(db: str, p_str: str, g_str: str, plug_value: bool, keep_distinct: bool, progress_bar_for_each_datapoint: bool, *, diagnostics: dict | None = None) -> int:
    if diagnostics is not None:
        diagnostics.update(outcome=None, checked_predictions=0, database_checks=0,
                           prediction_execution_errors=0, result_mismatches=0, first_failure=None)
    # post-process the prediction.
    # e.g. removing spaces between ">" and "="
    p_str, g_str = postprocess(p_str), postprocess(g_str)
    if not keep_distinct:
        p_str = remove_distinct(p_str)
        g_str = remove_distinct(g_str)

    # we decide whether two denotations are equivalent based on "bag semantics"
    # https://courses.cs.washington.edu/courses/cse444/10sp/lectures/lecture16.pdf
    # if there is order by in query, then we assume order of the rows matter
    # order by might also be used to find the max/min instead of sorting,
    # but in that case the result mostly only contains one row and hence order_matters does not make a difference
    order_matters = 'order by' in g_str.lower()

    # find all databases in the same directory
    db_dir = os.path.dirname(db)
    db_paths = [os.path.join(db_dir, basename) for basename in os.listdir(db_dir) if '.sqlite' in basename]
    if not db_paths:
        if diagnostics is not None:
            diagnostics["outcome"] = "missing_database"
        raise FileNotFoundError("No SQLite evaluation database was found")


    preds = [p_str]
    # if plug in value (i.e. we do not consider value prediction correctness)
    # enumerate all ways to plug in values in the gold query to the model predictions
    # otherwise, we only evaluate the predicted query with its own value prediction
    if plug_value:
        _, preds = get_all_preds_for_execution(g_str, p_str)
        # we did not add this line in our EMNLP work
        # this reduces "false negatives" when value is substituted
        preds = chain([p_str], preds)
    max_chain_length = 100
    for chain_idx, pred in enumerate(preds):
        # Added by Philippe to avoid infinite loops
        if chain_idx >= max_chain_length:
            print_colored(f"[Spider Exec Eval] predicted query is too long: {pred}", "red")
            pred_passes = 0
            if diagnostics is not None:
                diagnostics["outcome"] = "candidate_limit"
            break

        pred_passes = 1
        if diagnostics is not None:
            diagnostics["checked_predictions"] += 1
        # compare the gold and predicted denotations on each database in the directory
        # wrap with progress bar if required
        if progress_bar_for_each_datapoint:
            ranger = tqdm.tqdm(db_paths)
        else:
            ranger = db_paths

        for db_path in ranger:
            g_flag, g_denotation = exec_on_db(db_path, g_str)
            p_flag, p_denotation = exec_on_db(db_path, pred)
            if diagnostics is not None:
                diagnostics["database_checks"] += 1
                if g_flag == "exception":
                    diagnostics["outcome"] = "gold_execution_error"

            # we should expect the gold to be succesfully executed on the database
            assert g_flag != 'exception', 'gold query %s has error on database file %s' % (g_str, db_path)

            # wrong if execution fails
            if p_flag == 'exception':
                # print in purple: "there was an error executing"
                # print_colored(f"[Spider Exec Eval] there was an error executing the predicted query ({p_denotation})", "purple")
                pred_passes = 0
                if diagnostics is not None:
                    diagnostics["prediction_execution_errors"] += 1
                    if diagnostics["first_failure"] is None:
                        diagnostics["first_failure"] = {
                            "kind": "prediction_execution_error", "database": os.path.basename(db_path),
                            "error_type": type(p_denotation).__name__, "message": str(p_denotation),
                        }

            # if denotations are not equivalent, the prediction must be wrong
            elif not result_eq(g_denotation, p_denotation, order_matters=order_matters):
                pred_passes = 0
                if diagnostics is not None:
                    diagnostics["result_mismatches"] += 1
                    if diagnostics["first_failure"] is None:
                        diagnostics["first_failure"] = {"kind": "result_mismatch", "database": os.path.basename(db_path)}
            if pred_passes == 0:
                break

        # the model prediction has the same denotation as the gold for all databases
        if pred_passes == 1:
            if diagnostics is not None:
                diagnostics["outcome"] = "correct"
            return 1

    # none of the predictions passed
    if diagnostics is not None and diagnostics["outcome"] is None:
        diagnostics["outcome"] = (
            "result_mismatch" if diagnostics["result_mismatches"] else "prediction_execution_error"
        )
    return 0
