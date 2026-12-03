"""report_splits.py - class distribution of every classification split (Comment 3).
Usage inside the notebook after the split cells:
    from report_splits import describe
    describe("Experiment 1 (159 lesions)", y_train_1, y_test_1, groups_train_1, groups_test_1)
    describe("Experiment 2 (final model)", y_train_2, y_test_2, groups_train_2, groups_test_2)
"""
import pandas as pd

def describe(name, y_train, y_test, pid_train=None, pid_test=None):
    t = pd.DataFrame({"Training": pd.Series(y_train).value_counts().sort_index(),
                      "Test": pd.Series(y_test).value_counts().sort_index()}).fillna(0).astype(int)
    t["Total"] = t.sum(1)
    t.loc["Total"] = t.sum()
    print(f"\n===== {name} =====\n{t}")
    if pid_train is not None and pid_test is not None:
        overlap = set(pid_train) & set(pid_test)
        print(f"Patients: train={len(set(pid_train))}, test={len(set(pid_test))}, overlap={len(overlap)}")
    return t
