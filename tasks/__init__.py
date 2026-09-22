"""Lazy task adapters for the four Intent-Eval domains."""


def get_task(task_name, version=None):
    kwargs = {} if version is None else {"version": version}
    if task_name == "math":
        from tasks.math import TaskMath

        return TaskMath(**kwargs)
    if task_name.startswith("actions"):
        from tasks.actions import TaskActions

        return TaskActions(**kwargs)
    if task_name.startswith("database"):
        from tasks.database import TaskDatabase

        return TaskDatabase(**kwargs)
    if task_name == "code":
        from tasks.code import TaskCode

        return TaskCode(**kwargs)
    raise ValueError(f"Task {task_name} not supported")
