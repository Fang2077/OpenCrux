"""Tests for graph/task_queue_plugin.py TaskPool — thread-safe in-memory task pool."""

import pytest
from graph.task_queue_plugin import TaskPool, TaskData


def make_task(task_id="t1", content="do stuff", priority=0):
    return TaskData(task_id=task_id, content=content, priority=priority)


class TestTaskPoolBasics:
    """Core add/get/remove/size operations."""

    def test_new_pool_is_empty(self):
        pool = TaskPool()
        assert pool.is_empty
        assert pool.size == 0

    def test_add_and_get(self):
        pool = TaskPool()
        task = make_task("t1", "hello")
        assert pool.add(task) is True
        assert pool.size == 1
        assert pool.is_empty is False
        retrieved = pool.get("t1")
        assert retrieved is not None
        assert retrieved.content == "hello"

    def test_get_nonexistent(self):
        pool = TaskPool()
        assert pool.get("ghost") is None

    def test_add_duplicate_overwrites(self):
        pool = TaskPool()
        pool.add(make_task("t1", "first"))
        # Adding with same ID overwrites in dict (returns True)
        assert pool.add(make_task("t1", "second")) is True
        assert pool.size == 1
        assert pool.get("t1").content == "second"

    def test_get_all(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        all_tasks = pool.get_all()
        assert len(all_tasks) == 2
        assert {t.task_id for t in all_tasks} == {"a", "b"}


class TestTaskPoolRemoval:
    """Removal and clearing."""

    def test_remove_existing(self):
        pool = TaskPool()
        pool.add(make_task("t1"))
        removed = pool.remove("t1")
        assert removed.task_id == "t1"
        assert pool.size == 0

    def test_remove_nonexistent(self):
        pool = TaskPool()
        assert pool.remove("ghost") is None

    def test_clear(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.clear()
        assert pool.size == 0
        assert pool.is_empty


class TestTaskPoolCapacity:
    """max_size enforcement."""

    def test_reject_when_full(self):
        pool = TaskPool(max_size=2)
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        assert pool.size == 2
        assert pool.add(make_task("c")) is False
        assert pool.size == 2

    def test_add_after_remove_makes_room(self):
        pool = TaskPool(max_size=2)
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.remove("a")
        assert pool.add(make_task("c")) is True
        assert pool.size == 2


class TestTaskPoolActiveQueue:
    """activate / complete_active / revert_active state machine."""

    def test_activate_moves_from_pending_to_active(self):
        pool = TaskPool()
        pool.add(make_task("t1"))
        t = pool.activate("t1")
        assert t is not None
        assert t.task_id == "t1"
        assert pool.size == 0          # removed from pending
        assert pool.active_size == 1   # added to active

    def test_activate_nonexistent(self):
        pool = TaskPool()
        assert pool.activate("ghost") is None

    def test_complete_active(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.activate("a")
        completed = pool.complete_active()
        assert len(completed) == 1
        assert completed[0].task_id == "a"
        assert pool.active_size == 0
        assert pool.size == 1  # "b" still pending

    def test_revert_active(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.activate("a")
        count = pool.revert_active()
        assert count == 1
        assert pool.active_size == 0
        assert pool.size == 2  # both back in pending

    def test_revert_empty_active(self):
        pool = TaskPool()
        assert pool.revert_active() == 0

    def test_activate_second_while_one_active(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.activate("a")
        pool.activate("b")
        assert pool.active_size == 2
        assert pool.size == 0

    def test_complete_active_clears_all(self):
        pool = TaskPool()
        pool.add(make_task("a"))
        pool.add(make_task("b"))
        pool.activate("a")
        pool.activate("b")
        completed = pool.complete_active()
        assert len(completed) == 2
        assert pool.active_size == 0


class TestTaskData:
    """TaskData dataclass fields."""

    def test_default_priority(self):
        t = TaskData(task_id="id", content="cmd")
        assert t.priority == 0
        assert t.session_id == ""
        assert t.operator_id == "local"
        assert t.conversation_id == "default"
        assert t.thinking is False
        assert t.correlation_id == ""
        assert t.reply_to == ""

    def test_create_time_set(self):
        t = TaskData(task_id="id", content="cmd")
        assert t.create_time > 0
