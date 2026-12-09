"""The Lab 07 functions still pass the supplied checks after the move into a module."""

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    core.check_bellman_backup(bellman_backup)


def test_bellman_backup_passes_check_with_delivery_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_q_learning_functions_pass_supplied_check():
    core.check_q_learning(epsilon_greedy, q_update)
