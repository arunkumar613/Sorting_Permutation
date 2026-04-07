import numpy as np
from scipy.stats import kendalltau


def full_sequence_accuracy(pred_list, true_list):
    correct = 0
    for p, t in zip(pred_list, true_list):
        if np.array_equal(p, t):
            correct += 1
    return correct / len(true_list)


def elementwise_accuracy(pred_list, true_list):
    total = 0
    correct = 0
    for p, t in zip(pred_list, true_list):
        correct += np.sum(p == t)
        total += len(t)
    return correct / total


def kendall_scores(pred_list, true_list):
    scores = []
    for p, t in zip(pred_list, true_list):
        tau, _ = kendalltau(p, t)
        scores.append(tau)
    return scores


def rank_error(pred_list, true_list):
    errors = []
    for p, t in zip(pred_list, true_list):
        errors.extend(np.abs(p - t))
    return errors