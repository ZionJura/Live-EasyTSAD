"""Instrument MEMTO's k-means and retain prior centers for empty clusters."""
import functools
import inspect

import torch
from EasyTSAD.Runtime.Progress import report_progress


def instrument_kmeans(function):
    # Use the same initialization, distance, updates and stopping criterion as
    # the locked kmeans-pytorch implementation. Empty means would yield NaN;
    # keeping the old center leaves that cluster's objective contribution zero.
    helpers = function.__globals__
    signature = inspect.signature(function)

    @functools.wraps(function)
    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        points = bound.arguments['X']
        count = bound.arguments['num_clusters']
        distance = bound.arguments['distance']
        tolerance = bound.arguments['tol']
        device = bound.arguments['device']
        finite = bool(torch.isfinite(points).all().item())
        print('MEMTO K-means query shape={}, finite={}'.format(tuple(points.shape), finite), flush=True)
        if not finite:
            raise ValueError('MEMTO K-means queries contain nonfinite values; shape={}'.format(tuple(points.shape)))
        if distance == 'euclidean':
            pairwise = helpers['pairwise_distance']
        elif distance == 'cosine':
            pairwise = helpers['pairwise_cosine']
        else:
            raise NotImplementedError('unsupported K-means distance: {}'.format(distance))
        points = points.float().to(device)
        centers = helpers['initialize'](points, count)
        report_progress('kmeans_iteration', unit='iteration', completed=0, device=device)
        for iteration in range(1, 10001):
            choices = torch.argmin(pairwise(points, centers), dim=1)
            previous = centers.clone()
            empty = []
            for index in range(count):
                selected = torch.nonzero(choices == index).reshape(-1).to(device)
                if selected.numel():
                    centers[index] = torch.index_select(points, 0, selected).mean(dim=0)
                else:
                    empty.append(index)
            shift = torch.sum(torch.sqrt(torch.sum((centers - previous) ** 2, dim=1)))
            if not torch.isfinite(centers).all().item() or not torch.isfinite(shift).item():
                raise RuntimeError('MEMTO K-means nonfinite center or shift at iteration {}'.format(iteration))
            report_progress('kmeans_iteration', unit='iteration', completed=iteration, device=device)
            if empty:
                print('MEMTO K-means iteration {} retained empty centers {}'.format(iteration, empty), flush=True)
            if shift ** 2 < tolerance:
                report_progress('kmeans_converged', device=device)
                return choices.cpu(), centers.cpu()
        raise RuntimeError('MEMTO K-means did not converge within 10000 iterations')

    return run
