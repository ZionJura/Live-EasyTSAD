"""EasyTSAD adapter for the official adversarial HMM augmentation method."""
import numpy as np
from scipy import linalg
from hmmlearn import hmm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from EasyTSAD.Methods import BaseMethod
from EasyTSAD.Runtime.Progress import progress_iter, report_progress


def _distance(mu_model, cov_model, mu_data, cov_data):
    numerator = linalg.det(cov_model) ** .25 * linalg.det(cov_data) ** .25
    average = (cov_model + cov_data) / 2
    delta = mu_model - mu_data
    return float(1 - numerator / linalg.det(average) ** .5 *
                 np.exp((-1 / 8) * (delta @ np.linalg.matrix_power(average, -1) @ delta.T)))


def _gradient(mu_model, cov_model, data):
    # Upstream grad_x_hellinger_dist, including its population-denominator terms.
    n = len(data)
    mu = np.mean(data, axis=0)
    cov = (np.diag(np.cov(data.T)) + 1e-3) * np.eye(data.shape[1])
    numerator = linalg.det(cov_model) ** .25 * linalg.det(cov) ** .25
    denominator = linalg.det((cov_model + cov) / 2) ** .5
    comp1 = numerator / denominator
    comp2 = float(np.exp((-1 / 8) * (mu_model - mu) @
                         np.linalg.matrix_power((cov_model + cov) / 2, -1) @ (mu_model - mu).T))
    grads = np.zeros(data.shape)
    for dim in range(data.shape[1]):
        x = data[:, dim]
        d1 = -(np.prod(np.delete(np.diag(cov), dim)) * ((x - mu[dim]) / n) *
               np.prod(np.diag(cov_model)) ** .25 * .5 * np.prod(np.diag(cov)) ** (-.75) *
               denominator - .5 * (numerator * ((x - mu[dim]) / n) *
               np.prod(np.delete(np.diag((cov + cov_model) / 2), dim))) / denominator) / denominator ** 2
        d2 = .5 * ((mu_model[dim] - mu[dim]) * (cov_model[dim, dim] + cov[dim, dim]) -
                   (mu_model[dim] - mu[dim]) ** 2 * (x - mu[dim])) / (n * (cov_model[dim, dim] + cov[dim, dim]) ** 2) * comp2
        grads[:, dim] = d1 * comp2 - comp1 * d2
    return grads


def _likelihood_gradient(data, model):
    # Equivalent to upstream gradient_functions.pyx; no native build is needed.
    emission = np.exp(model._compute_log_likelihood(data))
    n, states = emission.shape
    alpha = np.zeros((n, states))
    alpha[0] = model.startprob_ * emission[0]
    for t in range(1, n):
        alpha[t] = (alpha[t - 1] @ model.transmat_) * emission[t]
    gradients = np.zeros_like(data)
    for t0 in range(n):
        for d in range(data.shape[1]):
            b = emission.copy()
            a = alpha.copy()
            b[t0] *= (data[t0, d] - model.means_[:, d]) / (model.covars_[:, d, d] + 1e-5)
            for t in range(t0, n):
                a[t] = model.startprob_ * b[t] if t == 0 else (a[t - 1] @ model.transmat_) * b[t]
            gradients[t0, d] = a[-1].sum()
    return gradients


class Adversarial_HMM_augmentation(BaseMethod):
    def __init__(self, params):
        self.pca_components = int(params.get('pca_components', 4))
        self.w = int(params.get('w', 100))
        self.eps = float(params.get('eps', .05))
        self.it_aug = int(params.get('it_aug', 3))
        self.max_states = int(params.get('max_states', 20))
        self.adv_method = params.get('adv_method', 'H')
        self.train_size = params.get('train_size')
        self.n_iter = int(params.get('hmm_n_iter', 100))
        self.random_state = int(params.get('hmm_random_state', 0))
        self.covariance_type = params.get('hmm_covariance_type', 'diag')
        self.model = self.scaler = self.pca = self._scores = None
        if self.w < 2 or self.eps <= 0 or self.it_aug < 0 or self.max_states <= 2:
            raise ValueError('w must be at least 2, eps positive, it_aug nonnegative and max_states greater than 2')
        if self.adv_method not in ('H', 'L') or self.covariance_type != 'diag':
            raise ValueError('Expected H or L augmentation and diagonal covariance')

    def _matrix(self, data):
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError('HHAD requires a finite multivariate (time, features) matrix')
        if len(data) < self.w:
            raise ValueError('Series is shorter than the window size')
        return data

    def _model(self, states):
        return hmm.GaussianHMM(n_components=states, covariance_type=self.covariance_type,
                               n_iter=self.n_iter, random_state=self.random_state)

    def _score_window(self, window):
        # GaussianHMM.decode has no progress callback; its boundary is one window.
        _, labels = self.model.decode(window)
        state = int(np.bincount(labels, minlength=self.model.n_components).argmax())
        samples = window[labels == state]
        if len(samples) < 2:
            raise ValueError('HHAD cannot estimate sample covariance for a modal state with fewer than two observations')
        mu = np.mean(samples, axis=0)
        cov = (np.diag(np.cov(samples.T)) + 1e-5) * np.eye(window.shape[1])
        score = _distance(self.model.means_[state], self.model.covars_[state], mu, cov)
        if not np.isfinite(score):
            raise ValueError('HHAD produced a non-finite window score')
        return score, labels, state, samples

    def _window_scores(self, data, step, epoch=None):
        ends = range(self.w, len(data) + 1)
        result = []
        for end in progress_iter(ends, step, unit='window', total=len(ends), epoch=epoch,
                                 epochs=self.it_aug if epoch is not None else None):
            result.append(self._score_window(data[end-self.w:end])[0])
        return np.asarray(result)

    def _adversarial_window(self, window):
        score, labels, state, samples = self._score_window(window)
        if self.adv_method == 'L':
            perturbed = window + self.eps * np.sign(_likelihood_gradient(window, self.model))
            return score, self._score_window(perturbed)[0], perturbed
        # The upstream passes the first component of the state mean to the gradient.
        signs = np.sign(_gradient(self.model.means_[state][0], self.model.covars_[state], samples))
        current_eps = self.eps / 10
        perturbed = window.copy()
        perturbed[labels == state] += current_eps * signs
        previous_score = score
        candidate_scores, candidates = [], []
        while current_eps <= self.eps:
            new_score, new_labels, new_state, _ = self._score_window(perturbed)
            previous_state = state
            candidate = perturbed.copy()
            changed = False
            while new_state != previous_state and new_score > previous_score:
                changed = True
                previous_score = new_score
                previous_window = candidate.copy()
                previous_state = new_state
                other = np.sign(_gradient(self.model.means_[new_state][0], self.model.covars_[new_state], window[new_labels == new_state]))
                window_pert = perturbed.copy()
                window_pert[new_labels == new_state] += current_eps * other
                sphere = window.copy()
                sphere[new_labels == new_state] += current_eps * other
                positive, negative = sphere > 0, sphere < 0
                candidate[positive] = np.minimum(window_pert[positive], sphere[positive])
                candidate[negative] = np.maximum(window_pert[negative], sphere[negative])
                new_score, new_labels, new_state, _ = self._score_window(candidate)
            if changed and previous_score > new_score:
                new_score, candidate = previous_score, previous_window
            candidates.append(candidate)
            perturbed[labels == state] = window[labels == state] + current_eps * signs
            current_eps += self.eps / 10
            candidate_scores.append(new_score)
        index = int(np.argmax(candidate_scores))
        if candidate_scores[index] < score:
            return score, score, window
        return score, candidate_scores[index], candidates[index]

    def train_valid_phase(self, tsTrain):
        data = self._matrix(tsTrain.train)
        size = len(data) if self.train_size is None else int(self.train_size)
        if size < self.w or size > len(data):
            raise ValueError('train_size must be between the window size and the training length')
        np.random.seed(0)
        start = 0 if size == len(data) else np.random.randint(0, len(data) - size)
        data = data[start:start + size].copy()
        self.scaler = self.pca = None
        if self.pca_components > 0:
            if self.pca_components < 2 or self.pca_components > min(data.shape):
                raise ValueError('pca_components must be at least 2 and feasible for the training matrix')
            self.scaler, self.pca = StandardScaler(), PCA(n_components=self.pca_components)
            np.random.seed(0)
            data = self.scaler.fit_transform(data)
            np.random.seed(0)
            data = self.pca.fit_transform(data)
        candidates = range(2, self.max_states)
        bics = []
        for states in progress_iter(candidates, 'BIC model selection', unit='candidate', total=len(candidates)):
            try:
                np.random.seed(0)
                # GaussianHMM.fit and decode have no progress callback; one candidate is their boundary.
                model = self._model(states).fit(data)
                likelihood, _ = model.decode(data)
                bics.append(-2 * likelihood + (states ** 2 + 2 * data.shape[1] * states - 1) * np.log(len(data)))
            except (ValueError, np.linalg.LinAlgError):
                bics.append(np.inf)
        if not np.isfinite(bics).any():
            raise ValueError('All HMM candidates failed during BIC model selection')
        self.model = self._model(int(np.argmin(bics)) + 2)
        report_progress('selected HMM fit', unit='fit', completed=0, total=1)
        np.random.seed(0)
        self.model.fit(data)
        report_progress('selected HMM fit', unit='fit', completed=1, total=1)
        threshold = np.max(self._window_scores(data, 'initial threshold scoring')) + self.eps / 10
        augmented, lengths = data.copy(), [len(data)]
        for epoch in range(1, self.it_aug + 1):
            windows, clean_scores, adversarial_scores = [], [], []
            ends = range(self.w, len(data) + 1)
            for end in progress_iter(ends, 'adversarial window generation', unit='window', total=len(ends), epoch=epoch, epochs=self.it_aug):
                clean, adversarial, window = self._adversarial_window(data[end-self.w:end].copy())
                clean_scores.append(clean)
                adversarial_scores.append(adversarial)
                windows.append(window)
            selected = np.flatnonzero((np.asarray(adversarial_scores) >= threshold) & (np.asarray(clean_scores) < threshold))
            if len(selected) == 0:
                break
            augmented = np.concatenate([augmented] + [windows[i] for i in selected])
            lengths.extend([self.w] * len(selected))
            report_progress('augmented HMM fit', unit='fit', completed=0, total=1, epoch=epoch, epochs=self.it_aug)
            np.random.seed(0)
            self.model.fit(augmented, lengths)
            report_progress('augmented HMM fit', unit='fit', completed=1, total=1, epoch=epoch, epochs=self.it_aug)
            threshold = max(threshold, np.max(self._window_scores(data, 'threshold rescoring', epoch)) + self.eps / 10)
        self.threshold = threshold
        self._scores = None

    def test_phase(self, tsData):
        if self.model is None:
            raise RuntimeError('Train the HMM before scoring')
        data = self._matrix(tsData.test)
        if self.pca is not None:
            data = self.pca.transform(self.scaler.transform(data))
        if data.shape[1] != self.model.means_.shape[1]:
            raise ValueError('Training and test feature dimensions differ')
        self._scores = self._window_scores(data, 'test window scoring')

    def anomaly_score(self):
        if self._scores is None:
            raise RuntimeError('Score the test series first')
        return self._scores
