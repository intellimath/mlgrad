
cdef class MultiClassLoss:

    cdef double _evaluate(self, double[::1] scores, int y) noexcept nogil:
        return 0

    cdef void _gradient(self, double[::1] scores, int y, double[::1] grad) noexcept nogil:
        pass

    def evaluate(self, double[:,::1] scores, int[::1] y):
        cdef Py_ssize_t k, N = scores.shape[0]
        cdef double[::1] LL

        L = inventory.empty_array(y.shape[0])
        LL = L
        for k in range(N):
            LL[k] = self._evaluate(scores[k], y[k])
        return L

    def gradient(self, double[:,::1] scores, int[::1] y):
        cdef Py_ssize_t k, N = scores.shape[0], n = scores.shape[1]
        cdef double[:,::1] GG

        G = inventory.empty_array2(N, n)
        GG = G
        for k in range(N):
            self._gradient(scores[k], y[k], GG[k])
        return G

cdef class MultiClassMarginLoss(MultiClassLoss):
    #
    def __init__(self, double delta=1.0):
        self.delta = delta
    #
    cdef double _evaluate(self, double[::1] scores, int y) noexcept nogil:
        cdef Py_ssize_t c = scores.shape[0]
        cdef Py_ssize_t j
        cdef double best = double_min
        cdef double margin

        # if c < 2:
        #     raise ValueError("scores must contain at least two classes")
        # if y < 0 or y >= c:
        #     raise ValueError("class label out of range")

        for j in range(c):
            if j != y and scores[j] > best:
                best = scores[j]

        margin = best - scores[y] + self.delta
        return margin if margin > 0 else 0
    #
    cdef void _gradient(self, double[::1] scores, int y, double[::1] grad) noexcept nogil:
        cdef Py_ssize_t c = scores.shape[0]
        cdef Py_ssize_t j
        cdef double best = double_min
        cdef double margin
        cdef int ties

        for j in range(c):
            grad[j] = 0.0

        for j in range(c):
            if j != y and scores[j] > best:
                best = scores[j]

        margin = best - scores[y] + self.delta
        if margin > 0:
            ties = 0
            for j in range(c):
                if j != y and scores[j] == best:
                    ties += 1

            grad[y] = -1.0
            for j in range(c):
                if j != y and scores[j] == best:
                    grad[j] = 1.0 / ties

cdef class MultiClassSoftMarginLoss(MultiClassLoss):
    #
    def __init__(self, double delta=1.0, double T=1.0):
        if T <= 0:
            raise ValueError("temperature must be positive")
        self.delta = delta
        self.T = T
    #
    cdef double _evaluate(self, double[::1] scores, int y) noexcept nogil:
        cdef Py_ssize_t c = scores.shape[0]
        cdef Py_ssize_t j
        cdef double best = double_min
        cdef double z, u

        for j in range(c):
            if j != y and scores[j] > best:
                best = scores[j]

        z = best - scores[y] + self.delta
        u = z / self.T

        # temperature * softplus(z / T), evaluated stably
        if u > 0.0:
            return self.T * (u + log1p(exp(-u)))
        else:
            return self.T * log1p(exp(u))
    #
    cdef void _gradient(self, double[::1] scores, int y, double[::1] grad) noexcept nogil:
        cdef Py_ssize_t c = scores.shape[0]
        cdef Py_ssize_t k
        cdef double best = double_min
        cdef double z, u, v, factor
        cdef int ties

        for j in range(c):
            grad[j] = 0.0

        for j in range(c):
            if j != y and scores[j] > best:
                best = scores[j]

        z = best - scores[y] + self.delta
        u = z / self.T

        # Derivative of temperature * softplus(z / T): sigmoid(u)
        if u >= 0.0:
            factor = 1.0 / log1p(exp(-u))
        else:
            v = exp(u)
            factor = v / (1.0 + v)

        ties = 0
        for j in range(c):
            if j != y and scores[j] == best:
                ties += 1

        grad[y] = -factor
        for j in range(c):
            if j != y and scores[j] == best:
                grad[j] = factor / ties
