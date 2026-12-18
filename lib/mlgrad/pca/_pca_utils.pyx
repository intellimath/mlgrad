

cdef double _S_norm(double[:,::1] S, double[::1] a) noexcept nogil:
    cdef Py_ssize_t i, j, k, n = S.shape[0]
    cdef double a_i, s
    cdef double *S_i
    cdef double *aa = &a[0]

    s = 0
    for i in range(n):
        a_i = aa[i]
        S_i = &S[i,0]
        for j in range(n):
            s += a_i * S_i[j] * aa[j]
    return s

cdef double _norm2(double *a, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v1, v2, v3, v4, s

    s = 0
    i = 0
    while i + 4 < n:
        v1 = a[0]
        v2 = a[1]
        v3 = a[2]
        v4 = a[3]
        s += v1*v1 + v2*v2 + v3*v3 + v4*v4
        i += 4
        a += 4

    while i < n:
        v1 = a[0]
        s += v1*v1
        a += 1
        i += 1

    s = sqrt(s)
    return s

cdef void _scale(double *a, Py_ssize_t n, double s) noexcept nogil:
    cdef Py_ssize_t i

    i = 0
    while i + 4 < n:
        a[0] *= s
        a[1] *= s
        a[2] *= s
        a[3] *= s
        i += 4
        a += 4

    while i < n:
        a[0] *= s
        a += 1
        i += 1

cdef void _normalize2(double *a, Py_ssize_t n) noexcept nogil:
    cdef double s = _norm2(a, n)
    _scale(a, n, 1.0/s)

cdef double _dot(double *a, double *b, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double s

    i = 0
    s = 0
    while i + 4 < n:
        s += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
        a += 4
        b += 4
        i += 4

    while i < n:
        s += a[0] * b[0]
        a += 1
        b += 1
        i += 1

    return s

cdef void _matdot(double *C, double *A, double *b, Py_ssize_t N, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double *A_i
    cdef double s, v

    for i in range(N):
    # for i in prange(n, schedule="static", nogil=True):
        A_i = A + i*n
        C[i] = _dot(A_i, b, n)

cdef void _flip_vector(double *aa, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i, max_i
    cdef double v, max_val

    max_val = 0
    max_i = 0
    for i in range(n):
        v = aa[i]
        if v < 0:
            v = -v
        if v > max_val:
            max_val = v
            max_i = i

    if aa[max_i] < 0:
        for i in range(n):
            aa[i] = -aa[i]

cdef void _flip_vector2(double *aa, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v, sval1 = 0, sval2 = 0

    for i in range(n):
        v = aa[i]
        if v < 0:
            sval1 += fabs(v)
        elif v > 0:
            sval2 += v

    if sval1 > sval2:
        for i in range(n):
            aa[i] = -aa[i]

cdef double _power_norm(double *x, Py_ssize_t n, double q) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v, s

    s = 0
    for i in range(n):
        v = x[i]
        if v < 0:
            v = -v
        s += pow(v, q)
    s = pow(s, 1.0 / q)
    return s

cdef void _normalize_q(double *a, Py_ssize_t n, double q) noexcept nogil:
    cdef Py_ssize_t i
    cdef double s

    s = _power_norm(a, n, q)
    _scale(a, n, 1.0/s)
    # for i in range(n):
    #     a[i] /= s

cdef void _sign(double *a, double *b, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v
    
    for i in range(n):
        v = b[i]
        if v > 0:
            a[i] = 1
        elif v < 0:
            a[i] = -1
        else:
            a[i] = 0

cdef void _soft_sign(double *a, double *b, Py_ssize_t n, double eps) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v, eps2 = eps*eps
    
    for i in range(n):
        v = b[i]
        a[i] = v / sqrt(eps2 + v*v)

cdef void _func_derivative(double *a, double *b, Py_ssize_t n, Func func) noexcept nogil:
    cdef Py_ssize_t i
    
    for i in range(n):
        a[i] = func._derivative(b[i])

cdef double _func_derivative_div(double *a, double *b, Py_ssize_t n, Func func) noexcept nogil:
    cdef Py_ssize_t i
    cdef double v, S = 0
    
    for i in range(n):
        a[i] = v = func._derivative_div(b[i])
        S += v

    return S
