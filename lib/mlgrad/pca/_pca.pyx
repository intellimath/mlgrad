# coding: utf-8

# The MIT License (MIT)
#
# Copyright (c) <2015-2025> <Shibzukhov Zaur, szport at gmail dot com>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import numpy as np

from libc.math cimport isnan, fma, sqrt, fabs, pow
cimport mlgrad.inventory as inventory
from mlgrad.avragg cimport Average

from cython.parallel cimport parallel, prange

include "_pca_utils.pyx"


cpdef _find_pc(double[:,::1] S, double[::1] a0 = None,
               Py_ssize_t n_iter=1000, double tol=1.0e-4, bint verbose=0):

    cdef Py_ssize_t i, max_i, j, n = S.shape[0]
    cdef Py_ssize_t K = 0
    cdef double[::1] a
    cdef double *aa
    cdef double[::1] S_a = inventory.empty_array(n)
    cdef double *SS_a = &S_a[0]
    cdef double *SS = &S[0,0]
    cdef double na, s, v, max_val
    cdef double L, L_prev

    arr = inventory.empty_array(n)
    if a0 is None:
        arr[:] = np.random.random(n)
    else:
        arr[:] = a0
    a = arr
    aa = &a[0]

    _normalize2(aa, n)

    _matdot(SS_a, SS, aa, n, n)

    L = _dot(SS_a, aa, n)

    for K in range(n_iter):
        L_prev = L

        _matdot(SS_a, SS, aa, n, n)

        for i in range(n):
            aa[i] = SS_a[i]

        _normalize2(aa, n)

        L = _dot(SS_a, aa, n)

        if fabs(L - L_prev) / fabs(L) < tol:
            break

    K += 1

    _flip_vector(aa, n)

    if verbose:
        print("K:", K, "L:", L)

    return arr, L

cpdef _find_pc_all(double[:,::1] S, Py_ssize_t m=-1,
                  Py_ssize_t n_iter=100, double tol=1.0e-4, bint verbose=0):

    cdef Py_ssize_t i, j, n = S.shape[0]
    cdef object As = inventory.empty_array2(m, n)
    cdef object Ls = inventory.empty_array(m)
    cdef double[:,::1] AA = As
    cdef double[::1] LL = Ls
    cdef double[::1] a
    cdef double v, L_j

    if m <= 0:
        m = n

    for j in range(m):
        a, L_j = _find_pc(S, a0=None, n_iter=n_iter, tol=tol, verbose=verbose)

        LL[j] = L_j
        inventory._move(&AA[j,0], &a[0], n)

        for i in range(n):
            v = a[i]
            S[i,i] -= L_j * v * v
        for i in range(n-1):
            for j in range(i+1,n):
                v = L_j * a[i] * a[j]
                S[i,j] -= v
                S[j,i] -= v

    return As, Ls


cpdef _find_robust_pc(double[:,::1] X, Average wma,
                      Py_ssize_t n_iter=100, double tol=1.0e-4,
                      bint verbose=0, list qvals=None):

    cdef Py_ssize_t i, j, k, N = X.shape[0], n = X.shape[1]
    cdef Py_ssize_t K = 0
    cdef double[::1] a, a_min
    cdef double s, v
    cdef double L, L_prev

    cdef double[::1] X2 = inventory.empty_array(N)
    cdef double[::1] U  = inventory.empty_array(N)
    cdef double[::1] Z  = inventory.empty_array(N)
    cdef double[::1] W  = inventory.empty_array(N)
    cdef double[::1] WK  = inventory.empty_array(N)

    cdef double pval, pval_min, pval_min_prev, pval_prev
    cdef bint to_finish = 0
    cdef double Q
    cdef int count = 0

    a = np.random.random(n)
    _normalize2(&a[0], n)
    a_min = a.copy()

    # for k in range(N):
    #     X2[k] = _dot(&X[k,0], &X[k,0], n)

    _matdot(&U[0], &X[0,0], &a[0], N, n)
    for k in range(N):
        v = U[k]
        Z[k] = - v * v

    pval = pval_min = wma._evaluate(Z)
    wma._gradient(Z, W)

    pval_min_prev = pval_min * 10
    Q = 1 + fabs(pval_min)

    if qvals is not None:
        qvals.append(pval)

    to_finish = False
    for K in range(n_iter):
        pval_prev = pval

        for k in range(N):
            WK[k] = W[k] * U[k]

        for i in range(n):
            s = 0
            for k in range(N):
                s += WK[k] * X[k,i]
            a[i] = s
        inventory._normalize2(a)

        _matdot(&U[0], &X[0,0], &a[0], N, n)

        for k in range(N):
            v = U[k]
            Z[k] = - v * v

        pval = wma._evaluate(Z)
        wma._gradient(Z, W)

        if qvals is not None:
            qvals.append(pval)

        if fabs(pval - pval_prev) / Q < tol:
            to_finish = True
        if fabs(pval - pval_min) / Q < tol:
            to_finish = True
        elif fabs(pval_min - pval_min_prev) / Q < tol:
            if count >= 3:
                to_finish = True
            else:
                count += 1

        if pval < pval_min:
            pval_min_prev = pval_min
            pval_min = pval
            a_min = a.copy()
            # L_min = L
            Q = 1 + fabs(pval_min)
            count = 0
        elif pval < pval_min_prev:
            pval_min_prev = pval

        if to_finish:
            break

    _flip_vector(&a_min[0], n)

    ra_min = np.asarray(a_min)

    _matdot(&U[0], &X[0,0], &a_min[0], N, n)
    L = _dot(&U[0], &U[0], N)

    if verbose:
        print("K:", K, "L:", L)

    return ra_min, L

cpdef _find_pc_l2_lq(double[:,::1] S, double q, double[::1] a0=None,
                    Py_ssize_t n_iter=100, double tol=1.0e-4, double eps=0, bint verbose=0):
    cdef Py_ssize_t i, j, n = S.shape[0]
    cdef double[::1] a
    cdef double[::1] S_a = inventory.empty_array(n)
    cdef double *SS_a = &S_a[0]
    cdef double *SS = &S[0,0]
    cdef double *aa
    cdef double v, L, L_prev
    # cdef bint flag

    arr = inventory.empty_array(n)
    if a0 is None:
        arr[:] = np.random.random(n)
    else:
        arr[:] = a0
    a = arr
    aa = &a[0]

    _normalize_q(aa, n, q)
    _matdot(SS_a, SS, aa, n, n)
    L = _dot(SS_a, aa, n)

    for K in range(n_iter):
        L_prev = L

        for i in range(n):
            v = aa[i]
            if v < 0:
                v = -v
            aa[i] = SS_a[i] * pow(v, 2-q)

        _normalize_q(aa, n, q)

        if eps != 0:
            flag = 0
            for i in range(n):
                v = aa[i]
                if v < 0:
                    v = -v
                if 0 < v < eps:
                    aa[i] = 0
                    flag = 1

            if flag:
                pn = inventory._power_norm(aa, n, q)
                if pn != 0:
                    for i in range(n):
                        aa[i] /= pn

        _matdot(SS_a, SS, aa, n, n)
        L = _dot(SS_a, aa, n)

        if fabs(L_prev - L) / (1 + fabs(L)) < tol:
            break

    _flip_vector2(aa, n)

    _normalize2(aa, n)
    _matdot(SS_a, SS, aa, n, n)
    L = _dot(SS_a, aa, n)

    K += 1
    if verbose:
        print(f"K: {K} L: {L}")

    return arr, L

def find_pc_l1_l2(double[:,::1] X, double[::1] a0=None, Py_ssize_t n_iter=100, double tol=1.0e-6, verbose=0):
    cdef Py_ssize_t i, j, K = 0
    cdef Py_ssize_t N = X.shape[0], n = X.shape[1]
    cdef double[::1] Xa = inventory.empty_array(N)
    cdef double[::1] sign_Xa = inventory.empty_array(N)
    cdef double[::1] Sa = inventory.empty_array(n)
    cdef double[::1] a, a_max
    cdef double s, v, L, L_prev, dL = 0
    cdef double L_max

    arr = inventory.empty_array(n)
    if a0 is None:
        arr[:] = np.random.random(n)
    else:
        arr[:] = a0
    a = arr
    a_max = arr_max = arr.copy()

    _normalize2(&a[0], n)

    _matdot(&Xa[0], &X[0,0], &a[0], N, n)
    _sign(&sign_Xa[0], &Xa[0], N)

    for i in range(n):
        s = 0
        for j in range(N):
            s += sign_Xa[j] * X[j,i]
        Sa[i] = s

    L = _dot(&Sa[0], &a[0], n)
    L_max = L

    for K in range(n_iter):
        L_prev = L

        for i in range(n):
            a[i] = Sa[i]
        _normalize2(&a[0], n)

        _matdot(&Xa[0], &X[0,0], &a[0], N, n)
        _sign(&sign_Xa[0], &Xa[0], N)

        for i in range(n):
            s = 0
            for j in range(N):
                s += sign_Xa[j] * X[j,i]
            Sa[i] = s
    
        L = _dot(&Sa[0], &a[0], n)

        if L > L_max:
            L_max = L
            for i in range(n):
                a_max[i] = a[i]

        dL = fabs(L_prev - L) / (1 + fabs(L))
        if dL < tol:
            break

    _flip_vector(&a_max[0], n)

    K += 1
    if verbose:
        print(f"K: {K} L: {L_max} dL: {dL}")

    return arr_max, L_max

def find_pc_softl1_l2(double[:,::1] X, double[::1] a0=None, double eps=1.0e-3, Py_ssize_t n_iter=100, double tol=1.0e-6, verbose=0):
    cdef Py_ssize_t i, j, K = 0
    cdef Py_ssize_t N = X.shape[0], n = X.shape[1]
    cdef double[::1] Xa = inventory.empty_array(N)
    cdef double[::1] softsign_Xa = inventory.empty_array(N)
    cdef double[::1] Sa = inventory.empty_array(n)
    cdef double[::1] a, a_max
    cdef double s, v, L, L_prev, dL = 0
    cdef double L_max

    arr = inventory.empty_array(n)
    if a0 is None:
        arr[:] = np.random.random(n)
    else:
        arr[:] = a0
    a = arr
    a_max = arr_max = arr.copy()

    _normalize2(&a[0], n)

    _matdot(&Xa[0], &X[0,0], &a[0], N, n)
    _soft_sign(&softsign_Xa[0], &Xa[0], N, eps)

    for i in range(n):
        s = 0
        for j in range(N):
            s += softsign_Xa[j] * X[j,i]
        Sa[i] = s

    L = _dot(&Sa[0], &a[0], n)
    L_max = L

    for K in range(n_iter):
        L_prev = L

        for i in range(n):
            a[i] = Sa[i]
        _normalize2(&a[0], n)

        _matdot(&Xa[0], &X[0,0], &a[0], N, n)
        _soft_sign(&softsign_Xa[0], &Xa[0], N, eps)

        for i in range(n):
            s = 0
            for j in range(N):
                s += softsign_Xa[j] * X[j,i]
            Sa[i] = s
    
        L = _dot(&Sa[0], &a[0], n)

        if L > L_max:
            L_max = L
            for i in range(n):
                a_max[i] = a[i]

        dL = fabs(L_prev - L) / (1 + fabs(L))
        if dL < tol:
            break

    _flip_vector(&a_max[0], n)

    K += 1
    if verbose:
        print(f"K: {K} L: {L_max} dL: {dL}")

    return arr_max, L_max

def find_pc_fn_l2(double[:,::1] X, Func func, double[::1] a0=None, Py_ssize_t n_iter=100, double tol=1.0e-6, verbose=0):
    cdef Py_ssize_t i, j, K = 0
    cdef Py_ssize_t N = X.shape[0], n = X.shape[1]
    cdef double[::1] Xa = inventory.empty_array(N)
    cdef double[::1] func_Xa = inventory.empty_array(N)
    cdef double[::1] Sa = inventory.empty_array(n)
    cdef double[::1] a, a_max
    cdef double s, v, L, L_prev, dL = 0
    cdef double L_max

    arr = inventory.empty_array(n)
    if a0 is None:
        arr[:] = np.random.random(n)
    else:
        arr[:] = a0
    a = arr
    a_max = arr_max = arr.copy()

    _normalize2(&a[0], n)

    _matdot(&Xa[0], &X[0,0], &a[0], N, n)
    _func_derivative(&func_Xa[0], &Xa[0], N, func)

    for i in range(n):
        s = 0
        for j in range(N):
            s += func_Xa[j] * X[j,i]
        Sa[i] = s

    L = _dot(&Sa[0], &a[0], n)
    L_max = L

    for K in range(n_iter):
        L_prev = L

        for i in range(n):
            a[i] = Sa[i]
        _normalize2(&a[0], n)

        _matdot(&Xa[0], &X[0,0], &a[0], N, n)
        _func_derivative(&func_Xa[0], &Xa[0], N, func)

        for i in range(n):
            s = 0
            for j in range(N):
                s += func_Xa[j] * X[j,i]
            Sa[i] = s

        L = _dot(&Sa[0], &a[0], n)

        if L > L_max:
            L_max = L
            for i in range(n):
                a_max[i] = a[i]

        dL = fabs(L_prev - L) / (1 + fabs(L))
        if dL < tol:
            break

    _flip_vector2(&a_max[0], n)

    K += 1
    if verbose:
        print(f"K: {K} L: {L_max} dL: {dL}")

    return arr_max, L_max

def find_loc_fn_l2(double[:,::1] X, Func func, double[::1] a, double[::1] c0=None, *, 
                   Py_ssize_t n_iter=100, double tol=1.0e-6, verbose=0):
    cdef Py_ssize_t i, j, K = 0
    cdef Py_ssize_t N = X.shape[0], n = X.shape[1]
    cdef double[::1] Xa = inventory.empty_array(N)
    cdef double[::1] Xa_c = inventory.empty_array(N)
    cdef double[::1] V = inventory.empty_array(N)
    cdef double[::1] Sa = inventory.empty_array(n)
    cdef double[::1] carr, carr_max
    cdef double s, v, L, L_prev, dL = 0
    cdef double cc, cc_max, SV

    carr = c = inventory.empty_array(n)
    if c0 is None:
        carr[:] = np.random.random(n)
    else:
        carr[:] = c0
    carr_max = carr.copy()

    cc = _dot(&carr[0], &a[0], n)

    _matdot(&Xa[0], &X[0,0], &a[0], N, n)

    for i in range(n):
        Xa_c[i] = Xa[i] - cc
    SV = _func_derivative_div(&V[0], &Xa_c[0], N, func)

    for i in range(n):
        s = 0
        for j in range(N):
            s += V[j] * X[j,i]
        carr[i] = s / SV

    for K in range(n_iter):
        cc_prev = cc

        for i in range(n):
            Xa_c[i] = Xa[i] - cc
        SV = _func_derivative_div(&V[0], &Xa_c[0], N, func)

        for i in range(n):
            s = 0
            for j in range(N):
                s += V[j] * X[j,i]
            carr[i] = s / SV

        cc = _dot(&carr[0], &a[0], n)

        dL = fabs(cc_prev - cc) / (1 + fabs(cc))
        if dL < tol:
            break

    K += 1
    if verbose:
        print(f"K: {K} dL: {dL}")

    return c
