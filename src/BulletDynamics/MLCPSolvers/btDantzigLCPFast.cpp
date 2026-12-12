/*************************************************************************
*                                                                       *
* Open Dynamics Engine, Copyright (C) 2001,2002 Russell L. Smith.       *
* All rights reserved.  Email: russ@q12.org   Web: www.q12.org          *
*                                                                       *
* This library is free software; you can redistribute it and/or         *
* modify it under the terms of EITHER:                                  *
*   (1) The GNU Lesser General Public License as published by the Free  *
*       Software Foundation; either version 2.1 of the License, or (at  *
*       your option) any later version. The text of the GNU Lesser      *
*       General Public License is included with this library in the     *
*       file LICENSE.TXT.                                               *
*   (2) The BSD-style license that is included with this library in     *
*       the file LICENSE-BSD.TXT.                                       *
*                                                                       *
* This library is distributed in the hope that it will be useful,       *
* but WITHOUT ANY WARRANTY; without even the implied warranty of        *
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the files    *
* LICENSE.TXT and LICENSE-BSD.TXT for more details.                     *
*                                                                       *
*************************************************************************/

/*
Fast path of the Dantzig LCP solver. This is an altered version of btDantzigLCP.cpp (see that file for a
description of the algorithm). It is derived from fastlcp.cpp and lcpkernels.h of the FastPhysics mod:

  Copyright (c) 2026 drakeich
  zlib licence: This software is provided 'as-is', without any express or implied warranty. In no event will the
  authors be held liable for any damages arising from the use of this software. Permission is granted to anyone to
  use this software for any purpose, including commercial applications, and to alter it and redistribute it freely,
  subject to the following restrictions: 1. The origin of this software must not be misrepresented; you must not
  claim that you wrote the original software. If you use this software in a product, an acknowledgment in the
  product documentation would be appreciated but is not required. 2. Altered source versions must be plainly
  marked as such, and must not be misrepresented as being the original software. 3. This notice may not be removed
  or altered from any source distribution.

Differences from btDantzigLCP.cpp:
- the triangular solves, the LDL^T factorisation and the large dot products use AVX + FMA3 kernels (the dot
  products accumulate in double);
- warm start: rows that the caller guesses to end strictly inside their bounds join the initial factorised block
  together with the unbounded rows. Guessed rows that end on or outside a bound are evicted again before the main
  loop (repairInitialBlock), so the result is a solution of the same LCP;
- pN_equals_ANC_times_qC skips rows with lo == hi == 0 (their delta_w is never read).
- a singular factorisation met while removing a row from it (a zero entry in d, or alphanew == 0 in the update)
  makes the solve return false, where btLDLTRemove/btLDLTAddTL only assert and go on with non-finite values.
The control flow (row order, unbounded detection, ratio tests) is otherwise the same as btDantzigLCP.cpp.

This translation unit must only use AVX and FMA3 instructions: btDantzigLCPFastSupported() checks for exactly these.
*/

#include "btDantzigLCPFast.h"

#if BT_DANTZIG_FAST_LCP

#include <string.h>  //memcpy
#include <intrin.h>
#include <immintrin.h>

namespace
{
//***************************************************************************
// AVX + FMA3 kernels. L is unit lower triangular stored by rows with leading dimension `skip`,
// d[] holds the reciprocals of the diagonal D.

float hsum8(__m256 v)
{
	__m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
	lo = _mm_hadd_ps(lo, lo);
	lo = _mm_hadd_ps(lo, lo);
	return _mm_cvtss_f32(lo);
}

float dot8(const float *a, const float *b, int n)
{
	__m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
	int i = 0;
	for (; i + 16 <= n; i += 16)
	{
		s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
		s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
	}
	if (i + 8 <= n)
	{
		s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
		i += 8;
	}
	float s = hsum8(_mm256_add_ps(s0, s1));
	for (; i < n; ++i) s += a[i] * b[i];
	return s;
}

// Dot product with double accumulation (pivots, Schur complements and w, where cancellation hurts).
// Replaces btLargeDot on the fast path.
float dot8d(const float *a, const float *b, int n)
{
	__m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m256 av = _mm256_loadu_ps(a + i), bv = _mm256_loadu_ps(b + i);
		s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(av)), _mm256_cvtps_pd(_mm256_castps256_ps128(bv)), s0);
		s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(av, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(bv, 1)), s1);
	}
	s0 = _mm256_add_pd(s0, s1);
	__m128d lo = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
	double r = _mm_cvtsd_f64(lo) + _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
	for (; i < n; ++i) r += (double)a[i] * (double)b[i];
	return (float)r;
}

// y[0..n) += a * x[0..n)
void axpy8(float *y, const float *x, float a, int n)
{
	__m256 av = _mm256_set1_ps(a);
	int i = 0;
	for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
	for (; i < n; ++i) y[i] += a * x[i];
}

// Solve L X = B in place (unit lower triangular L, rows contiguous).
void kSolveL1(const float *L, float *B, int n, int skip)
{
	for (int i = 1; i < n; ++i) B[i] -= dot8(L + (size_t)i * skip, B, i);
}

// Solve L^T X = B in place: rows bottom-up, each row of L is an axpy on the entries above it.
void kSolveL1T(const float *L, float *B, int n, int skip)
{
	for (int i = n - 1; i > 0; --i)
	{
		float xi = B[i];
		if (xi != 0.0f) axpy8(B, L + (size_t)i * skip, -xi, i);
	}
}

// Four dot products sharing the right-hand vector b: s_r = a_r . b, r = 0..3.
void dot8x4(const float *a0, const float *a1, const float *a2, const float *a3, const float *b, int n,
			float &s0, float &s1, float &s2, float &s3)
{
	__m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps(), v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
	int i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m256 bv = _mm256_loadu_ps(b + i);
		v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i), bv, v0);
		v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i), bv, v1);
		v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i), bv, v2);
		v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i), bv, v3);
	}
	s0 = hsum8(v0);
	s1 = hsum8(v1);
	s2 = hsum8(v2);
	s3 = hsum8(v3);
	for (; i < n; ++i)
	{
		float bi = b[i];
		s0 += a0[i] * bi;
		s1 += a1[i] * bi;
		s2 += a2[i] * bi;
		s3 += a3[i] * bi;
	}
}

// In-place LDL^T of the lower triangle stored in A (rows contiguous, leading dimension skip): A becomes L,
// d = 1/D. Processes four rows at a time. W needs 4*n floats, Dv needs n floats (the diagonal D itself).
void kFactorLDLT4(float *A, float *d, int n, int skip, float *W, float *Dv)
{
	int i = 0;
	for (; i + 4 <= n; i += 4)
	{
		float *L[4] = {A + (size_t)i * skip, A + (size_t)(i + 1) * skip, A + (size_t)(i + 2) * skip, A + (size_t)(i + 3) * skip};
		float *Wr[4] = {W, W + n, W + 2 * (size_t)n, W + 3 * (size_t)n};
		for (int j = 0; j < i; ++j)
		{
			const float *Lj = A + (size_t)j * skip;
			float s0, s1, s2, s3;
			dot8x4(Wr[0], Wr[1], Wr[2], Wr[3], Lj, j, s0, s1, s2, s3);
			const float dj = d[j], Dj = Dv[j];
			float v;
			v = (L[0][j] - s0) * dj;
			L[0][j] = v;
			Wr[0][j] = v * Dj;
			v = (L[1][j] - s1) * dj;
			L[1][j] = v;
			Wr[1][j] = v * Dj;
			v = (L[2][j] - s2) * dj;
			L[2][j] = v;
			Wr[2][j] = v * Dj;
			v = (L[3][j] - s3) * dj;
			L[3][j] = v;
			Wr[3][j] = v * Dj;
		}
		// the 4x4 diagonal block, row by row
		for (int r = 0; r < 4; ++r)
		{
			for (int c = 0; c < r; ++c)
			{
				int j = i + c;
				float v = (L[r][j] - dot8(Wr[r], L[c], j)) * d[j];
				L[r][j] = v;
				Wr[r][j] = v * Dv[j];
			}
			int ii = i + r;
			float Di = L[r][ii] - dot8d(Wr[r], L[r], ii);
			Dv[ii] = Di;
			d[ii] = 1.0f / Di;
		}
	}
	for (; i < n; ++i)
	{
		float *Li = A + (size_t)i * skip;
		for (int j = 0; j < i; ++j)
		{
			const float *Lj = A + (size_t)j * skip;
			float v = (Li[j] - dot8(W, Lj, j)) * d[j];
			Li[j] = v;
			W[j] = v * Dv[j];
		}
		float Di = Li[i] - dot8d(W, Li, i);
		Dv[i] = Di;
		d[i] = 1.0f / Di;
	}
}

void fastVectorScale(btScalar *a, const btScalar *d, int n)
{
	btAssert(a && d && n >= 0);
	for (int i = 0; i < n; i++)
	{
		a[i] *= d[i];
	}
}

void fastSolveLDLT(const btScalar *L, const btScalar *d, btScalar *b, int n, int nskip)
{
	btAssert(L && d && b && n > 0 && nskip >= n);
	kSolveL1(L, b, n, nskip);
	fastVectorScale(b, d, n);
	kSolveL1T(L, b, n, nskip);
}

//***************************************************************************
// Row/column swaps, the LDL^T downdate and the LCP object: same as btDantzigLCP.cpp (BTROWPTRS and
// BTNUB_OPTIMIZATIONS variant), except for the kernels used and the warm start.

// swap row/column i1 with i2 in the n*n matrix A. the leading dimension of
// A is nskip. this only references and swaps the lower triangle.
// if `do_fast_row_swaps' is nonzero then rows will be swapped by exchanging
// row pointers. otherwise the data will be copied.
void fastSwapRowsAndCols(btScalar **A, int n, int i1, int i2, int nskip,
						 int do_fast_row_swaps)
{
	btAssert(A && n > 0 && i1 >= 0 && i2 >= 0 && i1 < n && i2 < n &&
			 nskip >= n && i1 < i2);
	(void)nskip;

	btScalar *A_i1 = A[i1];
	btScalar *A_i2 = A[i2];
	for (int i = i1 + 1; i < i2; ++i)
	{
		btScalar *A_i_i1 = A[i] + i1;
		A_i1[i] = *A_i_i1;
		*A_i_i1 = A_i2[i];
	}
	A_i1[i2] = A_i1[i1];
	A_i1[i1] = A_i2[i1];
	A_i2[i1] = A_i2[i2];
	// swap rows, by swapping row pointers
	if (do_fast_row_swaps)
	{
		A[i1] = A_i2;
		A[i2] = A_i1;
	}
	else
	{
		// Only swap till i2 column to match A plain storage variant.
		for (int k = 0; k <= i2; ++k)
		{
			btScalar tmp = A_i1[k];
			A_i1[k] = A_i2[k];
			A_i2[k] = tmp;
		}
	}
	// swap columns the hard way
	for (int j = i2 + 1; j < n; ++j)
	{
		btScalar *A_j = A[j];
		btScalar tmp = A_j[i1];
		A_j[i1] = A_j[i2];
		A_j[i2] = tmp;
	}
}

// swap two indexes in the n*n LCP problem. i1 must be <= i2.
void fastSwapProblem(btScalar **A, btScalar *x, btScalar *b, btScalar *w, btScalar *lo,
					 btScalar *hi, int *p, bool *state, int *findex,
					 int n, int i1, int i2, int nskip,
					 int do_fast_row_swaps)
{
	btScalar tmpr;
	int tmpi;
	bool tmpb;
	btAssert(n > 0 && i1 >= 0 && i2 >= 0 && i1 < n && i2 < n && nskip >= n && i1 <= i2);
	if (i1 == i2) return;

	fastSwapRowsAndCols(A, n, i1, i2, nskip, do_fast_row_swaps);

	tmpr = x[i1];
	x[i1] = x[i2];
	x[i2] = tmpr;

	tmpr = b[i1];
	b[i1] = b[i2];
	b[i2] = tmpr;

	tmpr = w[i1];
	w[i1] = w[i2];
	w[i2] = tmpr;

	tmpr = lo[i1];
	lo[i1] = lo[i2];
	lo[i2] = tmpr;

	tmpr = hi[i1];
	hi[i1] = hi[i2];
	hi[i2] = tmpr;

	tmpi = p[i1];
	p[i1] = p[i2];
	p[i2] = tmpi;

	tmpb = state[i1];
	state[i1] = state[i2];
	state[i2] = tmpb;

	if (findex)
	{
		tmpi = findex[i1];
		findex[i1] = findex[i2];
		findex[i2] = tmpi;
	}
}

void fastRemoveRowCol(btScalar *A, int n, int nskip, int r)
{
	btAssert(A && n > 0 && nskip >= n && r >= 0 && r < n);
	if (r >= n - 1) return;
	if (r > 0)
	{
		{
			const size_t move_size = (n - r - 1) * sizeof(btScalar);
			btScalar *Adst = A + r;
			for (int i = 0; i < r; Adst += nskip, ++i)
			{
				btScalar *Asrc = Adst + 1;
				memmove(Adst, Asrc, move_size);
			}
		}
		{
			const size_t cpy_size = r * sizeof(btScalar);
			btScalar *Adst = A + r * nskip;
			for (int i = r; i < (n - 1); ++i)
			{
				btScalar *Asrc = Adst + nskip;
				memcpy(Adst, Asrc, cpy_size);
				Adst = Asrc;
			}
		}
	}
	{
		const size_t cpy_size = (n - r - 1) * sizeof(btScalar);
		btScalar *Adst = A + r * (nskip + 1);
		for (int i = r; i < (n - 1); ++i)
		{
			btScalar *Asrc = Adst + (nskip + 1);
			memcpy(Adst, Asrc, cpy_size);
			Adst = Asrc - 1;
		}
	}
}

// Returns false when the update breaks down (alphanew == 0, where btLDLTAddTL only asserts).
bool fastLDLTAddTL(btScalar *L, btScalar *d, const btScalar *a, int n, int nskip, btAlignedObjectArray<btScalar> &scratch)
{
	btAssert(L && d && a && n > 0 && nskip >= n);

	if (n < 2) return true;
	scratch.resize(2 * nskip);
	btScalar *W1 = &scratch[0];

	btScalar *W2 = W1 + nskip;

	W1[0] = btScalar(0.0);
	W2[0] = btScalar(0.0);
	for (int j = 1; j < n; ++j)
	{
		W1[j] = W2[j] = (btScalar)(a[j] * SIMDSQRT12);
	}
	btScalar W11 = (btScalar)((btScalar(0.5) * a[0] + 1) * SIMDSQRT12);
	btScalar W21 = (btScalar)((btScalar(0.5) * a[0] - 1) * SIMDSQRT12);

	btScalar alpha1 = btScalar(1.0);
	btScalar alpha2 = btScalar(1.0);

	{
		btScalar dee = d[0];
		btScalar alphanew = alpha1 + (W11 * W11) * dee;
		if (alphanew == btScalar(0.0)) return false;
		dee /= alphanew;
		btScalar gamma1 = W11 * dee;
		dee *= alpha1;
		alpha1 = alphanew;
		alphanew = alpha2 - (W21 * W21) * dee;
		dee /= alphanew;
		//btScalar gamma2 = W21 * dee;
		alpha2 = alphanew;
		btScalar k1 = btScalar(1.0) - W21 * gamma1;
		btScalar k2 = W21 * gamma1 * W11 - W21;
		btScalar *ll = L + nskip;
		for (int p = 1; p < n; ll += nskip, ++p)
		{
			btScalar Wp = W1[p];
			btScalar ell = *ll;
			W1[p] = Wp - W11 * ell;
			W2[p] = k1 * Wp + k2 * ell;
		}
	}

	btScalar *ll = L + (nskip + 1);
	for (int j = 1; j < n; ll += nskip + 1, ++j)
	{
		btScalar k1 = W1[j];
		btScalar k2 = W2[j];

		btScalar dee = d[j];
		btScalar alphanew = alpha1 + (k1 * k1) * dee;
		if (alphanew == btScalar(0.0)) return false;
		dee /= alphanew;
		btScalar gamma1 = k1 * dee;
		dee *= alpha1;
		alpha1 = alphanew;
		alphanew = alpha2 - (k2 * k2) * dee;
		dee /= alphanew;
		btScalar gamma2 = k2 * dee;
		dee *= alpha2;
		d[j] = dee;
		alpha2 = alphanew;

		btScalar *l = ll + nskip;
		for (int p = j + 1; p < n; l += nskip, ++p)
		{
			btScalar ell = *l;
			btScalar Wp = W1[p] - k1 * ell;
			ell += gamma1 * Wp;
			W1[p] = Wp;
			Wp = W2[p] - k2 * ell;
			ell -= gamma2 * Wp;
			W2[p] = Wp;
			*l = ell;
		}
	}
	return true;
}

// element (i,j) of the symmetric matrix A, which only stores its lower triangle
inline btScalar fastGetA(btScalar *const *A, int i, int j)
{
	return (i > j) ? A[i][j] : A[j][i];
}

// Returns false when the factorisation is singular (a zero entry in d, i.e. an infinite pivot, or a breakdown of the
// update). btLDLTRemove only asserts on these; here the solve is abandoned, so that the caller can fall back.
bool fastLDLTRemove(btScalar **A, const int *p, btScalar *L, btScalar *d,
					int n1, int n2, int r, int nskip, btAlignedObjectArray<btScalar> &scratch)
{
	btAssert(A && p && L && d && n1 > 0 && n2 > 0 && r >= 0 && r < n2 &&
			 n1 >= n2 && nskip >= n1);
	(void)n1;
#ifdef BT_DEBUG
	for (int i = 0; i < n2; ++i)
		btAssert(p[i] >= 0 && p[i] < n1);
#endif

	if (r == n2 - 1)
	{
		return true;  // deleting last row/col is easy
	}
	else
	{
		scratch.resize(nskip * 2 + n2);
		btScalar *tmp = &scratch[0];
		if (r == 0)
		{
			btScalar *a = tmp + 2 * nskip;
			const int p_0 = p[0];
			for (int i = 0; i < n2; ++i)
			{
				a[i] = -fastGetA(A, p[i], p_0);
			}
			a[0] += btScalar(1.0);
			if (!fastLDLTAddTL(L, d, a, n2, nskip, scratch)) return false;
		}
		else
		{
			btScalar *t = tmp + 2 * nskip;
			{
				btScalar *Lcurr = L + r * nskip;
				for (int i = 0; i < r; ++Lcurr, ++i)
				{
					if (d[i] == btScalar(0.0)) return false;
					t[i] = *Lcurr / d[i];
				}
			}
			btScalar *a = t + r;
			{
				btScalar *Lcurr = L + r * nskip;
				const int *pp_r = p + r, p_r = *pp_r;
				const int n2_minus_r = n2 - r;
				for (int i = 0; i < n2_minus_r; Lcurr += nskip, ++i)
				{
					a[i] = dot8d(Lcurr, t, r) - fastGetA(A, pp_r[i], p_r);
				}
			}
			a[0] += btScalar(1.0);
			if (!fastLDLTAddTL(L + r * nskip + r, d + r, a, n2 - r, nskip, scratch)) return false;
		}
	}

	// snip out row/column r from L and d
	fastRemoveRowCol(L, n2, nskip, r);
	if (r < (n2 - 1)) memmove(d + r, d + r + 1, (n2 - r - 1) * sizeof(btScalar));
	return true;
}

//***************************************************************************
// LCP object: see btLCP in btDantzigLCP.cpp.
//
// Warm start: the constructor puts the truly unbounded rows first (m_nubUnb of them), then the guessed rows,
// and factorises both as the initial C block. Afterwards m_nub is reset to m_nubUnb: only the unbounded rows are
// guaranteed to stay at C[j] == j, which the BTNUB_OPTIMIZATIONS shortcuts in solve1() and
// transfer_i_from_N_to_C() rely on. repairInitialBlock() then evicts guessed rows that are not strictly inside
// their bounds.

struct btFastLCP
{
	const int m_n;
	const int m_nskip;
	int m_nub;
	int m_nubUnb;                                                           // leading rows that are truly unbounded (never leave C)
	int m_nC, m_nN;                                                         // size of each index set
	btScalar **const m_A;                                                   // A rows
	btScalar *const m_x, *const m_b, *const m_w, *const m_lo, *const m_hi;  // permuted LCP problem data
	btScalar *const m_L, *const m_d;                                        // L*D*L' factorization of set C
	btScalar *const m_Dell, *const m_ell, *const m_tmp;
	bool *const m_state;
	int *const m_findex, *const m_p, *const m_C;

	btFastLCP(int _n, int _nskip, int _nub, btScalar *_Adata, btScalar *_x, btScalar *_b, btScalar *_w,
			  btScalar *_lo, btScalar *_hi, btScalar *l, btScalar *_d,
			  btScalar *_Dell, btScalar *_ell, btScalar *_tmp,
			  bool *_state, int *_findex, int *p, int *c, btScalar **Arows,
			  btScalar *ldltWork, const unsigned char *guess);
	int searchStart() const { return m_nubUnb; }
	bool repairInitialBlock(btAlignedObjectArray<btScalar> &scratch);
	void transfer_i_to_C(int i);
	void transfer_i_to_N(int /*i*/) { m_nN++; }  // because we can assume C and N span 1:i-1
	void transfer_i_from_N_to_C(int i);
	bool transfer_i_from_C_to_N(int i, btAlignedObjectArray<btScalar> &scratch);
	int numC() const { return m_nC; }
	int numN() const { return m_nN; }
	int indexC(int i) const { return i; }
	int indexN(int i) const { return i + m_nC; }
	btScalar Aii(int i) const { return m_A[i][i]; }
	btScalar AiC_times_qC(int i, btScalar *q) const { return dot8d(m_A[i], q, m_nC); }
	btScalar AiN_times_qN(int i, btScalar *q) const { return dot8d(m_A[i] + m_nC, q + m_nC, m_nN); }
	void pN_equals_ANC_times_qC(btScalar *p, btScalar *q);
	void pN_plusequals_ANi(btScalar *p, int i, int sign = 1);
	void pC_plusequals_s_times_qC(btScalar *p, btScalar s, btScalar *q);
	void pN_plusequals_s_times_qN(btScalar *p, btScalar s, btScalar *q);
	void solve1(btScalar *a, int i, int dir = 1, int only_transfer = 0);
	void unpermute();

private:
	btFastLCP(const btFastLCP &);
	btFastLCP &operator=(const btFastLCP &);
};

btFastLCP::btFastLCP(int _n, int _nskip, int _nub, btScalar *_Adata, btScalar *_x, btScalar *_b, btScalar *_w,
					 btScalar *_lo, btScalar *_hi, btScalar *l, btScalar *_d,
					 btScalar *_Dell, btScalar *_ell, btScalar *_tmp,
					 bool *_state, int *_findex, int *p, int *c, btScalar **Arows,
					 btScalar *ldltWork, const unsigned char *guess) : m_n(_n), m_nskip(_nskip), m_nub(_nub), m_nubUnb(0), m_nC(0), m_nN(0),
																	   m_A(Arows),
																	   m_x(_x),
																	   m_b(_b),
																	   m_w(_w),
																	   m_lo(_lo),
																	   m_hi(_hi),
																	   m_L(l),
																	   m_d(_d),
																	   m_Dell(_Dell),
																	   m_ell(_ell),
																	   m_tmp(_tmp),
																	   m_state(_state),
																	   m_findex(_findex),
																	   m_p(p),
																	   m_C(c)
{
	{
		btSetZero(m_x, m_n);
	}

	{
		// make matrix row pointers
		btScalar *aptr = _Adata;
		btScalar **A = m_A;
		const int n = m_n, nskip = m_nskip;
		for (int k = 0; k < n; aptr += nskip, ++k) A[k] = aptr;
	}

	{
		int *p = m_p;
		const int n = m_n;
		for (int k = 0; k < n; ++k) p[k] = k;  // initially unpermuted
	}

	// permute the problem so that *all* the unbounded variables are at the
	// start, i.e. look for unbounded variables not included in `nub'. we can
	// potentially push up `nub' this way and get a bigger initial factorization.
	// note that when we swap rows/cols here we must not just swap row pointers,
	// as the initial factorization relies on the data being all in one chunk.
	// variables that have findex >= 0 are *not* considered to be unbounded even
	// if lo=-inf and hi=inf - this is because these limits may change during the
	// solution process.

	{
		int *findex = m_findex;
		btScalar *lo = m_lo, *hi = m_hi;
		const int n = m_n;
		for (int k = m_nub; k < n; ++k)
		{
			if (findex && findex[k] >= 0) continue;
			// constraints use +/-SIMD_INFINITY (FLT_MAX) for unbounded rows, which also matches +/-BT_INFINITY
			if (lo[k] <= -SIMD_INFINITY && hi[k] >= SIMD_INFINITY)
			{
				fastSwapProblem(m_A, m_x, m_b, m_w, lo, hi, m_p, m_state, findex, n, m_nub, k, m_nskip, 0);
				m_nub++;
			}
		}
		m_nubUnb = m_nub;

		// warm start: rows the caller expects to end up strictly inside their bounds join the initial block.
		// repairInitialBlock() removes the ones that do not, so the result stays a solution of the LCP.
		// Friction rows (bounds not known yet) and rows with lo == hi (no interior) are never guessed.
		if (guess)
		{
			for (int k = m_nub; k < n; ++k)
			{
				if (findex && findex[k] >= 0) continue;
				if (lo[k] == hi[k]) continue;
				if (guess[m_p[k]])
				{
					fastSwapProblem(m_A, m_x, m_b, m_w, lo, hi, m_p, m_state, findex, n, m_nub, k, m_nskip, 0);
					m_nub++;
				}
			}
		}
	}

	// if there are unbounded (or guessed) variables at the start, factorize A up to that
	// point and solve for x. this puts all indexes 0..nub-1 into C.
	if (m_nub > 0)
	{
		const int nub = m_nub;
		{
			btScalar *Lrow = m_L;
			const int nskip = m_nskip;
			for (int j = 0; j < nub; Lrow += nskip, ++j) memcpy(Lrow, m_A[j], (j + 1) * sizeof(btScalar));
		}
		kFactorLDLT4(m_L, m_d, nub, m_nskip, ldltWork, ldltWork + 4 * (size_t)nub);
		memcpy(m_x, m_b, nub * sizeof(btScalar));
		fastSolveLDLT(m_L, m_d, m_x, nub, m_nskip);
		btSetZero(m_w, nub);
		{
			int *C = m_C;
			for (int k = 0; k < nub; ++k) C[k] = k;
		}
		m_nC = nub;
	}

	// From here on only the truly unbounded rows are guaranteed to stay at C[j]==j (guessed rows may leave C).
	m_nub = m_nubUnb;

	// permute the indexes > nub such that all findex variables are at the end
	if (m_findex)
	{
		const int nub = m_nub;
		int *findex = m_findex;
		int num_at_end = 0;
		for (int k = m_n - 1; k >= nub; k--)
		{
			if (findex[k] >= 0)
			{
				fastSwapProblem(m_A, m_x, m_b, m_w, m_lo, m_hi, m_p, m_state, findex, m_n, k, m_n - 1 - num_at_end, m_nskip, 1);
				num_at_end++;
			}
		}
	}
}

// After the initial block factorisation: evict guessed rows whose x is not strictly inside its bounds, re-solve,
// repeat. Evicted rows become pending (the main loop drives them like any other row). N stays empty.
// Returns false when the factorisation turned out to be singular.
bool btFastLCP::repairInitialBlock(btAlignedObjectArray<btScalar> &scratch)
{
	for (;;)
	{
		int bad = -1;
		for (int k = m_nubUnb; k < m_nC; ++k)
		{
			if (!(m_x[k] > m_lo[k] && m_x[k] < m_hi[k]))
			{
				bad = k;
				break;
			}
		}
		if (bad < 0) break;
		{
			int *C = m_C;
			const int nC = m_nC;
			int last_idx = -1;
			for (int j = 0; j < nC; ++j)
			{
				if (C[j] == nC - 1) last_idx = j;
				if (C[j] == bad)
				{
					if (!fastLDLTRemove(m_A, C, m_L, m_d, m_n, nC, j, m_nskip, scratch)) return false;
					int k;
					if (last_idx == -1)
					{
						for (k = j + 1; k < nC; ++k)
						{
							if (C[k] == nC - 1)
							{
								break;
							}
						}
						btAssert(k < nC);
					}
					else
					{
						k = last_idx;
					}
					C[k] = C[j];
					if (j < (nC - 1)) memmove(C + j, C + j + 1, (nC - j - 1) * sizeof(int));
					break;
				}
			}
			fastSwapProblem(m_A, m_x, m_b, m_w, m_lo, m_hi, m_p, m_state, m_findex, m_n, bad, nC - 1, m_nskip, 1);
			m_nC = nC - 1;
			m_x[m_nC] = 0;
			m_w[m_nC] = 0;
		}
		// re-solve x_C = A_CC^-1 b_C with the updated factorisation (L factors A[C,C] in the order given by C[])
		{
			const int nC = m_nC;
			if (nC > 0)
			{
				btScalar *t = m_tmp;
				for (int j = 0; j < nC; ++j) t[j] = m_b[m_C[j]];
				fastSolveLDLT(m_L, m_d, t, nC, m_nskip);
				for (int j = 0; j < nC; ++j) m_x[m_C[j]] = t[j];
			}
		}
	}
	return true;
}

void btFastLCP::transfer_i_to_C(int i)
{
	{
		if (m_nC > 0)
		{
			// ell,Dell were computed by solve1(). note, ell = D \ L1solve (L,A(i,C))
			{
				const int nC = m_nC;
				btScalar *const Ltgt = m_L + nC * m_nskip, *ell = m_ell;
				for (int j = 0; j < nC; ++j) Ltgt[j] = ell[j];
			}
			const int nC = m_nC;
			m_d[nC] = btRecip(m_A[i][i] - dot8d(m_ell, m_Dell, nC));
		}
		else
		{
			m_d[0] = btRecip(m_A[i][i]);
		}

		fastSwapProblem(m_A, m_x, m_b, m_w, m_lo, m_hi, m_p, m_state, m_findex, m_n, m_nC, i, m_nskip, 1);

		const int nC = m_nC;
		m_C[nC] = nC;
		m_nC = nC + 1;  // nC value is outdated after this line
	}
}

void btFastLCP::transfer_i_from_N_to_C(int i)
{
	{
		if (m_nC > 0)
		{
			{
				btScalar *const aptr = m_A[i];
				btScalar *Dell = m_Dell;
				const int *C = m_C;
				// if nub>0, initial part of aptr unpermuted
				const int nub = m_nub;
				int j = 0;
				for (; j < nub; ++j) Dell[j] = aptr[j];
				const int nC = m_nC;
				for (; j < nC; ++j) Dell[j] = aptr[C[j]];
			}
			kSolveL1(m_L, m_Dell, m_nC, m_nskip);
			{
				const int nC = m_nC;
				btScalar *const Ltgt = m_L + nC * m_nskip;
				btScalar *ell = m_ell, *Dell = m_Dell, *d = m_d;
				for (int j = 0; j < nC; ++j) Ltgt[j] = ell[j] = Dell[j] * d[j];
			}
			const int nC = m_nC;
			m_d[nC] = btRecip(m_A[i][i] - dot8d(m_ell, m_Dell, nC));
		}
		else
		{
			m_d[0] = btRecip(m_A[i][i]);
		}

		fastSwapProblem(m_A, m_x, m_b, m_w, m_lo, m_hi, m_p, m_state, m_findex, m_n, m_nC, i, m_nskip, 1);

		const int nC = m_nC;
		m_C[nC] = nC;
		m_nN--;
		m_nC = nC + 1;  // nC value is outdated after this line
	}
}

// Returns false when the factorisation turned out to be singular.
bool btFastLCP::transfer_i_from_C_to_N(int i, btAlignedObjectArray<btScalar> &scratch)
{
	{
		int *C = m_C;
		// remove a row/column from the factorization, and adjust the
		// indexes (black magic!)
		int last_idx = -1;
		const int nC = m_nC;
		int j = 0;
		for (; j < nC; ++j)
		{
			if (C[j] == nC - 1)
			{
				last_idx = j;
			}
			if (C[j] == i)
			{
				if (!fastLDLTRemove(m_A, C, m_L, m_d, m_n, nC, j, m_nskip, scratch)) return false;
				int k;
				if (last_idx == -1)
				{
					for (k = j + 1; k < nC; ++k)
					{
						if (C[k] == nC - 1)
						{
							break;
						}
					}
					btAssert(k < nC);
				}
				else
				{
					k = last_idx;
				}
				C[k] = C[j];
				if (j < (nC - 1)) memmove(C + j, C + j + 1, (nC - j - 1) * sizeof(int));
				break;
			}
		}
		btAssert(j < nC);

		fastSwapProblem(m_A, m_x, m_b, m_w, m_lo, m_hi, m_p, m_state, m_findex, m_n, i, nC - 1, m_nskip, 1);

		m_nN++;
		m_nC = nC - 1;  // nC value is outdated after this line
	}
	return true;
}

void btFastLCP::pN_equals_ANC_times_qC(btScalar *p, btScalar *q)
{
	const int nC = m_nC;
	btScalar *ptgt = p + nC;
	const int nN = m_nN;
	const btScalar *lo = m_lo + nC, *hi = m_hi + nC;
	for (int i = 0; i < nN; ++i)
	{
		// rows with lo=hi=0 never change set, their delta_w is never read
		if (lo[i] == 0 && hi[i] == 0)
		{
			ptgt[i] = 0;
			continue;
		}
		ptgt[i] = dot8d(m_A[i + nC], q, nC);
	}
}

void btFastLCP::pN_plusequals_ANi(btScalar *p, int i, int sign)
{
	const int nC = m_nC;
	btScalar *aptr = m_A[i] + nC;
	btScalar *ptgt = p + nC;
	if (sign > 0)
	{
		const int nN = m_nN;
		for (int j = 0; j < nN; ++j) ptgt[j] += aptr[j];
	}
	else
	{
		const int nN = m_nN;
		for (int j = 0; j < nN; ++j) ptgt[j] -= aptr[j];
	}
}

void btFastLCP::pC_plusequals_s_times_qC(btScalar *p, btScalar s, btScalar *q)
{
	const int nC = m_nC;
	for (int i = 0; i < nC; ++i)
	{
		p[i] += s * q[i];
	}
}

void btFastLCP::pN_plusequals_s_times_qN(btScalar *p, btScalar s, btScalar *q)
{
	const int nC = m_nC;
	btScalar *ptgt = p + nC, *qsrc = q + nC;
	const int nN = m_nN;
	for (int i = 0; i < nN; ++i)
	{
		ptgt[i] += s * qsrc[i];
	}
}

void btFastLCP::solve1(btScalar *a, int i, int dir, int only_transfer)
{
	// the `Dell' and `ell' that are computed here are saved. if index i is
	// later added to the factorization then they can be reused.

	if (m_nC > 0)
	{
		{
			btScalar *Dell = m_Dell;
			int *C = m_C;
			btScalar *aptr = m_A[i];
			// if nub>0, initial part of aptr[] is guaranteed unpermuted
			const int nub = m_nub;
			int j = 0;
			for (; j < nub; ++j) Dell[j] = aptr[j];
			const int nC = m_nC;
			for (; j < nC; ++j) Dell[j] = aptr[C[j]];
		}
		kSolveL1(m_L, m_Dell, m_nC, m_nskip);
		{
			btScalar *ell = m_ell, *Dell = m_Dell, *d = m_d;
			const int nC = m_nC;
			for (int j = 0; j < nC; ++j) ell[j] = Dell[j] * d[j];
		}

		if (!only_transfer)
		{
			btScalar *tmp = m_tmp, *ell = m_ell;
			{
				const int nC = m_nC;
				for (int j = 0; j < nC; ++j) tmp[j] = ell[j];
			}
			kSolveL1T(m_L, tmp, m_nC, m_nskip);
			if (dir > 0)
			{
				int *C = m_C;
				const int nC = m_nC;
				for (int j = 0; j < nC; ++j) a[C[j]] = -tmp[j];
			}
			else
			{
				int *C = m_C;
				const int nC = m_nC;
				for (int j = 0; j < nC; ++j) a[C[j]] = tmp[j];
			}
		}
	}
}

void btFastLCP::unpermute()
{
	// now we have to un-permute x and w
	{
		memcpy(m_tmp, m_x, m_n * sizeof(btScalar));
		btScalar *x = m_x, *tmp = m_tmp;
		const int *p = m_p;
		const int n = m_n;
		for (int j = 0; j < n; ++j) x[p[j]] = tmp[j];
	}
	{
		memcpy(m_tmp, m_w, m_n * sizeof(btScalar));
		btScalar *w = m_w, *tmp = m_tmp;
		const int *p = m_p;
		const int n = m_n;
		for (int j = 0; j < n; ++j) w[p[j]] = tmp[j];
	}
}

bool detectAvxFma()
{
	int info[4];
	__cpuid(info, 0);
	if (info[0] < 1) return false;
	__cpuid(info, 1);
	const bool fma = (info[2] & (1 << 12)) != 0;
	const bool osxsave = (info[2] & (1 << 27)) != 0;
	const bool avx = (info[2] & (1 << 28)) != 0;
	if (!fma || !osxsave || !avx) return false;
	// the OS saves the XMM and YMM registers
	const unsigned long long xcr0 = _xgetbv(0);
	return (xcr0 & 6) == 6;
}

}  // namespace

bool btDantzigLCPFastSupported()
{
	static const bool supported = detectAvxFma();
	return supported;
}

//***************************************************************************
// the Dantzig LCP driver routine for the lo-hi LCP problem: see btSolveDantzigLCP in btDantzigLCP.cpp.

bool btSolveDantzigLCPFast(int n, btScalar *A, btScalar *x, btScalar *b,
						   btScalar *outer_w, int nub, btScalar *lo, btScalar *hi, int *findex,
						   btDantzigFastScratchMemory &scratchMem, const unsigned char *guess)
{
	bool error = false;

	btAssert(n > 0 && A && x && b && lo && hi && nub >= 0 && nub <= n);
	btAssert(outer_w);

#ifdef BT_DEBUG
	{
		// check restrictions on lo and hi
		for (int k = 0; k < n; ++k)
			btAssert(lo[k] <= 0 && hi[k] >= 0);
	}
#endif

	// the LDL^T workspace: sized before any pointer into it is taken
	scratchMem.m_ldltWork.resize(5 * n);

	// if all the variables are unbounded then we can just factor, solve,
	// and return
	if (nub >= n)
	{
		int nskip = (n);
		btScalar *work = &scratchMem.m_ldltWork[0];
		kFactorLDLT4(A, outer_w, n, nskip, work, work + 4 * (size_t)n);
		fastSolveLDLT(A, outer_w, b, n, nskip);
		memcpy(x, b, n * sizeof(btScalar));

		return !error;
	}

	const int nskip = (n);
	scratchMem.L.resize(n * nskip);

	scratchMem.d.resize(n);

	btScalar *w = outer_w;
	scratchMem.delta_w.resize(n);
	scratchMem.delta_x.resize(n);
	scratchMem.Dell.resize(n);
	scratchMem.ell.resize(n);
	scratchMem.Arows.resize(n);
	scratchMem.p.resize(n);
	scratchMem.C.resize(n);

	// for i in N, state[i] is 0 if x(i)==lo(i) or 1 if x(i)==hi(i)
	scratchMem.state.resize(n);

	// create LCP object. note that tmp is set to delta_w to save space, this
	// optimization relies on knowledge of how tmp is used, so be careful!
	btFastLCP lcp(n, nskip, nub, A, x, b, w, lo, hi, &scratchMem.L[0], &scratchMem.d[0], &scratchMem.Dell[0], &scratchMem.ell[0],
				  &scratchMem.delta_w[0], &scratchMem.state[0], findex, &scratchMem.p[0], &scratchMem.C[0], &scratchMem.Arows[0],
				  &scratchMem.m_ldltWork[0], guess);
	if (!lcp.repairInitialBlock(scratchMem.m_scratch))
	{
		error = true;
	}
	// N is empty here: rows 0..nC-1 are done, the rest are pending. A failed repair skips the loop.
	const int loopStart = error ? n : lcp.numC();
	const int adj_nub = lcp.searchStart();  // rows below this never leave C (truly unbounded)

	// loop over all indexes loopStart..n-1. for index i, if x(i),w(i) satisfy the
	// LCP conditions then i is added to the appropriate index set. otherwise
	// x(i),w(i) is driven either +ve or -ve to force it to the valid region.
	// as we drive x(i), x(C) is also adjusted to keep w(C) at zero.
	// while driving x(i) we maintain the LCP conditions on the other variables
	// 0..i-1. we do this by watching out for other x(i),w(i) values going
	// outside the valid region, and then switching them between index sets
	// when that happens.

	bool hit_first_friction_index = false;
	for (int i = loopStart; i < n; ++i)
	{
		error = false;
		// the index i is the driving index and indexes i+1..n-1 are "dont care",
		// i.e. when we make changes to the system those x's will be zero and we
		// don't care what happens to those w's. in other words, we only consider
		// an (i+1)*(i+1) sub-problem of A*x=b+w.

		// if we've hit the first friction index, we have to compute the lo and
		// hi values based on the values of x already computed. we have been
		// permuting the indexes, so the values stored in the findex vector are
		// no longer valid. thus we have to temporarily unpermute the x vector.
		// for the purposes of this computation, 0*infinity = 0 ... so if the
		// contact constraint's normal force is 0, there should be no tangential
		// force applied.

		if (!hit_first_friction_index && findex && findex[i] >= 0)
		{
			// un-permute x into delta_w, which is not being used at the moment
			for (int j = 0; j < n; ++j) scratchMem.delta_w[scratchMem.p[j]] = x[j];

			// set lo and hi values
			for (int k = i; k < n; ++k)
			{
				btScalar wfk = scratchMem.delta_w[findex[k]];
				if (wfk == 0)
				{
					hi[k] = 0;
					lo[k] = 0;
				}
				else
				{
					hi[k] = btFabs(hi[k] * wfk);
					lo[k] = -hi[k];
				}
			}
			hit_first_friction_index = true;
		}

		// thus far we have not even been computing the w values for indexes
		// greater than i, so compute w[i] now.
		w[i] = lcp.AiC_times_qC(i, x) + lcp.AiN_times_qN(i, x) - b[i];

		// if lo=hi=0 (which can happen for tangential friction when normals are
		// 0) then the index will be assigned to set N with some state. however,
		// set C's line has zero size, so the index will always remain in set N.
		// with the "normal" switching logic, if w changed sign then the index
		// would have to switch to set C and then back to set N with an inverted
		// state. this is pointless, and also computationally expensive. to
		// prevent this from happening, we use the rule that indexes with lo=hi=0
		// will never be checked for set changes. this means that the state for
		// these indexes may be incorrect, but that doesn't matter.

		// see if x(i),w(i) is in a valid region
		if (lo[i] == 0 && w[i] >= 0)
		{
			lcp.transfer_i_to_N(i);
			scratchMem.state[i] = false;
		}
		else if (hi[i] == 0 && w[i] <= 0)
		{
			lcp.transfer_i_to_N(i);
			scratchMem.state[i] = true;
		}
		else if (w[i] == 0)
		{
			// this is a degenerate case. by the time we get to this test we know
			// that lo != 0, which means that lo < 0 as lo is not allowed to be +ve,
			// and similarly that hi > 0. this means that the line segment
			// corresponding to set C is at least finite in extent, and we are on it.
			// NOTE: we must call lcp.solve1() before lcp.transfer_i_to_C()
			lcp.solve1(&scratchMem.delta_x[0], i, 0, 1);

			lcp.transfer_i_to_C(i);
		}
		else
		{
			// we must push x(i) and w(i)
			for (;;)
			{
				int dir;
				btScalar dirf;
				// find direction to push on x(i)
				if (w[i] <= 0)
				{
					dir = 1;
					dirf = btScalar(1.0);
				}
				else
				{
					dir = -1;
					dirf = btScalar(-1.0);
				}

				// compute: delta_x(C) = -dir*A(C,C)\A(C,i)
				lcp.solve1(&scratchMem.delta_x[0], i, dir);

				// note that delta_x[i] = dirf, but we wont bother to set it

				// compute: delta_w = A*delta_x ... note we only care about
				// delta_w(N) and delta_w(i), the rest is ignored
				lcp.pN_equals_ANC_times_qC(&scratchMem.delta_w[0], &scratchMem.delta_x[0]);
				lcp.pN_plusequals_ANi(&scratchMem.delta_w[0], i, dir);
				scratchMem.delta_w[i] = lcp.AiC_times_qC(i, &scratchMem.delta_x[0]) + lcp.Aii(i) * dirf;

				// find largest step we can take (size=s), either to drive x(i),w(i)
				// to the valid LCP region or to drive an already-valid variable
				// outside the valid region.

				int cmd = 1;  // index switching command
				int si = 0;   // si = index to switch if cmd>3
				btScalar s = -w[i] / scratchMem.delta_w[i];
				if (dir > 0)
				{
					if (hi[i] < BT_INFINITY)
					{
						btScalar s2 = (hi[i] - x[i]) * dirf;  // was (hi[i]-x[i])/dirf	// step to x(i)=hi(i)
						if (s2 < s)
						{
							s = s2;
							cmd = 3;
						}
					}
				}
				else
				{
					if (lo[i] > -BT_INFINITY)
					{
						btScalar s2 = (lo[i] - x[i]) * dirf;  // was (lo[i]-x[i])/dirf	// step to x(i)=lo(i)
						if (s2 < s)
						{
							s = s2;
							cmd = 2;
						}
					}
				}

				{
					const int numN = lcp.numN();
					for (int k = 0; k < numN; ++k)
					{
						const int indexN_k = lcp.indexN(k);
						if (!scratchMem.state[indexN_k] ? scratchMem.delta_w[indexN_k] < 0 : scratchMem.delta_w[indexN_k] > 0)
						{
							// don't bother checking if lo=hi=0
							if (lo[indexN_k] == 0 && hi[indexN_k] == 0) continue;
							btScalar s2 = -w[indexN_k] / scratchMem.delta_w[indexN_k];
							if (s2 < s)
							{
								s = s2;
								cmd = 4;
								si = indexN_k;
							}
						}
					}
				}

				{
					const int numC = lcp.numC();
					for (int k = adj_nub; k < numC; ++k)
					{
						const int indexC_k = lcp.indexC(k);
						if (scratchMem.delta_x[indexC_k] < 0 && lo[indexC_k] > -BT_INFINITY)
						{
							btScalar s2 = (lo[indexC_k] - x[indexC_k]) / scratchMem.delta_x[indexC_k];
							if (s2 < s)
							{
								s = s2;
								cmd = 5;
								si = indexC_k;
							}
						}
						if (scratchMem.delta_x[indexC_k] > 0 && hi[indexC_k] < BT_INFINITY)
						{
							btScalar s2 = (hi[indexC_k] - x[indexC_k]) / scratchMem.delta_x[indexC_k];
							if (s2 < s)
							{
								s = s2;
								cmd = 6;
								si = indexC_k;
							}
						}
					}
				}

				// if s <= 0 then we've got a problem. if we just keep going then
				// we're going to get stuck in an infinite loop. instead, just cross
				// our fingers and exit with the current solution.
				if (s <= btScalar(0.0))
				{
					if (i < n)
					{
						btSetZero(x + i, n - i);
						btSetZero(w + i, n - i);
					}
					error = true;
					break;
				}

				// apply x = x + s * delta_x
				lcp.pC_plusequals_s_times_qC(x, s, &scratchMem.delta_x[0]);
				x[i] += s * dirf;

				// apply w = w + s * delta_w
				lcp.pN_plusequals_s_times_qN(w, s, &scratchMem.delta_w[0]);
				w[i] += s * scratchMem.delta_w[i];

				// switch indexes between sets if necessary
				switch (cmd)
				{
					case 1:  // done
						w[i] = 0;
						lcp.transfer_i_to_C(i);
						break;
					case 2:  // done
						x[i] = lo[i];
						scratchMem.state[i] = false;
						lcp.transfer_i_to_N(i);
						break;
					case 3:  // done
						x[i] = hi[i];
						scratchMem.state[i] = true;
						lcp.transfer_i_to_N(i);
						break;
					case 4:  // keep going
						w[si] = 0;
						lcp.transfer_i_from_N_to_C(si);
						break;
					case 5:  // keep going
						x[si] = lo[si];
						scratchMem.state[si] = false;
						if (!lcp.transfer_i_from_C_to_N(si, scratchMem.m_scratch)) error = true;
						break;
					case 6:  // keep going
						x[si] = hi[si];
						scratchMem.state[si] = true;
						if (!lcp.transfer_i_from_C_to_N(si, scratchMem.m_scratch)) error = true;
						break;
				}

				if (cmd <= 3 || error) break;
			}  // for (;;)
		}      // else

		if (error)
		{
			break;
		}
	}  // for (int i=loopStart; i<n; ++i)

	lcp.unpermute();

	return !error;
}

#endif  // BT_DANTZIG_FAST_LCP
