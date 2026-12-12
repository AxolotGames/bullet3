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
AVX + FMA3 kernels of the fast path of the Dantzig LCP solver (btDantzigLCPFast.cpp): dot products, triangular
solves and the LDL^T factorisation. The triangular solves follow btSolveL1/btSolveL1T/btSolveLDLT of
btDantzigLCP.cpp. Derived from lcpkernels.h and fastlcp.cpp of the FastPhysics mod:

  Copyright (c) 2026 drakeich
  zlib licence: This software is provided 'as-is', without any express or implied warranty. In no event will the
  authors be held liable for any damages arising from the use of this software. Permission is granted to anyone to
  use this software for any purpose, including commercial applications, and to alter it and redistribute it freely,
  subject to the following restrictions: 1. The origin of this software must not be misrepresented; you must not
  claim that you wrote the original software. If you use this software in a product, an acknowledgment in the
  product documentation would be appreciated but is not required. 2. Altered source versions must be plainly
  marked as such, and must not be misrepresented as being the original software. 3. This notice may not be removed
  or altered from any source distribution.

This is the only translation unit of the library compiled with /arch:AVX (see src/BulletDynamics/CMakeLists.txt),
so that the compiler encodes the scalar code around the intrinsics as VEX too and does not mix it with legacy SSE.
It must only use AVX and FMA3 instructions: btDantzigLCPFastSupported() checks for exactly these. Keep the rules
in btDantzigLCPFastKernels.h: no Bullet or C++ library headers, no inline functions, templates, objects with
constructors or static data, and every function either static or a btDantzigFastKernel_ entry point declared in
that header. The arithmetic was moved here unchanged from btDantzigLCPFast.cpp: with the same compiler, the results
are bitwise identical to those of the earlier single translation unit.
*/

#include "btDantzigLCPFastKernels.h"

#if BT_DANTZIG_FAST_KERNELS

#include <stddef.h>
#include <immintrin.h>

//***************************************************************************
// Internal helpers (internal linkage; they take no part in symbol resolution with other object files).

static float btDantzigFastKernel_hsum8(__m256 v)
{
	__m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
	lo = _mm_hadd_ps(lo, lo);
	lo = _mm_hadd_ps(lo, lo);
	return _mm_cvtss_f32(lo);
}

static float btDantzigFastKernel_dot8(const float *a, const float *b, int n)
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
	float s = btDantzigFastKernel_hsum8(_mm256_add_ps(s0, s1));
	for (; i < n; ++i) s += a[i] * b[i];
	return s;
}

// Dot product with double accumulation (pivots, Schur complements and w, where cancellation hurts).
// Replaces btLargeDot on the fast path.
static float btDantzigFastKernel_dot8d(const float *a, const float *b, int n)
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
static void btDantzigFastKernel_axpy8(float *y, const float *x, float a, int n)
{
	__m256 av = _mm256_set1_ps(a);
	int i = 0;
	for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
	for (; i < n; ++i) y[i] += a * x[i];
}

// Four dot products sharing the right-hand vector b: s_r = a_r . b, r = 0..3.
static void btDantzigFastKernel_dot8x4(const float *a0, const float *a1, const float *a2, const float *a3, const float *b, int n,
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
	s0 = btDantzigFastKernel_hsum8(v0);
	s1 = btDantzigFastKernel_hsum8(v1);
	s2 = btDantzigFastKernel_hsum8(v2);
	s3 = btDantzigFastKernel_hsum8(v3);
	for (; i < n; ++i)
	{
		float bi = b[i];
		s0 += a0[i] * bi;
		s1 += a1[i] * bi;
		s2 += a2[i] * bi;
		s3 += a3[i] * bi;
	}
}

//***************************************************************************
// Entry points (btDantzigLCPFastKernels.h). They are called from code compiled without AVX, so each one returns with
// the upper halves of the ymm registers clear: _mm256_zeroupper() at the end. The optimiser inserts vzeroupper there by
// itself and merges it with the explicit one; unoptimised (Debug) builds only get the explicit one.

float btDantzigFastKernel_dotD(const float *a, const float *b, int n)
{
	const float r = btDantzigFastKernel_dot8d(a, b, n);
	_mm256_zeroupper();
	return r;
}

void btDantzigFastKernel_rowsDotD(float *out, const float *const *rows, const float *lo, const float *hi, int count,
								  const float *q, int len)
{
	for (int i = 0; i < count; ++i)
	{
		// rows with lo=hi=0 never change set, their delta_w is never read
		if (lo[i] == 0 && hi[i] == 0)
		{
			out[i] = 0;
			continue;
		}
		out[i] = btDantzigFastKernel_dot8d(rows[i], q, len);
	}
	_mm256_zeroupper();
}

void btDantzigFastKernel_stridedRowsDotD(float *out, const float *rows, int stride, int count, const float *q, int len)
{
	const float *row = rows;
	for (int i = 0; i < count; row += stride, ++i)
	{
		out[i] = btDantzigFastKernel_dot8d(row, q, len);
	}
	_mm256_zeroupper();
}

// Rows top-down, each one a dot product with the entries already solved.
void btDantzigFastKernel_solveL1(const float *L, float *B, int n, int skip)
{
	for (int i = 1; i < n; ++i) B[i] -= btDantzigFastKernel_dot8(L + (size_t)i * skip, B, i);
	_mm256_zeroupper();
}

// Rows bottom-up, each row of L is an axpy on the entries above it.
void btDantzigFastKernel_solveL1T(const float *L, float *B, int n, int skip)
{
	for (int i = n - 1; i > 0; --i)
	{
		float xi = B[i];
		if (xi != 0.0f) btDantzigFastKernel_axpy8(B, L + (size_t)i * skip, -xi, i);
	}
	_mm256_zeroupper();
}

// solveL1, b *= d, solveL1T. The optimiser may vectorise the scaling loop with 256-bit instructions, so this ends
// with _mm256_zeroupper() like the other entry points.
void btDantzigFastKernel_solveLDLT(const float *L, const float *d, float *b, int n, int skip)
{
	btDantzigFastKernel_solveL1(L, b, n, skip);
	for (int i = 0; i < n; i++)
	{
		b[i] *= d[i];
	}
	btDantzigFastKernel_solveL1T(L, b, n, skip);
	_mm256_zeroupper();
}

// Processes four rows at a time.
void btDantzigFastKernel_factorLDLT(float *A, float *d, int n, int skip, float *W, float *Dv)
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
			btDantzigFastKernel_dot8x4(Wr[0], Wr[1], Wr[2], Wr[3], Lj, j, s0, s1, s2, s3);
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
				float v = (L[r][j] - btDantzigFastKernel_dot8(Wr[r], L[c], j)) * d[j];
				L[r][j] = v;
				Wr[r][j] = v * Dv[j];
			}
			int ii = i + r;
			float Di = L[r][ii] - btDantzigFastKernel_dot8d(Wr[r], L[r], ii);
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
			float v = (Li[j] - btDantzigFastKernel_dot8(W, Lj, j)) * d[j];
			Li[j] = v;
			W[j] = v * Dv[j];
		}
		float Di = Li[i] - btDantzigFastKernel_dot8d(W, Li, i);
		Dv[i] = Di;
		d[i] = 1.0f / Di;
	}
	_mm256_zeroupper();
}

#endif  // BT_DANTZIG_FAST_KERNELS
