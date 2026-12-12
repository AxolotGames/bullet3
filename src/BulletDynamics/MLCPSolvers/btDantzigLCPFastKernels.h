/*
Bullet Continuous Collision Detection and Physics Library
Copyright (c) 2003-2013 Erwin Coumans  http://bulletphysics.org

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the use of this software.
Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software. If you use this software in a product, an acknowledgment in the product documentation would be appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
*/

// PRIVATE header of the Dantzig LCP fast path. Included only by btDantzigLCPFast.cpp and
// btDantzigLCPFastKernels.cpp; it is not installed and code using Bullet never needs it.
//
// The AVX + FMA3 kernels of the fast path (derived from lcpkernels.h and fastlcp.cpp of the FastPhysics mod,
// Copyright (c) 2026 drakeich, zlib licence; see btDantzigLCPFastKernels.cpp for the full notice) live in their own
// translation unit, btDantzigLCPFastKernels.cpp, which is the only file of the library compiled with /arch:AVX.
// Everything else, btDantzigLCPFast.cpp included, stays at the SSE2 baseline and runs on CPUs without AVX.
//
// Rules for btDantzigLCPFastKernels.cpp, so that no VEX-encoded code can leak out of it:
// - it includes no Bullet header and no C++ library header, only <immintrin.h> and <stddef.h>;
// - it defines no inline function, template, or object with a constructor, and no static data: an inline function
//   from a shared header compiled at /arch:AVX would be emitted as a COMDAT, and the linker may pick that copy for
//   the whole program, which then fails with an illegal instruction on a CPU without AVX;
// - its entry points are the plain functions below, with the btDantzigFastKernel_ prefix, taking raw pointers
//   and sizes only.
// Only call them when btDantzigLCPFastSupported() is true.

#ifndef BT_DANTZIG_LCP_FAST_KERNELS_H
#define BT_DANTZIG_LCP_FAST_KERNELS_H

// The same condition as BT_DANTZIG_FAST_LCP in btDantzigLCPFast.h, written with compiler macros only because the
// kernels must not include Bullet headers. btDantzigLCPFast.cpp fails to compile when the two disagree.
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64) && !defined(_GAMING_XBOX) && !defined(BT_USE_DOUBLE_PRECISION)
#define BT_DANTZIG_FAST_KERNELS 1
#else
#define BT_DANTZIG_FAST_KERNELS 0
#endif

#if BT_DANTZIG_FAST_KERNELS

// L is unit lower triangular, stored by rows with leading dimension skip (row i starts at L + i * skip);
// d holds the reciprocals of the diagonal D.

// Returns a[0..n) . b[0..n), accumulated in double.
float btDantzigFastKernel_dotD(const float *a, const float *b, int n);

// out[i] = rows[i][0..len) . q[0..len), accumulated in double, for i in [0, count). Rows with lo[i] == 0 and
// hi[i] == 0 are skipped and get out[i] = 0.
void btDantzigFastKernel_rowsDotD(float *out, const float *const *rows, const float *lo, const float *hi, int count,
								  const float *q, int len);

// out[i] = (rows + i * stride)[0..len) . q[0..len), accumulated in double, for i in [0, count).
void btDantzigFastKernel_stridedRowsDotD(float *out, const float *rows, int stride, int count, const float *q, int len);

// Solves L X = B in place.
void btDantzigFastKernel_solveL1(const float *L, float *B, int n, int skip);

// Solves L^T X = B in place.
void btDantzigFastKernel_solveL1T(const float *L, float *B, int n, int skip);

// Solves L D L^T x = b in place (solveL1, scale by d, solveL1T).
void btDantzigFastKernel_solveLDLT(const float *L, const float *d, float *b, int n, int skip);

// In-place LDL^T factorisation of the lower triangle of A: A becomes L, d = 1/D. W needs 4*n floats, Dv n floats
// (the diagonal D itself).
void btDantzigFastKernel_factorLDLT(float *A, float *d, int n, int skip, float *W, float *Dv);

#endif  // BT_DANTZIG_FAST_KERNELS

#endif  // BT_DANTZIG_LCP_FAST_KERNELS_H
