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
///original version written by Erwin Coumans, October 2013

#ifndef BT_DANTZIG_SOLVER_H
#define BT_DANTZIG_SOLVER_H

#include "btMLCPSolverInterface.h"
#include "btDantzigLCP.h"
#include "btDantzigLCPFast.h"
#include <string.h>  //memcpy

class btDantzigSolver : public btMLCPSolverInterface
{
protected:
	btScalar m_acceptableUpperLimitSolution;

	btAlignedObjectArray<char> m_tempBuffer;

	btAlignedObjectArray<btScalar> m_A;
	btAlignedObjectArray<btScalar> m_b;
	btAlignedObjectArray<btScalar> m_x;
	btAlignedObjectArray<btScalar> m_lo;
	btAlignedObjectArray<btScalar> m_hi;
	btAlignedObjectArray<int> m_dependencies;
	btDantzigScratchMemory m_scratchMemory;

	// optional fast path (btDantzigLCPFast.h)
	bool m_useFastLcp;
	btDantzigWarmStartCache* m_warmStartCache;
	btDantzigFastScratchMemory m_fastScratchMemory;
	btAlignedObjectArray<unsigned char> m_guess;
	btAlignedObjectArray<unsigned char> m_interior;

	void copyInputs(const btMatrixXu& A, const btVectorXu& b, const btVectorXu& x, const btVectorXu& lo, const btVectorXu& hi, const btAlignedObjectArray<int>& limitDependency, int n)
	{
		const btScalar* Aptr = A.getBufferPointer();
		m_A.resize(n * n);
		for (int i = 0; i < n * n; i++)
		{
			m_A[i] = Aptr[i];
		}

		m_b.resize(n);
		m_x.resize(n);
		m_lo.resize(n);
		m_hi.resize(n);
		m_dependencies.resize(n);
		for (int i = 0; i < n; i++)
		{
			m_lo[i] = lo[i];
			m_hi[i] = hi[i];
			m_b[i] = b[i];
			m_x[i] = x[i];
			m_dependencies[i] = limitDependency[i];
		}
	}

	// False for NaN and +-inf. It tests the exponent bits: with /fp:fast the compiler may optimise a test such as
	// v != v away, even through a volatile.
	static bool isFiniteSolutionValue(btScalar v)
	{
#ifdef BT_USE_DOUBLE_PRECISION
		unsigned long long bits;
		memcpy(&bits, &v, sizeof(bits));
		return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
#else
		unsigned int bits;
		memcpy(&bits, &v, sizeof(bits));
		return (bits & 0x7F800000u) != 0x7F800000u;
#endif
	}

	// True when every value of the solution m_x is finite and below m_acceptableUpperLimitSolution in magnitude.
	bool solutionAcceptable(int n) const
	{
		for (int i = 0; i < n; i++)
		{
			if (!isFiniteSolutionValue(m_x[i]))
				return false;
			if (btFabs(m_x[i]) >= m_acceptableUpperLimitSolution)
				return false;
		}
		return true;
	}

#if BT_DANTZIG_FAST_LCP
	// True when guess marks at least one row that btSolveDantzigLCPFast puts into its initial block: not a friction
	// row, not unbounded and lo != hi (the same test as in its constructor). Without one, a warm attempt would be
	// exactly the cold attempt.
	bool guessHasUsableRows(const unsigned char* guess, int n) const
	{
		for (int i = 0; i < n; i++)
		{
			if (guess[i] && m_dependencies[i] < 0 && m_lo[i] != m_hi[i] && !(m_lo[i] <= -SIMD_INFINITY && m_hi[i] >= SIMD_INFINITY))
				return true;
		}
		return false;
	}

	// Derived from the FastPhysics mod (zlib licence, see btDantzigLCPFast.cpp).
	// Fast path: warm-started fast solve, then a cold fast solve, then the reference solver. A fast result is
	// retried when it fails solutionAcceptable, so the fast path never gives up on a solution the reference solver
	// might still find. The inputs are copied again before every retry because the solvers permute them in place.
	bool solveFastWithFallback(const btMatrixXu& A, const btVectorXu& b, const btVectorXu& x, const btVectorXu& lo, const btVectorXu& hi, const btAlignedObjectArray<int>& limitDependency, int n, btAlignedObjectArray<btScalar>& ww)
	{
		const int nub = 0;
		btDantzigWarmStartCache* cache = m_warmStartCache;
		unsigned long long key = 0;
		const unsigned char* guess = 0;
		if (cache)
		{
			key = btDantzigWarmStartCache::computeKey(n, &m_lo[0], &m_hi[0], &m_dependencies[0]);
			if (cache->lookup(key, n, m_guess) && m_guess.size() == n && guessHasUsableRows(&m_guess[0], n))
			{
				guess = &m_guess[0];
			}
		}

		bool fastOk = false;
		bool needsCopy = false;
		if (guess)
		{
			fastOk = btSolveDantzigLCPFast(n, &m_A[0], &m_x[0], &m_b[0], &ww[0], nub, &m_lo[0], &m_hi[0], &m_dependencies[0], m_fastScratchMemory, guess) && solutionAcceptable(n);
			needsCopy = true;
		}
		if (!fastOk)
		{
			if (needsCopy)
			{
				copyInputs(A, b, x, lo, hi, limitDependency, n);
				for (int i = 0; i < n; i++)
				{
					ww[i] = btScalar(0);
				}
			}
			fastOk = btSolveDantzigLCPFast(n, &m_A[0], &m_x[0], &m_b[0], &ww[0], nub, &m_lo[0], &m_hi[0], &m_dependencies[0], m_fastScratchMemory, 0) && solutionAcceptable(n);
		}
		if (cache)
		{
			// After a fast failure an empty guess is stored, so the next solve of this structure skips the warm
			// attempt and starts with the cold one.
			m_interior.resize(n);
			for (int i = 0; i < n; i++)
			{
				const btScalar xi = m_x[i];
				const bool unbounded = lo[i] <= -SIMD_INFINITY && hi[i] >= SIMD_INFINITY;
				m_interior[i] = (fastOk && limitDependency[i] < 0 && !unbounded && lo[i] < xi && xi < hi[i] && xi != btScalar(0)) ? 1 : 0;
			}
			cache->store(key, n, &m_interior[0]);
		}
		if (fastOk)
		{
			return true;
		}

		// the unmodified reference solver
		copyInputs(A, b, x, lo, hi, limitDependency, n);
		for (int i = 0; i < n; i++)
		{
			ww[i] = btScalar(0);
		}
		return btSolveDantzigLCP(n, &m_A[0], &m_x[0], &m_b[0], &ww[0], nub, &m_lo[0], &m_hi[0], &m_dependencies[0], m_scratchMemory);
	}
#endif

public:
	btDantzigSolver()
		: m_acceptableUpperLimitSolution(btScalar(1000)),
		  m_useFastLcp(false),
		  m_warmStartCache(0)
	{
	}

	// Use the AVX + FMA3 Dantzig kernels with a warm start (btDantzigLCPFast.h). Ignored where they are not
	// supported. Must not be changed while solveMLCP runs.
	void setUseFastLcp(bool useFastLcp)
	{
		m_useFastLcp = useFastLcp && btDantzigLCPFastSupported();
	}
	bool getUseFastLcp() const
	{
		return m_useFastLcp;
	}

	// solveMLCP fails (btMLCPSolver then falls back to sequential impulse) when a value of the solution is NaN, inf
	// or this large in magnitude. Default 1000. SIMD_INFINITY effectively turns the limit off; NaN and inf are still
	// rejected.
	void setAcceptableUpperLimitSolution(btScalar limit)
	{
		m_acceptableUpperLimitSolution = limit;
	}
	btScalar getAcceptableUpperLimitSolution() const
	{
		return m_acceptableUpperLimitSolution;
	}

	// Optional, not owned. May be shared by several solvers (it is thread safe). Only used by the fast path.
	void setWarmStartCache(btDantzigWarmStartCache* cache)
	{
		m_warmStartCache = cache;
	}
	btDantzigWarmStartCache* getWarmStartCache() const
	{
		return m_warmStartCache;
	}

	virtual bool solveMLCP(const btMatrixXu& A, const btVectorXu& b, btVectorXu& x, const btVectorXu& lo, const btVectorXu& hi, const btAlignedObjectArray<int>& limitDependency, int numIterations, bool useSparsity = true)
	{
		const bool useFastLcp = m_useFastLcp;
		bool result = true;
		int n = b.rows();
		if (n)
		{
			int nub = 0;
			btAlignedObjectArray<btScalar> ww;
			ww.resize(n);

			copyInputs(A, b, x, lo, hi, limitDependency, n);

#if BT_DANTZIG_FAST_LCP
			if (useFastLcp)
			{
				result = solveFastWithFallback(A, b, x, lo, hi, limitDependency, n, ww);
			}
			else
#else
			(void)useFastLcp;
#endif
			{
				result = btSolveDantzigLCP(n, &m_A[0], &m_x[0], &m_b[0], &ww[0], nub, &m_lo[0], &m_hi[0], &m_dependencies[0], m_scratchMemory);
			}
			if (!result)
				return result;

			// Check the solution, not the input x (which is only the warm start). The NaN test used to compare
			// through a volatile, which /fp:fast can optimise away.
			if (!solutionAcceptable(n))
				return false;

			for (int i = 0; i < n; i++)
			{
				x[i] = m_x[i];
			}
		}

		return result;
	}
};

#endif  //BT_DANTZIG_SOLVER_H
