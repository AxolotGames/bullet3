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

// Optional fast path for the Dantzig LCP solver (btDantzigLCP.cpp): AVX + FMA3 kernels and a warm start from the
// active set of an earlier solve of the same problem. Derived from fastlcp.cpp, lcpkernels.h and FastPhysics.cpp
// (warm-start cache and retry chain) of the FastPhysics mod (Copyright (c) 2026 drakeich, zlib licence).
// See btDantzigLCPFast.cpp for the full notice.

#ifndef BT_DANTZIG_LCP_FAST_H
#define BT_DANTZIG_LCP_FAST_H

#include <string.h>  //memcpy

#include "btDantzigLCP.h"
#include "LinearMath/btThreads.h"
#include "LinearMath/btAlignedObjectArray.h"

// The fast kernels exist only in the MSVC x64 PC build. Everywhere else the fast path is compiled out and
// btDantzigLCPFastSupported() is false, so the solver always takes the reference path.
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64) && !defined(_GAMING_XBOX) && !defined(BT_USE_DOUBLE_PRECISION)
#define BT_DANTZIG_FAST_LCP 1
#else
#define BT_DANTZIG_FAST_LCP 0
#endif

// Work memory of btSolveDantzigLCPFast. Kept separate from btDantzigScratchMemory, whose layout must not change.
struct btDantzigFastScratchMemory
{
	btAlignedObjectArray<btScalar> m_scratch;
	btAlignedObjectArray<btScalar> L;
	btAlignedObjectArray<btScalar> d;
	btAlignedObjectArray<btScalar> delta_w;
	btAlignedObjectArray<btScalar> delta_x;
	btAlignedObjectArray<btScalar> Dell;
	btAlignedObjectArray<btScalar> ell;
	btAlignedObjectArray<btScalar *> Arows;
	btAlignedObjectArray<int> p;
	btAlignedObjectArray<int> C;
	btAlignedObjectArray<bool> state;
	btAlignedObjectArray<btScalar> m_ldltWork;  // LDL^T factorisation workspace: 4*n rows of W, then n diagonal values
};

// Remembers, per problem structure, which rows ended strictly inside their bounds in the last solve.
// A guess only changes the starting point of the solver, never the solution: wrong guesses cost time.
// Header only, so that builds linking an older Bullet library still link. Thread safe.
class btDantzigWarmStartCache
{
public:
	enum
	{
		CAPACITY = 32
	};

	btDantzigWarmStartCache()
		: m_useCounter(0)
	{
		for (int i = 0; i < CAPACITY; ++i)
		{
			m_entries[i].key = 0;
			m_entries[i].n = 0;
			m_entries[i].lastUse = 0;
		}
	}

	// FNV-1a over the row count, the friction dependencies and the kind of bounds of every row. Bound values
	// drift from tick to tick, so only their kind is hashed. Never returns 0 (0 marks an empty entry).
	static unsigned long long computeKey(int n, const btScalar *lo, const btScalar *hi, const int *findex)
	{
		unsigned long long h = 14695981039346656037ull;
		h = hashBytes(h, &n, sizeof(n));
		if (n > 0)
		{
			h = hashBytes(h, findex, sizeof(int) * (size_t)n);
		}
		for (int i = 0; i < n; ++i)
		{
			unsigned char cls;
			if (findex[i] >= 0)
				cls = 4;
			else if (lo[i] <= -SIMD_INFINITY && hi[i] >= SIMD_INFINITY)
				cls = 0;
			else if (lo[i] == btScalar(0) && hi[i] == btScalar(0))
				cls = 6;
			else if (lo[i] == btScalar(0))
				cls = 1;
			else if (hi[i] == btScalar(0))
				cls = 3;
			else if (lo[i] < btScalar(0) && hi[i] > btScalar(0))
				cls = 2;
			else
				cls = 5;
			h ^= cls;
			h *= 1099511628211ull;
		}
		return h ? h : 1;
	}

	// Copies the stored guess for (key, n) into out. Returns false when there is none.
	bool lookup(unsigned long long key, int n, btAlignedObjectArray<unsigned char> &out)
	{
		bool found = false;
		m_mutex.lock();
		for (int i = 0; i < CAPACITY; ++i)
		{
			Entry &e = m_entries[i];
			if (e.key == key && e.n == n && e.interior.size() == n)
			{
				out.resize(n);
				if (n > 0)
				{
					memcpy(&out[0], &e.interior[0], (size_t)n);
				}
				e.lastUse = ++m_useCounter;
				found = true;
				break;
			}
		}
		m_mutex.unlock();
		return found;
	}

	// Stores n entries of interior for key, replacing the entry with the same key or the least recently used one.
	void store(unsigned long long key, int n, const unsigned char *interior)
	{
		if (key == 0 || n <= 0)
		{
			return;
		}
		m_mutex.lock();
		Entry *target = 0;
		for (int i = 0; i < CAPACITY; ++i)
		{
			if (m_entries[i].key == key && m_entries[i].n == n)
			{
				target = &m_entries[i];
				break;
			}
		}
		if (!target)
		{
			target = &m_entries[0];
			for (int i = 1; i < CAPACITY; ++i)
			{
				if (m_entries[i].lastUse < target->lastUse)
				{
					target = &m_entries[i];
				}
			}
		}
		target->key = key;
		target->n = n;
		target->lastUse = ++m_useCounter;
		target->interior.resize(n);
		memcpy(&target->interior[0], interior, (size_t)n);
		m_mutex.unlock();
	}

	void clear()
	{
		m_mutex.lock();
		for (int i = 0; i < CAPACITY; ++i)
		{
			m_entries[i].key = 0;
			m_entries[i].n = 0;
			m_entries[i].lastUse = 0;
			m_entries[i].interior.resize(0);
		}
		m_useCounter = 0;
		m_mutex.unlock();
	}

private:
	struct Entry
	{
		unsigned long long key;
		int n;
		unsigned long long lastUse;
		btAlignedObjectArray<unsigned char> interior;
	};

	static unsigned long long hashBytes(unsigned long long h, const void *data, size_t size)
	{
		const unsigned char *bytes = static_cast<const unsigned char *>(data);
		for (size_t i = 0; i < size; ++i)
		{
			h ^= bytes[i];
			h *= 1099511628211ull;
		}
		return h;
	}

	// not copyable
	btDantzigWarmStartCache(const btDantzigWarmStartCache &);
	btDantzigWarmStartCache &operator=(const btDantzigWarmStartCache &);

	Entry m_entries[CAPACITY];
	btSpinMutex m_mutex;
	unsigned long long m_useCounter;
};

#if BT_DANTZIG_FAST_LCP

// True when the CPU and the OS support AVX and FMA3 (needed by btSolveDantzigLCPFast). The result is cached.
bool btDantzigLCPFastSupported();

// Same contract as btSolveDantzigLCP, using the AVX + FMA3 kernels. Only call it when btDantzigLCPFastSupported().
// guess (optional, n entries indexed by the original row) marks rows expected to end strictly inside their bounds;
// they join the initial factorisation and are evicted again when the guess turns out to be wrong.
bool btSolveDantzigLCPFast(int n, btScalar *A, btScalar *x, btScalar *b, btScalar *outer_w, int nub, btScalar *lo, btScalar *hi,
						   int *findex, btDantzigFastScratchMemory &scratch, const unsigned char *guess);

#else

inline bool btDantzigLCPFastSupported()
{
	return false;
}

#endif

#endif  //BT_DANTZIG_LCP_FAST_H
