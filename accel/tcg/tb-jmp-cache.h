/*
 * The per-CPU TranslationBlock jump cache.
 *
 *  Copyright (c) 2003 Fabrice Bellard
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef ACCEL_TCG_TB_JMP_CACHE_H
#define ACCEL_TCG_TB_JMP_CACHE_H

#include "qemu/rcu.h"
#include "exec/cpu-common.h"

#define TB_JMP_CACHE_BITS 13
#define TB_JMP_CACHE_SIZE (1 << TB_JMP_CACHE_BITS)

/* Number of address spaces for which jump cache entries are kept */
#define TB_JMP_CACHE_SPACES 8

/*
 * Only accessed by the CPU it belongs to, or while that doesn't run.
 * Strictly speaking pc is only needed for CF_PCREL, but it's used always for
 * simplicity.
 */
typedef struct CPUJumpCacheEntry {
    TranslationBlock *tb;
    vaddr pc;
} CPUJumpCacheEntry;

typedef struct CPUJumpCache {
    struct rcu_head rcu;
    /* The entries for the current address space, in spaces[current] */
    CPUJumpCacheEntry *array;
    /*
     * An address space is identified by a target specific key, e.g. the
     * ASID; see tlb_flush_for_asid(). If valid is false, the entries are
     * stale and must be cleared before use.
     */
    unsigned current, next_victim;
    struct {
        bool valid;
        uint32_t key;
    } space[TB_JMP_CACHE_SPACES];
    /*
     * The area covered by executable large pages, as large_page_addr and
     * large_page_mask in CPUTLBDesc, but for all address spaces: entries
     * outlive the TLB entries they were looked up with.
     */
    vaddr large_page_addr;
    vaddr large_page_mask;
    CPUJumpCacheEntry spaces[TB_JMP_CACHE_SPACES][TB_JMP_CACHE_SIZE];
} CPUJumpCache;

CPUJumpCache *tb_jmp_cache_new(void);

/* Make the jump cache use the entries for the address space @key. */
void tb_jmp_cache_set_space(CPUState *cpu, uint32_t key);

#endif /* ACCEL_TCG_TB_JMP_CACHE_H */
