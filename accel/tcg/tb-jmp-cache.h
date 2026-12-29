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
#include "exec/translation-block.h"
#include "tcg/tcg.h"

#ifdef CONFIG_USER_ONLY

#define TB_JMP_CACHE_BITS 12
#define TB_JMP_CACHE_SIZE (1 << TB_JMP_CACHE_BITS)

/*
 * Only accessed by the CPU it belongs to, or while that doesn't run.
 * Strictly speaking pc is only needed for CF_PCREL, but it's used always for
 * simplicity.
 */
typedef struct CPUJumpCache {
    struct rcu_head rcu;
    struct {
        TranslationBlock *tb;
        vaddr pc;
    } array[TB_JMP_CACHE_SIZE];
} CPUJumpCache;

#else

/*
 * In system mode, TBs are found in two steps, similar to the jump table of
 * box86 by ptitSeb:
 *
 * - The virtual page selects a CPUJumpCacheEntry, which has a pointer to the
 *   code table of the physical page. This is private to each CPU, and has to
 *   be flushed together with the TLB.
 * - The offset in the page selects a slot in the code table, which has the
 *   TB. It's shared by all CPUs and all mappings of the page, and there is a
 *   slot for every possible address, so TBs don't compete for them unless
 *   they differ in flags only.
 */
#define TB_JMP_CACHE_BITS 12
#define TB_JMP_CACHE_SIZE (1 << TB_JMP_CACHE_BITS)

/* Number of address spaces for which jump cache entries are kept */
#define TB_JMP_CACHE_SPACES 8

/* Only accessed by the CPU it belongs to, or while that doesn't run. */
typedef struct CPUJumpCacheEntry {
    /* Never NULL, but may be the table without any TBs */
    uint32_t *table;
    /* See tb_jmp_cache_tag() */
    vaddr tag;
} CPUJumpCacheEntry;

/*
 * TBs which span two pages also depend on the mapping of the second one, so
 * they can't be in the code tables. There is a small cache for them, which is
 * indexed by the first page and only used if the code table has no match.
 */
#define TB_SPAN_CACHE_BITS 9
#define TB_SPAN_CACHE_SIZE (1 << TB_SPAN_CACHE_BITS)

typedef struct CPUSpanCacheEntry {
    TranslationBlock *tb;
    vaddr pc;
} CPUSpanCacheEntry;

typedef struct CPUJumpCache {
    struct rcu_head rcu;
    /* The entries for the current address space, in spaces[current] */
    CPUJumpCacheEntry *array;
    /* What the slots are relative to */
    uintptr_t tb_base;
    /* The bits of the pc which are in the tag */
    vaddr tag_mask;
    /* log2 of the instruction alignment */
    unsigned code_align_bits;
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
    CPUSpanCacheEntry spans[TB_JMP_CACHE_SPACES][TB_SPAN_CACHE_SIZE];
} CPUJumpCache;

/* The low bits of the pc in the tag, which are 0 unless it's misaligned */
#define TB_JMP_CACHE_MAX_ALIGN_BITS 2

/*
 * Whether a page may be executed depends on the MMU index, so entries are
 * only valid for the one they were looked up with.
 */
static inline vaddr tb_jmp_cache_tag(const CPUJumpCache *jc, vaddr pc,
                                     unsigned mmu_idx)
{
    return (pc & jc->tag_mask) | (mmu_idx << TB_JMP_CACHE_MAX_ALIGN_BITS);
}

/* What slots are relative to. This is before all TBs, so they are never 0. */
static inline uintptr_t tb_jmp_cache_base(void)
{
    return (uintptr_t)tcg_splitwx_to_rw(tcg_code_gen_epilogue);
}

/*
 * Return the code table for the page of @phys_pc, creating it if needed.
 * Valid until the next tb_flush.
 */
uint32_t *tb_code_table(tb_page_addr_t phys_pc, unsigned code_align_bits);

/* Make the jump cache use the entries for the address space @key. */
void tb_jmp_cache_set_space(CPUState *cpu, uint32_t key);

#endif /* CONFIG_USER_ONLY */

CPUJumpCache *tb_jmp_cache_new(CPUState *cpu);

#endif /* ACCEL_TCG_TB_JMP_CACHE_H */
