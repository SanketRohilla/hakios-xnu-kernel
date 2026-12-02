/*
 * The instructions of arm64e user code that a Cortex-A78/A55 (ARMv8.2) does not have, done
 * here when one of them traps (undefined instruction from EL0).
 *
 * Darwin 26 user space is arm64e only. arch/arm64/tools/pacstrip rewrites the code sections of the dyld
 * shared cache and of the programs we ship so that pointer authentication is the identity: a
 * signature is never made and never checked (RETAB -> RET, BLRAA -> BLR, PACIA/AUTIA -> NOP,
 * PACGA -> EOR, ...). What it could not rewrite, or does not know about (code outside the sections
 * it walks, code generated at run time), arrives here, and gets the same meaning:
 *
 *   RETAA/RETAB                        return through x30
 *   BRAA/BRAB/BRAAZ/BRABZ              branch to Xn
 *   BLRAA/BLRAB/BLRAAZ/BLRABZ          call Xn
 *   PAC* / AUT* (register forms), XPACI/XPACD    nothing (the pointer stays as it is)
 *   PACGA Xd, Xn, Xm                   Xd = Xn ^ Xm (register 31 the zero register, as pacstrip's EOR)
 *   LDRAA/LDRAB                        LDR of 64 bits, with the pre-index writeback
 *   LDAPUR, LDAPURS, STLUR (RCPC2)     the access, with a barrier for the acquire or release order
 *   FJCVTZS (JSCVT)                    JavaScript's double -> int32, Z when exact
 *   SB                                 nothing (the exception return is a context synchronization)
 *   LDAPR / LDAPRB / LDAPRH (LRCPC)    acquire-RCpc load
 *   LDADD*..LDUMIN*, SWP*, CAS*, CASP* (LSE)  atomic read-modify-write / compare-and-swap
 *   Scalar & SIMD FP16 (FEAT_FP16)     half-precision float arithmetic, compare, select, convert
 *
 * Anything else stays an undefined instruction (EXC_BAD_INSTRUCTION), as before. The first few
 * emulations of each kind are logged with the process and the address.
 */
#include <mach/mach_types.h>
#include <mach/arm/thread_status.h>
#include <kern/task.h>
#include <kern/misc_protos.h>
#include <arm64/proc_reg.h>
#include <machine/atomic.h>

#ifdef MACH_KERNEL_PRIVATE
#include <kern/locks.h>
static LCK_GRP_DECLARE(a64emu_lck_grp, "a64emu");
static LCK_MTX_DECLARE(a64emu_lse_mtx, &a64emu_lck_grp);
#define a64emu_lock()   lck_mtx_lock(&a64emu_lse_mtx)
#define a64emu_unlock() lck_mtx_unlock(&a64emu_lse_mtx)
#else
#define a64emu_lock()   ((void)0)
#define a64emu_unlock() ((void)0)
#endif

bool hakios_a64emu(arm_context_t *context);

enum {
	EMU_RET, EMU_BR, EMU_BLR, EMU_PAC, EMU_PACGA, EMU_LDRA, EMU_RCPC2, EMU_FJCVTZS, EMU_SB,
	EMU_LDAPR, EMU_LSE, EMU_FP16, EMU_KINDS
};
static const char *const emu_names[EMU_KINDS] = {
	"RETAA/RETAB", "BRAA*", "BLRAA*", "PAC/AUT", "PACGA", "LDRAA/LDRAB", "LDAPUR/STLUR",
	"FJCVTZS", "SB", "LDAPR*", "LSE", "FP16"
};
static uint64_t emu_count[EMU_KINDS];

static uint64_t
xreg(arm_saved_state_t *ss, unsigned n, bool sp)
{
	if (n == 31) {
		return sp ? get_saved_state_sp(ss) : 0;
	}
	return get_saved_state_reg(ss, n);
}

static void
set_xreg(arm_saved_state_t *ss, unsigned n, uint64_t value, bool sp)
{
	if (n == 31) {
		if (sp) {
			set_saved_state_sp(ss, value);
		}
		return;
	}
	set_saved_state_reg(ss, n, value);
}

/*
 * The emulated loads and stores. An access of 4 or 8 bytes at an address that is a multiple of its size is one
 * access, as the instruction's own would be: copyin() and copyout() go a byte at a time under 16 bytes, and another
 * thread would see, or make, a value half old and half new -- a pointer or a counter of a lock-free structure torn.
 * (A load of 2 bytes reads the word they are in; a store of 2 bytes, or anything not so aligned, is a plain copy.)
 */
static int
user_load(user_addr_t address, uint64_t *value, unsigned size)
{
	uint32_t word;
	int error;

	if (size == 8 && (address & 7) == 0) {
		return copyin_atomic64(address, value);
	}
	if ((size == 4 && (address & 3) == 0) || (size == 2 && (address & 1) == 0)) {
		error = copyin_atomic32(address & ~(user_addr_t)3, &word);
		if (error == 0) {
			*value = size == 4 ? word : (word >> ((address & 2) * 8)) & 0xffff;
		}
		return error;
	}
	return copyin(address, value, size);
}

static int
user_store(user_addr_t address, uint64_t value, unsigned size)
{
	if (size == 8 && (address & 7) == 0) {
		return copyout_atomic64(value, address);
	}
	if (size == 4 && (address & 3) == 0) {
		return copyout_atomic32((uint32_t)value, address);
	}
	return copyout(&value, address, size);
}

/* JavaScript's ToInt32 of a double, as FJCVTZS: the result modulo 2^32, and whether it was exact */
static uint32_t
js_int32(uint64_t bits, bool *exact)
{
	bool negative = (bits >> 63) != 0;
	int exponent = (int)((bits >> 52) & 0x7ff);
	uint64_t fraction = bits & ((1ULL << 52) - 1);
	uint64_t mantissa = fraction | (1ULL << 52), integer;
	uint32_t result;
	bool inexact, overflow;

	if (exponent == 0x7ff) {                        /* infinity, NaN */
		*exact = false;
		return 0;
	}
	if (exponent == 0) {                            /* zero, subnormal */
		*exact = fraction == 0 && !negative;    /* (-0 is not exact) */
		return 0;
	}
	int shift = exponent - 1075;
	if (shift >= 0) {                               /* |value| >= 2^52: an integer, out of range */
		result = shift < 32 ? (uint32_t)(mantissa << shift) : 0;
		*exact = false;
		return negative ? (uint32_t)-result : result;
	}
	if (-shift >= 64) {
		integer = 0;
		inexact = true;
	} else {
		integer = mantissa >> -shift;
		inexact = (mantissa & ((1ULL << -shift) - 1)) != 0;
	}
	overflow = integer > (negative ? 0x80000000ULL : 0x7fffffffULL);
	result = (uint32_t)integer;
	*exact = !inexact && !overflow && !(negative && integer == 0);
	return negative ? (uint32_t)-result : result;
}

static inline uint64_t
mask_for(unsigned size)
{
	return size == 8 ? ~0ULL : (1ULL << (size * 8)) - 1;
}

static inline uint64_t
sign_extend(uint64_t value, unsigned bits)
{
	return bits < 64 ? (uint64_t)((int64_t)(value << (64 - bits)) >> (64 - bits)) : value;
}

static bool
emulate_lse_mem(arm_saved_state_t *ss, uint32_t instr, unsigned *kind)
{
	unsigned size = 1U << (instr >> 30);
	unsigned rs = (instr >> 16) & 31, o3 = (instr >> 15) & 1, opc = (instr >> 12) & 7;
	unsigned rn = (instr >> 5) & 31, rt = instr & 31;
	uint64_t address = xreg(ss, rn, true), mask = mask_for(size), op, old = 0, val;

	if ((o3 && opc != 0) || (address & (size - 1)) != 0) {
		return false;
	}
	*kind = EMU_LSE;
	op = xreg(ss, rs, false) & mask;
	a64emu_lock();
	if (user_load((user_addr_t)address, &old, size) != 0) {
		a64emu_unlock();
		return false;
	}
	old &= mask;
	if (o3) {
		val = op;
	} else {
		unsigned bits = size * 8;
		int64_t so = (int64_t)sign_extend(old, bits), sop = (int64_t)sign_extend(op, bits);

		switch (opc) {
		case 0: val = old + op; break;
		case 1: val = old & ~op; break;
		case 2: val = old ^ op; break;
		case 3: val = old | op; break;
		case 4: val = so > sop ? old : op; break;
		case 5: val = so < sop ? old : op; break;
		case 6: val = old > op ? old : op; break;
		default: val = old < op ? old : op; break;
		}
	}
	val &= mask;
	if (user_store((user_addr_t)address, val, size) != 0) {
		a64emu_unlock();
		return false;
	}
	a64emu_unlock();
	if (instr & (3U << 22)) {
		__builtin_arm_dmb(0xb);
	}
	set_xreg(ss, rt, old, false);
	set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
	return true;
}

static bool
emulate_cas(arm_saved_state_t *ss, uint32_t instr, unsigned *kind)
{
	unsigned size = 1U << (instr >> 30);
	unsigned rs = (instr >> 16) & 31, rn = (instr >> 5) & 31, rt = instr & 31;
	uint64_t address = xreg(ss, rn, true), mask = mask_for(size);
	uint64_t cmp = xreg(ss, rs, false) & mask, swap = xreg(ss, rt, false) & mask, old = 0;

	if ((address & (size - 1)) != 0) {
		return false;
	}
	*kind = EMU_LSE;
	a64emu_lock();
	if (user_load((user_addr_t)address, &old, size) != 0) {
		a64emu_unlock();
		return false;
	}
	old &= mask;
	if (old == cmp && user_store((user_addr_t)address, swap, size) != 0) {
		a64emu_unlock();
		return false;
	}
	a64emu_unlock();
	if ((instr & (1U << 22)) || (instr & (1U << 15))) {
		__builtin_arm_dmb(0xb);
	}
	set_xreg(ss, rs, old, false);
	set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
	return true;
}

static bool
emulate_casp(arm_saved_state_t *ss, uint32_t instr, unsigned *kind)
{
	bool is64 = ((instr >> 30) & 1) != 0;
	unsigned rs = (instr >> 16) & 31, rn = (instr >> 5) & 31, rt = instr & 31;
	unsigned align = is64 ? 16 : 8;
	uint64_t address = xreg(ss, rn, true), mask = is64 ? ~0ULL : 0xffffffffULL;
	uint64_t c0, c1, s0, s1, o0 = 0, o1 = 0;

	if ((rs & 1) != 0 || (rt & 1) != 0 || (address & (align - 1)) != 0) {
		return false;
	}
	*kind = EMU_LSE;
	c0 = xreg(ss, rs, false) & mask;
	c1 = xreg(ss, rs + 1, false) & mask;
	s0 = xreg(ss, rt, false) & mask;
	s1 = xreg(ss, rt + 1, false) & mask;
	a64emu_lock();
	if (!is64) {
		uint64_t both = 0;

		if (user_load((user_addr_t)address, &both, 8) != 0) {
			a64emu_unlock();
			return false;
		}
		o0 = both & mask;
		o1 = (both >> 32) & mask;
		if (o0 == c0 && o1 == c1 && user_store((user_addr_t)address, s0 | (s1 << 32), 8) != 0) {
			a64emu_unlock();
			return false;
		}
	} else {
		if (user_load((user_addr_t)address, &o0, 8) != 0 ||
		    user_load((user_addr_t)(address + 8), &o1, 8) != 0) {
			a64emu_unlock();
			return false;
		}
		if (o0 == c0 && o1 == c1 &&
		    (user_store((user_addr_t)address, s0, 8) != 0 ||
		     user_store((user_addr_t)(address + 8), s1, 8) != 0)) {
			a64emu_unlock();
			return false;
		}
	}
	a64emu_unlock();
	if ((instr & (1U << 22)) || (instr & (1U << 15))) {
		__builtin_arm_dmb(0xb);
	}
	set_xreg(ss, rs, o0, false);
	set_xreg(ss, rs + 1, o1, false);
	set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
	return true;
}

/* ---- IEEE-754 binary16 (FEAT_FP16): pure integer math for -mgeneral-regs-only ---- */

enum { FP16_RN = 0, FP16_RP = 1, FP16_RM = 2, FP16_RZ = 3 };

typedef struct {
	bool sign, zero, inf, nan;
	int exp;
	uint32_t sig;
} fp16_u_t;

static inline uint16_t
vreg_h(const arm_context_t *ctx, unsigned reg, unsigned lane)
{
	uint16_t tmp[8];

	__builtin_memcpy(tmp, &ctx->ns.ns_64.v.q[reg], sizeof(tmp));
	return tmp[lane];
}

static inline void
set_vreg_h_lanes(arm_context_t *ctx, unsigned reg, const uint16_t lanes[8])
{
	__builtin_memcpy(&ctx->ns.ns_64.v.q[reg], lanes, 16);
}

static inline void
set_hreg(arm_context_t *ctx, unsigned reg, uint16_t val)
{
	uint16_t lanes[8] = { val };

	set_vreg_h_lanes(ctx, reg, lanes);
}

static inline uint16_t
fp16_quiet_nan(uint16_t a, uint16_t b, uint16_t c, bool dn)
{
	uint16_t xs[3] = { a, b, c };

	for (unsigned pass = 0; pass < 2; pass++) {
		for (unsigned i = 0; i < 3; i++) {
			uint16_t h = xs[i];

			if ((h & 0x7c00U) == 0x7c00U && (h & 0x3ffU) != 0) {
				bool snan = (h & 0x200U) == 0;

				if ((pass == 0 && snan) || (pass == 1 && !snan)) {
					return dn ? 0x7e00U : (uint16_t)(h | 0x200U);
				}
			}
		}
	}
	return 0x7e00U;
}

static inline fp16_u_t
fp16_unpack(uint16_t h, bool fz16)
{
	fp16_u_t u = { .sign = (h >> 15) != 0 };
	unsigned e = (h >> 10) & 0x1fU, f = h & 0x3ffU;

	if (e == 31) {
		if (f != 0) {
			u.nan = true;
			u.sig = f;
		} else {
			u.inf = true;
		}
		return u;
	}
	if (e == 0) {
		if (f == 0 || fz16) {
			u.zero = true;
			return u;
		}
		int sh = 10 - (31 - __builtin_clz(f));
		u.exp = -14 - sh;
		u.sig = f << sh;
		return u;
	}
	u.exp = (int)e - 15;
	u.sig = 0x400U | f;
	return u;
}

static uint16_t
fp16_round_pack(bool sign, int exp, uint64_t sig, unsigned frac_bits, unsigned rmode, bool ties_away, bool fz16)
{
	if (sig == 0) {
		return (uint16_t)((unsigned)sign << 15);
	}
	int msb = 63 - __builtin_clzll(sig);

	if (msb < 10) {
		sig <<= (10 - msb);
		frac_bits += (unsigned)(10 - msb);
		msb = 10;
	}
	exp += msb - (int)frac_bits;
	if (exp < -14 && fz16) {
		return (uint16_t)((unsigned)sign << 15);
	}
	int shift = msb - 10 + (exp < -14 ? -14 - exp : 0);
	uint32_t q;
	bool round = false, sticky = false, inc = false;

	if (shift == 0) {
		q = (uint32_t)sig;
	} else if (shift > 64) {
		q = 0;
		sticky = true;
	} else if (shift == 64) {
		q = 0;
		round = (sig >> 63) != 0;
		sticky = (sig & 0x7fffffffffffffffULL) != 0;
	} else {
		q = (uint32_t)(sig >> shift);
		round = ((sig >> (shift - 1)) & 1U) != 0;
		sticky = shift > 1 && (sig & ((1ULL << (shift - 1)) - 1ULL)) != 0;
	}
	if (ties_away) {
		inc = round;
	} else {
		switch (rmode) {
		case FP16_RN: inc = round && (sticky || (q & 1U) != 0); break;
		case FP16_RP: inc = !sign && (round || sticky); break;
		case FP16_RM: inc = sign && (round || sticky); break;
		default: inc = false; break;
		}
	}
	if (inc) {
		q++;
	}
	if (exp < -14) {
		return (uint16_t)(((unsigned)sign << 15) | q);
	}
	int e_field = exp + 15;

	if (q >= 0x800U) {
		q >>= 1;
		e_field++;
	}
	if (e_field >= 31) {
		bool clamp = rmode == FP16_RZ || (rmode == FP16_RP && sign) || (rmode == FP16_RM && !sign);
		return (uint16_t)(((unsigned)sign << 15) | (clamp ? 0x7bffU : 0x7c00U));
	}
	return (uint16_t)(((unsigned)sign << 15) | ((unsigned)e_field << 10) | (q & 0x3ffU));
}

static inline uint16_t
fp16_imm8(uint32_t imm8)
{
	uint32_t sign = (imm8 >> 7) << 15;
	uint32_t exp = (((imm8 >> 6) ^ 1U) << 4) | (((imm8 >> 6) & 1U) * 0x0cU) | ((imm8 >> 4) & 3U);

	return (uint16_t)(sign | (exp << 10) | ((imm8 & 0xfU) << 6));
}

/* sum or difference of two finite scaled significands whose binary point is at bit 36 */
static uint16_t
fp16_sum_scaled(bool s0, int e0, uint64_t m0, bool s1, int e1, uint64_t m1, unsigned rmode, bool fz16)
{
	if (e0 < e1 || (e0 == e1 && m0 < m1)) {
		bool ts = s0; int te = e0; uint64_t tm = m0;
		s0 = s1; e0 = e1; m0 = m1;
		s1 = ts; e1 = te; m1 = tm;
	}
	int diff = e0 - e1;
	uint64_t m1s;

	if (diff > 34) {
		m1s = 1;
	} else if (diff > 0) {
		uint64_t rem = m1 & ((1ULL << diff) - 1ULL);
		m1s = (m1 >> diff) | (rem != 0 ? 1ULL : 0ULL);
	} else {
		m1s = m1;
	}
	if (s0 == s1) {
		return fp16_round_pack(s0, e0, m0 + m1s, 36, rmode, false, fz16);
	}
	if (m0 == m1s) {
		return rmode == FP16_RM ? 0x8000U : 0x0000U;
	}
	return fp16_round_pack(s0, e0, m0 - m1s, 36, rmode, false, fz16);
}

static uint16_t
fp16_add(uint16_t a, uint16_t b, unsigned rmode, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);

	if (ua.nan || ub.nan) {
		return fp16_quiet_nan(a, b, 0, dn);
	}
	if (ua.inf && ub.inf) {
		return ua.sign == ub.sign ? (uint16_t)(((unsigned)ua.sign << 15) | 0x7c00U) : 0x7e00U;
	}
	if (ua.inf) {
		return (uint16_t)(((unsigned)ua.sign << 15) | 0x7c00U);
	}
	if (ub.inf) {
		return (uint16_t)(((unsigned)ub.sign << 15) | 0x7c00U);
	}
	if (ua.zero && ub.zero) {
		bool rs = (ua.sign == ub.sign) ? ua.sign : (rmode == FP16_RM);
		return (uint16_t)((unsigned)rs << 15);
	}
	if (ua.zero) {
		return (uint16_t)((b & 0x7fffU) == 0 ? ((unsigned)ub.sign << 15) : b);
	}
	if (ub.zero) {
		return (uint16_t)((a & 0x7fffU) == 0 ? ((unsigned)ua.sign << 15) : a);
	}
	return fp16_sum_scaled(ua.sign, ua.exp, (uint64_t)ua.sig << 26, ub.sign, ub.exp, (uint64_t)ub.sig << 26, rmode, fz16);
}

static uint16_t
fp16_mul(uint16_t a, uint16_t b, bool mulx, unsigned rmode, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);
	bool rs = ua.sign ^ ub.sign;

	if (ua.nan || ub.nan) {
		return fp16_quiet_nan(a, b, 0, dn);
	}
	if ((ua.inf && ub.zero) || (ub.inf && ua.zero)) {
		if (mulx) {
			return (uint16_t)(((unsigned)rs << 15) | 0x4000U);        /* FMULX(0, Inf) = +-2.0 */
		}
		return 0x7e00U;
	}
	if (ua.inf || ub.inf) {
		return (uint16_t)(((unsigned)rs << 15) | 0x7c00U);
	}
	if (ua.zero || ub.zero) {
		return (uint16_t)((unsigned)rs << 15);
	}
	return fp16_round_pack(rs, ua.exp + ub.exp, (uint64_t)ua.sig * ub.sig, 20, rmode, false, fz16);
}

static uint16_t
fp16_fma(uint16_t a, uint16_t b, uint16_t c, unsigned rmode, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16), uc = fp16_unpack(c, fz16);
	bool ps = ua.sign ^ ub.sign;

	if (ua.nan || ub.nan || uc.nan) {
		return fp16_quiet_nan(a, b, c, dn);
	}
	if ((ua.inf && ub.zero) || (ub.inf && ua.zero)) {
		return 0x7e00U;
	}
	if (ua.inf || ub.inf) {
		if (uc.inf && ps != uc.sign) {
			return 0x7e00U;
		}
		return (uint16_t)(((unsigned)ps << 15) | 0x7c00U);
	}
	if (uc.inf) {
		return (uint16_t)(((unsigned)uc.sign << 15) | 0x7c00U);
	}
	if (ua.zero || ub.zero) {
		if (uc.zero) {
			bool rs = (ps == uc.sign) ? ps : (rmode == FP16_RM);
			return (uint16_t)((unsigned)rs << 15);
		}
		return (uint16_t)((c & 0x7fffU) == 0 ? ((unsigned)uc.sign << 15) : c);
	}
	uint64_t prod = ((uint64_t)ua.sig * ub.sig) << 16;
	int pexp = ua.exp + ub.exp;

	if (prod >= (1ULL << 37)) {
		prod >>= 1;
		pexp++;
	}
	if (uc.zero) {
		return fp16_round_pack(ps, pexp, prod, 36, rmode, false, fz16);
	}
	return fp16_sum_scaled(ps, pexp, prod, uc.sign, uc.exp, (uint64_t)uc.sig << 26, rmode, fz16);
}

static uint16_t
fp16_div(uint16_t a, uint16_t b, unsigned rmode, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);
	bool rs = ua.sign ^ ub.sign;

	if (ua.nan || ub.nan) {
		return fp16_quiet_nan(a, b, 0, dn);
	}
	if ((ua.inf && ub.inf) || (ua.zero && ub.zero)) {
		return 0x7e00U;
	}
	if (ua.inf || ub.zero) {
		return (uint16_t)(((unsigned)rs << 15) | 0x7c00U);
	}
	if (ub.inf || ua.zero) {
		return (uint16_t)((unsigned)rs << 15);
	}
	uint64_t num = (uint64_t)ua.sig << 28;
	uint64_t q = num / ub.sig;
	uint64_t rem = num % ub.sig;

	return fp16_round_pack(rs, ua.exp - ub.exp, q | (rem != 0 ? 1ULL : 0ULL), 28, rmode, false, fz16);
}

static uint16_t
fp16_sqrt(uint16_t a, unsigned rmode, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16);

	if (ua.nan) {
		return fp16_quiet_nan(a, 0, 0, dn);
	}
	if (ua.zero) {
		return (uint16_t)((unsigned)ua.sign << 15);
	}
	if (ua.sign) {
		return 0x7e00U;
	}
	if (ua.inf) {
		return 0x7c00U;
	}
	int rexp = ua.exp >> 1;
	uint64_t radicand = (uint64_t)ua.sig << (42 + (ua.exp & 1));
	uint64_t r = 0, bit = 1ULL << 52;

	while (bit != 0) {
		uint64_t t = r + bit;
		r >>= 1;
		if (radicand >= t) {
			radicand -= t;
			r += bit;
		}
		bit >>= 2;
	}
	return fp16_round_pack(false, rexp, (r << 1) | (radicand != 0 ? 1ULL : 0ULL), 27, rmode, false, fz16);
}

static uint32_t
fp16_cmp(uint16_t a, uint16_t b, bool fz16)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);

	if (ua.nan || ub.nan) {
		return 0x30000000U;                                      /* unordered: NZCV = 0011 */
	}
	if (ua.zero && ub.zero) {
		return 0x60000000U;                                      /* equal: NZCV = 0110 */
	}
	int32_t va = ua.zero ? 0 : (ua.sign ? -(int32_t)(a & 0x7fffU) : (int32_t)(a & 0x7fffU));
	int32_t vb = ub.zero ? 0 : (ub.sign ? -(int32_t)(b & 0x7fffU) : (int32_t)(b & 0x7fffU));

	if (va == vb) {
		return 0x60000000U;
	}
	return va < vb ? 0x80000000U : 0x20000000U;
}

static uint16_t
fp16_minmax(uint16_t a, uint16_t b, bool is_min, bool num, bool fz16, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);

	if (ua.nan || ub.nan) {
		if (num) {
			if (ua.nan && (ua.sig & 0x200U) != 0 && !ub.nan) {
				return (uint16_t)(ub.zero ? ((unsigned)ub.sign << 15) : b);
			}
			if (ub.nan && (ub.sig & 0x200U) != 0 && !ua.nan) {
				return (uint16_t)(ua.zero ? ((unsigned)ua.sign << 15) : a);
			}
		}
		return fp16_quiet_nan(a, b, 0, dn);
	}
	if (ua.zero && ub.zero) {
		bool s = is_min ? (ua.sign || ub.sign) : (ua.sign && ub.sign);
		return (uint16_t)((unsigned)s << 15);
	}
	uint32_t cmp = fp16_cmp(a, b, fz16);
	bool take_a = is_min ? ((cmp & 0x80000000U) != 0) : ((cmp & 0x20000000U) != 0);
	uint16_t r = take_a ? a : b;
	fp16_u_t ur = take_a ? ua : ub;

	return ur.zero ? (uint16_t)((unsigned)ur.sign << 15) : r;
}

static uint16_t
fp16_rint(uint16_t a, unsigned rmode, bool ties_away, bool dn)
{
	fp16_u_t ua = fp16_unpack(a, false);

	if (ua.nan) {
		return fp16_quiet_nan(a, 0, 0, dn);
	}
	if (ua.inf || ua.zero || ua.exp >= 10) {
		return a;
	}
	if (ua.exp < 0) {
		bool inc = false;

		switch (rmode) {
		case FP16_RN:
			inc = ties_away ? (ua.exp == -1) : (ua.exp == -1 && ua.sig > 0x400U);
			break;
		case FP16_RP: inc = !ua.sign; break;
		case FP16_RM: inc = ua.sign; break;
		default: break;
		}
		return (uint16_t)(((unsigned)ua.sign << 15) | (inc ? 0x3c00U : 0U));
	}
	unsigned frac_bits = (unsigned)(10 - ua.exp);
	uint32_t half = 1U << (frac_bits - 1), mask = (1U << frac_bits) - 1U;
	uint32_t rem = ua.sig & mask, q = ua.sig & ~mask;
	bool inc = false;

	if (ties_away) {
		inc = rem >= half;
	} else {
		switch (rmode) {
		case FP16_RN: inc = rem > half || (rem == half && (q & (1U << frac_bits)) != 0); break;
		case FP16_RP: inc = !ua.sign && rem != 0; break;
		case FP16_RM: inc = ua.sign && rem != 0; break;
		default: break;
		}
	}
	if (inc) {
		q += 1U << frac_bits;
	}
	return fp16_round_pack(ua.sign, ua.exp, q, 10, FP16_RN, false, false);
}

static uint16_t
fp16_from_int(uint64_t val, bool is_signed, unsigned rmode)
{
	if (val == 0) {
		return 0;
	}
	bool sign = is_signed && ((int64_t)val < 0);
	uint64_t mag = sign ? (uint64_t)(-(int64_t)val) : val;
	unsigned msb = (unsigned)(63 - __builtin_clzll(mag));

	if (msb < 10) {
		return fp16_round_pack(sign, (int)msb, mag << (10 - msb), 10, rmode, false, false);
	}
	return fp16_round_pack(sign, (int)msb, mag, msb, rmode, false, false);
}

static uint64_t
fp16_to_int(uint16_t a, bool is_signed, bool is_64, unsigned rmode, bool ties_away)
{
	fp16_u_t ua = fp16_unpack(a, false);
	uint64_t smax = is_64 ? (uint64_t)INT64_MAX : (uint64_t)INT32_MAX;
	uint64_t smin = is_64 ? (uint64_t)INT64_MIN : (uint64_t)(uint32_t)INT32_MIN;
	uint64_t umax = is_64 ? UINT64_MAX : (uint64_t)UINT32_MAX;

	if (ua.nan || ua.zero) {
		return 0;
	}
	if (ua.inf) {
		if (is_signed) {
			return ua.sign ? smin : smax;
		}
		return ua.sign ? 0 : umax;
	}
	uint64_t ipart = 0;
	bool half = false, sticky = false, inc = false;

	if (ua.exp >= 10) {
		unsigned sh = (unsigned)(ua.exp - 10);

		if (sh >= 53 || (ua.sig << sh) >> sh != ua.sig) {
			ipart = UINT64_MAX;
		} else {
			ipart = (uint64_t)ua.sig << sh;
		}
	} else if (ua.exp >= 0) {
		unsigned fb = (unsigned)(10 - ua.exp);

		ipart = ua.sig >> fb;
		half = ((ua.sig >> (fb - 1)) & 1U) != 0;
		sticky = fb > 1 && (ua.sig & ((1U << (fb - 1)) - 1U)) != 0;
	} else {
		half = (ua.exp == -1);
		sticky = (ua.exp < -1) || (ua.sig > 0x400U);
	}
	if (ties_away) {
		inc = half;
	} else {
		switch (rmode) {
		case FP16_RN: inc = half && (sticky || (ipart & 1U) != 0); break;
		case FP16_RP: inc = !ua.sign && (half || sticky); break;
		case FP16_RM: inc = ua.sign && (half || sticky); break;
		default: break;
		}
	}
	if (inc && ipart < UINT64_MAX) {
		ipart++;
	}
	if (!is_signed) {
		if (ua.sign) {
			return 0;
		}
		return ipart > umax ? umax : ipart;
	}
	if (!ua.sign) {
		return ipart > smax ? smax : ipart;
	}
	uint64_t sabs = is_64 ? (1ULL << 63) : (1ULL << 31);

	if (ipart >= sabs) {
		return smin;
	}
	return is_64 ? (uint64_t)(-(int64_t)ipart) : (uint64_t)(uint32_t)(-(int32_t)ipart);
}

static bool
cond_holds(uint32_t cpsr, unsigned cond)
{
	bool n = (cpsr >> 31) & 1U, z = (cpsr >> 30) & 1U;
	bool c = (cpsr >> 29) & 1U, v = (cpsr >> 28) & 1U;
	bool hold;

	switch (cond >> 1) {
	case 0: hold = z; break;
	case 1: hold = c; break;
	case 2: hold = n; break;
	case 3: hold = v; break;
	case 4: hold = c && !z; break;
	case 5: hold = n == v; break;
	case 6: hold = (n == v) && !z; break;
	default: return true;
	}
	return (cond & 1U) ? !hold : hold;
}

static uint16_t
fp16_3same_op(unsigned key, uint16_t a, uint16_t b, uint16_t acc, unsigned rmode, bool fz16, bool dn)
{
	switch (key) {
	case 0x00: return fp16_minmax(a, b, false, true, fz16, dn);     /* FMAXNM */
	case 0x01: return fp16_fma(a, b, acc, rmode, fz16, dn);         /* FMLA */
	case 0x02: return fp16_add(a, b, rmode, fz16, dn);              /* FADD */
	case 0x03: return fp16_mul(a, b, true, rmode, fz16, dn);        /* FMULX */
	case 0x04: return fp16_cmp(a, b, fz16) == 0x60000000U ? 0xffffU : 0;      /* FCMEQ */
	case 0x06: return fp16_minmax(a, b, false, false, fz16, dn);    /* FMAX */
	case 0x07: return fp16_sum_scaled(false, 1, (uint64_t)0x400U << 26, true, 0, 0, rmode, fz16); /* placeholder handled below */
	case 0x10: return fp16_minmax(a, b, true, true, fz16, dn);      /* FMINNM */
	case 0x11: return fp16_fma((uint16_t)(a ^ 0x8000U), b, acc, rmode, fz16, dn); /* FMLS */
	case 0x12: return fp16_add(a, (uint16_t)(b ^ 0x8000U), rmode, fz16, dn);   /* FSUB */
	case 0x16: return fp16_minmax(a, b, true, false, fz16, dn);     /* FMIN */
	case 0x23: return fp16_mul(a, b, false, rmode, fz16, dn);       /* FMUL */
	case 0x24: { uint32_t c = fp16_cmp(a, b, fz16); return (c == 0x60000000U || c == 0x20000000U) ? 0xffffU : 0; } /* FCMGE */
	case 0x25: { uint32_t c = fp16_cmp((uint16_t)(a & 0x7fffU), (uint16_t)(b & 0x7fffU), fz16); return (c == 0x60000000U || c == 0x20000000U) ? 0xffffU : 0; } /* FACGE */
	case 0x27: return fp16_div(a, b, rmode, fz16, dn);              /* FDIV */
	case 0x34: return fp16_cmp(a, b, fz16) == 0x20000000U ? 0xffffU : 0;      /* FCMGT */
	case 0x35: return fp16_cmp((uint16_t)(a & 0x7fffU), (uint16_t)(b & 0x7fffU), fz16) == 0x20000000U ? 0xffffU : 0; /* FACGT */
	default: return 0;
	}
}

static uint16_t
fp16_step_recip(uint16_t a, uint16_t b, uint16_t target, bool half, unsigned rmode, bool fz16, bool dn)
{
	/* FRECPS: target=2.0, half=false; FRSQRTS: target=3.0, half=true */
	fp16_u_t ua = fp16_unpack(a, fz16), ub = fp16_unpack(b, fz16);

	if (ua.nan || ub.nan) {
		return fp16_quiet_nan(a, b, 0, dn);
	}
	if ((ua.inf && ub.zero) || (ub.inf && ua.zero)) {
		return target;                                          /* (2.0 or 3.0) / (1 or 2) -> ARM returns 2.0 / 1.5! */
	}
	uint16_t res = fp16_fma((uint16_t)(a ^ 0x8000U), b, target, rmode, fz16, dn);

	if (half && (res & 0x7c00U) != 0x7c00U) {
		return fp16_mul(res, 0x3800U, false, rmode, fz16, dn);
	}
	return res;
}

static bool
fp16_2misc_lane(unsigned key, uint16_t a, uint16_t *out, unsigned rmode, bool fz16, bool dn)
{
	switch (key) {
	case 0x18: *out = fp16_rint(a, FP16_RN, false, dn); return true; /* FRINTN */
	case 0x58: *out = fp16_rint(a, FP16_RN, true, dn); return true;  /* FRINTA */
	case 0x38: *out = fp16_rint(a, FP16_RP, false, dn); return true; /* FRINTP */
	case 0x19: *out = fp16_rint(a, FP16_RM, false, dn); return true; /* FRINTM */
	case 0x59: *out = fp16_rint(a, rmode, false, dn); return true;   /* FRINTX */
	case 0x39: *out = fp16_rint(a, FP16_RZ, false, dn); return true; /* FRINTZ */
	case 0x79: *out = fp16_rint(a, rmode, false, dn); return true;   /* FRINTI */
	case 0x1a: *out = (uint16_t)(int16_t)fp16_to_int(a, true, false, FP16_RN, false); return true;  /* FCVTNS */
	case 0x5a: *out = (uint16_t)(uint16_t)fp16_to_int(a, false, false, FP16_RN, false); return true;/* FCVTNU */
	case 0x3a: *out = (uint16_t)(int16_t)fp16_to_int(a, true, false, FP16_RP, false); return true;  /* FCVTPS */
	case 0x7a: *out = (uint16_t)(uint16_t)fp16_to_int(a, false, false, FP16_RP, false); return true;/* FCVTPU */
	case 0x1b: *out = (uint16_t)(int16_t)fp16_to_int(a, true, false, FP16_RM, false); return true;  /* FCVTMS */
	case 0x5b: *out = (uint16_t)(uint16_t)fp16_to_int(a, false, false, FP16_RM, false); return true;/* FCVTMU */
	case 0x1c: *out = (uint16_t)(int16_t)fp16_to_int(a, true, false, FP16_RN, true); return true;   /* FCVTAS */
	case 0x5c: *out = (uint16_t)(uint16_t)fp16_to_int(a, false, false, FP16_RN, true); return true;  /* FCVTAU */
	case 0x3b: *out = (uint16_t)(int16_t)fp16_to_int(a, true, false, FP16_RZ, false); return true;  /* FCVTZS */
	case 0x7b: *out = (uint16_t)(uint16_t)fp16_to_int(a, false, false, FP16_RZ, false); return true;/* FCVTZU */
	case 0x1d: *out = fp16_from_int((uint64_t)(int64_t)(int16_t)a, true, rmode); return true;        /* SCVTF */
	case 0x5d: *out = fp16_from_int((uint64_t)a, false, rmode); return true;                         /* UCVTF */
	case 0x2f: *out = (uint16_t)(a & 0x7fffU); return true;          /* FABS */
	case 0x6f: *out = (uint16_t)(a ^ 0x8000U); return true;          /* FNEG */
	case 0x7f: *out = fp16_sqrt(a, rmode, fz16, dn); return true;    /* FSQRT */
	case 0x3d: *out = fp16_div(0x3c00U, a, rmode, fz16, dn); return true; /* FRECPE (full-prec reciprocal) */
	case 0x7d: *out = fp16_div(0x3c00U, fp16_sqrt(a, rmode, fz16, dn), rmode, fz16, dn); return true; /* FRSQRTE */
	case 0x2c: *out = fp16_cmp(a, 0, fz16) == 0x20000000U ? 0xffffU : 0; return true;               /* FCMGT #0.0 */
	case 0x6c: { uint32_t c = fp16_cmp(a, 0, fz16); *out = (c == 0x60000000U || c == 0x20000000U) ? 0xffffU : 0; return true; } /* FCMGE #0.0 */
	case 0x2d: *out = fp16_cmp(a, 0, fz16) == 0x60000000U ? 0xffffU : 0; return true;               /* FCMEQ #0.0 */
	case 0x6d: { uint32_t c = fp16_cmp(a, 0, fz16); *out = (c == 0x60000000U || c == 0x80000000U) ? 0xffffU : 0; return true; } /* FCMLE #0.0 */
	case 0x2e: *out = fp16_cmp(a, 0, fz16) == 0x80000000U ? 0xffffU : 0; return true;               /* FCMLT #0.0 */
	default: return false;
	}
}

static bool
emulate_fp16(arm_context_t *context, uint32_t instr, unsigned *kind)
{
	arm_saved_state_t *ss = &context->ss;
	uint32_t fpcr = context->ns.ns_64.fpcr;
	unsigned rmode = (fpcr >> 22) & 3U;
	bool dn = ((fpcr >> 25) & 1U) != 0;
	bool fz16 = ((fpcr >> 19) & 1U) != 0;
	unsigned rd = instr & 31U, rn = (instr >> 5) & 31U, rm = (instr >> 16) & 31U;

	if ((instr & 0xffe01fe0U) == 0x1ee01000U) {                     /* FMOV Hd, #imm8 */
		*kind = EMU_FP16;
		set_hreg(context, rd, fp16_imm8((instr >> 13) & 0xffU));
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffe0fc00U) == 0x1ee02000U) {                     /* FCMP / FCMPE Hn, Hm|#0.0 */
		unsigned opc2 = instr & 0x1fU;

		if ((opc2 & 7U) != 0 || ((opc2 & 8U) != 0 && rm != 0)) {
			return false;
		}
		*kind = EMU_FP16;
		uint16_t b = (opc2 & 8U) != 0 ? 0 : vreg_h(context, rm, 0);
		uint32_t nzcv = fp16_cmp(vreg_h(context, rn, 0), b, fz16);
		set_saved_state_cpsr(ss, (get_saved_state_cpsr(ss) & ~0xf0000000U) | nzcv);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffe00c00U) == 0x1ee00400U) {                     /* FCCMP / FCCMPE */
		unsigned cond = (instr >> 12) & 0xfU;
		uint32_t cpsr = get_saved_state_cpsr(ss), nzcv;

		*kind = EMU_FP16;
		if (cond_holds(cpsr, cond)) {
			nzcv = fp16_cmp(vreg_h(context, rn, 0), vreg_h(context, rm, 0), fz16);
		} else {
			nzcv = (instr & 0xfU) << 28;
		}
		set_saved_state_cpsr(ss, (cpsr & ~0xf0000000U) | nzcv);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffe00c00U) == 0x1ee00c00U) {                     /* FCSEL Hd, Hn, Hm, cond */
		unsigned cond = (instr >> 12) & 0xfU;
		uint16_t val = vreg_h(context, cond_holds(get_saved_state_cpsr(ss), cond) ? rn : rm, 0);

		*kind = EMU_FP16;
		set_hreg(context, rd, val);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffe00c00U) == 0x1ee00800U) {                     /* 2-source scalar FP16 */
		unsigned opc = (instr >> 12) & 0xfU;
		uint16_t a = vreg_h(context, rn, 0), b = vreg_h(context, rm, 0), res;

		switch (opc) {
		case 0: res = fp16_mul(a, b, false, rmode, fz16, dn); break;
		case 1: res = fp16_div(a, b, rmode, fz16, dn); break;
		case 2: res = fp16_add(a, b, rmode, fz16, dn); break;
		case 3: res = fp16_add(a, (uint16_t)(b ^ 0x8000U), rmode, fz16, dn); break;
		case 4: res = fp16_minmax(a, b, false, false, fz16, dn); break;
		case 5: res = fp16_minmax(a, b, true, false, fz16, dn); break;
		case 6: res = fp16_minmax(a, b, false, true, fz16, dn); break;
		case 7: res = fp16_minmax(a, b, true, true, fz16, dn); break;
		case 8: res = (uint16_t)(fp16_mul(a, b, false, rmode, fz16, dn) ^ 0x8000U); break; /* FNMUL */
		default: return false;
		}
		*kind = EMU_FP16;
		set_hreg(context, rd, res);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffe07c00U) == 0x1ee04000U) {                     /* 1-source scalar FP16 */
		unsigned opc = (instr >> 15) & 0x3fU;
		uint16_t a = vreg_h(context, rn, 0), res;

		switch (opc) {
		case 0: res = a; break;                                 /* FMOV */
		case 1: res = (uint16_t)(a & 0x7fffU); break;           /* FABS */
		case 2: res = (uint16_t)(a ^ 0x8000U); break;           /* FNEG */
		case 3: res = fp16_sqrt(a, rmode, fz16, dn); break;     /* FSQRT */
		case 8: res = fp16_rint(a, FP16_RN, false, dn); break;
		case 9: res = fp16_rint(a, FP16_RP, false, dn); break;
		case 10: res = fp16_rint(a, FP16_RM, false, dn); break;
		case 11: res = fp16_rint(a, FP16_RZ, false, dn); break;
		case 12: res = fp16_rint(a, FP16_RN, true, dn); break;
		case 14: case 15: res = fp16_rint(a, rmode, false, dn); break;
		default: return false;
		}
		*kind = EMU_FP16;
		set_hreg(context, rd, res);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0x7fe0fc00U) == 0x1ee00000U) {                     /* GP <-> FP16 */
		bool is64 = (instr >> 31) != 0;
		unsigned rm_field = (instr >> 19) & 3U, opc = (instr >> 16) & 7U;

		*kind = EMU_FP16;
		if (rm_field == 0 && opc == 6 && !is64) {               /* FMOV Wd, Hn */
			set_xreg(ss, rd, vreg_h(context, rn, 0), false);
		} else if (rm_field == 0 && opc == 7 && !is64) {        /* FMOV Hd, Wn */
			set_hreg(context, rd, (uint16_t)xreg(ss, rn, false));
		} else if (rm_field == 0 && (opc == 2 || opc == 3)) {   /* SCVTF / UCVTF Hd, Wn/Xn */
			uint64_t x = xreg(ss, rn, false);
			if (!is64) {
				x = opc == 2 ? (uint64_t)(int64_t)(int32_t)x : (uint32_t)x;
			}
			set_hreg(context, rd, fp16_from_int(x, opc == 2, rmode));
		} else if (opc <= 1 || (rm_field == 0 && (opc == 4 || opc == 5))) { /* FCVT{N,P,M,Z,A}{S,U} */
			bool is_signed = (opc & 1U) == 0;
			bool away = opc >= 4;
			unsigned r = opc >= 4 ? FP16_RN : rm_field;
			uint64_t v = fp16_to_int(vreg_h(context, rn, 0), is_signed, is64, r, away);
			set_xreg(ss, rd, is64 ? v : (uint32_t)v, false);
		} else {
			return false;
		}
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xffc00000U) == 0x1fc00000U) {                     /* 3-source scalar FP16 */
		unsigned ra = (instr >> 10) & 31U;
		bool o1 = ((instr >> 21) & 1U) != 0, o0 = ((instr >> 15) & 1U) != 0;
		uint16_t a = vreg_h(context, rn, 0), b = vreg_h(context, rm, 0), c = vreg_h(context, ra, 0);

		if (o0) {
			a ^= 0x8000U;
		}
		if (o1) {
			a ^= 0x8000U;
			c ^= 0x8000U;
		}
		*kind = EMU_FP16;
		set_hreg(context, rd, fp16_fma(a, b, c, rmode, fz16, dn));
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xbf80fc00U) == 0x0f00fc00U) {                     /* SIMD FMOV Vd.4H/8H, #imm8 */
		unsigned nlanes = (instr & (1U << 30)) != 0 ? 8U : 4U;
		uint32_t imm8 = (((instr >> 16) & 7U) << 5) | ((instr >> 5) & 0x1fU);
		uint16_t val = fp16_imm8(imm8), lanes[8] = { 0 };

		for (unsigned i = 0; i < nlanes; i++) {
			lanes[i] = val;
		}
		*kind = EMU_FP16;
		set_vreg_h_lanes(context, rd, lanes);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0x9f608400U) == 0x0e400400U || (instr & 0xdf608400U) == 0x5e400400U) { /* SIMD/Scalar 3-same FP16 */
		bool scalar = (instr & (1U << 30)) != 0 && (instr & (1U << 28)) != 0;
		unsigned u = (instr >> 29) & 1U, a = (instr >> 23) & 1U, opc4 = (instr >> 11) & 0xfU;
		unsigned key = (u << 5) | (a << 4) | opc4;

		if (scalar && key != 0x03 && key != 0x04 && key != 0x07 && key != 0x17 &&
		    key != 0x24 && key != 0x25 && key != 0x34 && key != 0x35) {
			return false;
		}
		unsigned nlanes = scalar ? 1U : ((instr & (1U << 30)) != 0 ? 8U : 4U);
		bool pairwise = !scalar && ((key & 0x20) != 0) && (opc4 == 0 || opc4 == 2 || opc4 == 6);
		uint16_t lanes[8] = { 0 };

		if (pairwise) {
			unsigned k2 = opc4 == 2 ? 0x02 : (opc4 == 0 ? (a ? 0x10 : 0x00) : (a ? 0x16 : 0x06));

			for (unsigned i = 0; i < nlanes / 2; i++) {
				lanes[i] = fp16_3same_op(k2, vreg_h(context, rn, i * 2), vreg_h(context, rn, i * 2 + 1), 0, rmode, fz16, dn);
				lanes[i + nlanes / 2] = fp16_3same_op(k2, vreg_h(context, rm, i * 2), vreg_h(context, rm, i * 2 + 1), 0, rmode, fz16, dn);
			}
		} else {
			for (unsigned i = 0; i < nlanes; i++) {
				uint16_t va = vreg_h(context, rn, i), vb = vreg_h(context, rm, i);
				if (key == 0x07) {
					lanes[i] = fp16_step_recip(va, vb, 0x4000U, false, rmode, fz16, dn);
				} else if (key == 0x17) {
					lanes[i] = fp16_step_recip(va, vb, 0x4200U, true, rmode, fz16, dn);
				} else if (key == 0x01 || key == 0x11) {
					lanes[i] = fp16_3same_op(key, va, vb, vreg_h(context, rd, i), rmode, fz16, dn);
				} else if (key == 0x00 || key == 0x02 || key == 0x03 || key == 0x04 || key == 0x06 ||
				    key == 0x10 || key == 0x12 || key == 0x16 || key == 0x23 || key == 0x24 ||
				    key == 0x25 || key == 0x27 || key == 0x34 || key == 0x35) {
					lanes[i] = fp16_3same_op(key, va, vb, 0, rmode, fz16, dn);
				} else {
					return false;
				}
			}
		}
		*kind = EMU_FP16;
		set_vreg_h_lanes(context, rd, lanes);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0xff7ecc00U) == 0x5e30c800U) {                     /* Scalar pairwise FADDP/FMAXP/FMINP/FMAXNMP/FMINNMP */
		unsigned u = (instr >> 29) & 1U, a = (instr >> 23) & 1U, opc = (instr >> 12) & 0xfU;
		uint16_t h0 = vreg_h(context, rn, 0), h1 = vreg_h(context, rn, 1), res;

		if (u == 0 && a == 0 && opc == 0xd) {
			res = fp16_add(h0, h1, rmode, fz16, dn);
		} else if (u == 0 && opc == 0xc) {
			res = fp16_minmax(h0, h1, a != 0, true, fz16, dn);
		} else if (u == 0 && opc == 0xf) {
			res = fp16_minmax(h0, h1, a != 0, false, fz16, dn);
		} else {
			return false;
		}
		*kind = EMU_FP16;
		set_hreg(context, rd, res);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0x9fc00400U) == 0x0f000000U || (instr & 0xdfc00400U) == 0x5f000000U) { /* SIMD/Scalar indexed FP16 */
		unsigned opc = (instr >> 12) & 0xfU;
		bool u = ((instr >> 29) & 1U) != 0;

		if ((opc != 1 && opc != 5 && opc != 9) || (u && opc != 9)) {
			return false;
		}
		bool scalar = (instr & (1U << 30)) != 0 && (instr & (1U << 28)) != 0;
		unsigned nlanes = scalar ? 1U : ((instr & (1U << 30)) != 0 ? 8U : 4U);
		unsigned idx = (((instr >> 11) & 1U) << 2) | (((instr >> 21) & 1U) << 1) | ((instr >> 20) & 1U);
		uint16_t elem = vreg_h(context, instr >> 16 & 0xfU, idx), lanes[8] = { 0 };

		for (unsigned i = 0; i < nlanes; i++) {
			uint16_t va = vreg_h(context, rn, i), vacc = vreg_h(context, rd, i);

			if (opc == 1) {
				lanes[i] = fp16_fma(va, elem, vacc, rmode, fz16, dn);
			} else if (opc == 5) {
				lanes[i] = fp16_fma((uint16_t)(va ^ 0x8000U), elem, vacc, rmode, fz16, dn);
			} else {
				lanes[i] = fp16_mul(va, elem, u, rmode, fz16, dn);
			}
		}
		*kind = EMU_FP16;
		set_vreg_h_lanes(context, rd, lanes);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	if ((instr & 0x9f7e0c00U) == 0x0e780800U || (instr & 0xdf7e0c00U) == 0x5e780800U) { /* SIMD/Scalar 2-reg misc FP16 */
		bool scalar = (instr & (1U << 30)) != 0 && (instr & (1U << 28)) != 0;
		unsigned key = (((instr >> 29) & 1U) << 6) | (((instr >> 23) & 1U) << 5) | ((instr >> 12) & 0x1fU);
		unsigned nlanes = scalar ? 1U : ((instr & (1U << 30)) != 0 ? 8U : 4U);
		uint16_t lanes[8] = { 0 };

		for (unsigned i = 0; i < nlanes; i++) {
			uint16_t va = vreg_h(context, rn, i);

			if (scalar && key == 0x3f) {                        /* FRECPX Hd, Hn */
				fp16_u_t ua = fp16_unpack(va, fz16);

				if (ua.nan) {
					lanes[0] = fp16_quiet_nan(va, 0, 0, dn);
				} else if (ua.inf) {
					lanes[0] = (uint16_t)((unsigned)ua.sign << 15);
				} else if (ua.zero) {
					lanes[0] = (uint16_t)(((unsigned)ua.sign << 15) | 0x7bffU);
				} else {
					int nexp = -1 - ua.exp;

					if (nexp < -14) {
						lanes[0] = (uint16_t)((unsigned)ua.sign << 15);
					} else {
						lanes[0] = (uint16_t)(((unsigned)ua.sign << 15) | ((unsigned)(nexp + 15) << 10));
					}
				}
			} else if (!fp16_2misc_lane(key, va, &lanes[i], rmode, fz16, dn)) {
				return false;
			}
		}
		*kind = EMU_FP16;
		set_vreg_h_lanes(context, rd, lanes);
		set_saved_state_pc(ss, get_saved_state_pc(ss) + 4);
		return true;
	}
	return false;
}

static bool
emulate(arm_context_t *context, uint32_t instr, unsigned *kind)
{
	arm_saved_state_t *ss = &context->ss;
	uint64_t pc = get_saved_state_pc(ss);
	unsigned rd = instr & 31, rn = (instr >> 5) & 31, rm = (instr >> 16) & 31;

	if ((instr & 0xfffffbffU) == 0xd65f0bffU) {                     /* RETAA, RETAB */
		*kind = EMU_RET;
		set_saved_state_pc(ss, get_saved_state_reg(ss, 30));
		return true;
	}
	if ((instr & 0xfffff800U) == 0xd71f0800U || (instr & 0xfffff81fU) == 0xd61f081fU) {     /* BRAA/BRAB, BRAAZ/BRABZ */
		*kind = EMU_BR;
		set_saved_state_pc(ss, xreg(ss, rn, false));
		return true;
	}
	if ((instr & 0xfffff800U) == 0xd73f0800U || (instr & 0xfffff81fU) == 0xd63f081fU) {     /* BLRAA/BLRAB, BLRAAZ/BLRABZ */
		uint64_t target = xreg(ss, rn, false);

		*kind = EMU_BLR;
		set_saved_state_lr(ss, pc + 4);
		set_saved_state_pc(ss, target);
		return true;
	}
	/* (PACIZA..AUTDZB, opcode 8 to 15, only with Rn 31: with another register they are unallocated, as pacstrip has them) */
	if (((instr & 0xffffc000U) == 0xdac10000U && ((instr & (1U << 13)) == 0 || rn == 31)) ||
	    (instr & 0xfffffbe0U) == 0xdac143e0U) {                     /* PAC*, AUT*, XPACI/XPACD */
		*kind = EMU_PAC;
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if ((instr & 0xffe0fc00U) == 0x9ac03000U) {                     /* PACGA */
		*kind = EMU_PACGA;
		set_xreg(ss, rd, xreg(ss, rn, false) ^ xreg(ss, rm, false), false);
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if ((instr & 0xff200400U) == 0xf8200400U) {                     /* LDRAA, LDRAB */
		int64_t offset = (int64_t)((uint64_t)(((instr >> 12) & 0x1ff) | ((instr >> 13) & 0x200)) << 54) >> 51;
		uint64_t address = xreg(ss, rn, true) + (uint64_t)offset, value;

		*kind = EMU_LDRA;
		if (user_load((user_addr_t)address, &value, sizeof(value)) != 0) {
			return false;                   /* (a bad address: the undefined instruction stands) */
		}
		if (instr & (1U << 11)) {
			set_xreg(ss, rn, address, true);
		}
		set_xreg(ss, rd, value, false);
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if ((instr & 0x3f200c00U) == 0x19000000U) {                     /* LDAPUR*, STLUR* */
		unsigned size = 1U << (instr >> 30), opc = (instr >> 22) & 3;
		int64_t offset = (int64_t)((uint64_t)((instr >> 12) & 0x1ff) << 55) >> 55;
		uint64_t address = xreg(ss, rn, true) + (uint64_t)offset, value = 0;

		*kind = EMU_RCPC2;
		if (opc == 0) {                                         /* STLUR: release, then the store */
			value = xreg(ss, rd, false);
			__builtin_arm_dmb(0xb);                         /* DMB ISH */
			if (user_store((user_addr_t)address, value, size) != 0) {
				return false;
			}
		} else {
			if ((size == 8 && opc != 1) || (size == 4 && opc == 3)) {
				return false;                           /* (unallocated) */
			}
			if (user_load((user_addr_t)address, &value, size) != 0) {
				return false;
			}
			__builtin_arm_dmb(0x9);                         /* DMB ISHLD: acquire */
			if (opc >= 2 && size < 8) {                     /* LDAPURS*: sign-extended */
				value = sign_extend(value, size * 8);
				if (opc == 3) {
					value &= 0xffffffffULL;         /* (to a W register) */
				}
			}
			set_xreg(ss, rd, value, false);
		}
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if ((instr & 0x3ffffc00U) == 0x38bfc000U) {                     /* LDAPR, LDAPRB, LDAPRH (LRCPC) */
		unsigned size = 1U << (instr >> 30);
		uint64_t address = xreg(ss, rn, true), value = 0;

		*kind = EMU_LDAPR;
		if (user_load((user_addr_t)address, &value, size) != 0) {
			return false;
		}
		__builtin_arm_dmb(0x9);
		set_xreg(ss, rd, value & mask_for(size), false);
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if ((instr & 0x3f200c00U) == 0x38200000U) {                     /* LDADD*..LDUMIN*, SWP* (LSE) */
		return emulate_lse_mem(ss, instr, kind);
	}
	if ((instr & 0x3fa07c00U) == 0x08a07c00U) {                     /* CAS, CASA, CASL, CASAL (LSE) */
		return emulate_cas(ss, instr, kind);
	}
	if ((instr & 0xbfa07c00U) == 0x08207c00U) {                     /* CASP, CASPA, CASPL, CASPAL (LSE) */
		return emulate_casp(ss, instr, kind);
	}
	if ((instr & 0xfffffc00U) == 0x1e7e0000U) {                     /* FJCVTZS Wd, Dn */
		uint64_t bits;
		bool exact;
		uint32_t result;

		*kind = EMU_FJCVTZS;
		__builtin_memcpy(&bits, &context->ns.ns_64.v.q[rn], sizeof(bits));
		result = js_int32(bits, &exact);
		set_xreg(ss, rd, result, false);
		set_saved_state_cpsr(ss, (get_saved_state_cpsr(ss) & ~0xf0000000U) | (exact ? 0x40000000U : 0));
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	if (instr == 0xd50330ffU) {                                     /* SB */
		*kind = EMU_SB;
		set_saved_state_pc(ss, pc + 4);
		return true;
	}
	return emulate_fp16(context, instr, kind);
}

bool
hakios_a64emu(arm_context_t *context)
{
	arm_saved_state_t *ss = &context->ss;
	uint64_t pc;
	uint32_t instr;
	unsigned kind = EMU_KINDS;

	if (!PSR64_IS_USER64(get_saved_state_cpsr(ss))) {
		return false;
	}
	pc = get_saved_state_pc(ss);
	if (copyin((user_addr_t)pc, &instr, sizeof(instr)) != 0 || !emulate(context, instr, &kind)) {
		return false;
	}
	if (kind < EMU_KINDS) {
		uint64_t n = os_atomic_inc_orig(&emu_count[kind], relaxed);

		if (n < 3 || n == 1000 || n == 1000000) {
			printf("a64emu: pid %d: %s (%#x) at %#llx, %llu so far\n", task_pid(current_task()), emu_names[kind], instr,
			    (unsigned long long)pc, (unsigned long long)n + 1);
		}
	}
	return true;
}
