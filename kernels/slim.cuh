// Four warps per CTA reduce overprovisioning for small groups.
N2_MOE_GROUPED(n2_moe_gu_compact8, 8, 4, 4, false)
N2_MOE_GROUPED(n2_moe_dn_compact8, 8, 4, 2, true)
