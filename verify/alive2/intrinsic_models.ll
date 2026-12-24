; verify/alive2/intrinsic_models.ll
;
; Pure, loop-unrolled, bit-exact LLVM IR models for opaque vendor intrinsics
; (@llvm.x86.* and @llvm.aarch64.* plus @llvm.masked.compressstore.v16i32 and
; @llvm.roundeven.v2f64) emitted by Clang across port.h, decode.h, and vmath.h.
;
; Every model uses only fundamental LLVM IR operations and standard math/bit
; intrinsics natively supported by Alive2 (alive-tv), and is marked `alwaysinline`
; so `opt -passes=always-inline` substitutes the bit-exact semantics directly at
; every call site prior to translation validation.
;
; Independently validated against Apple Silicon ARM64 NEON hardware instructions
; and independent scalar C11 bit-level specifications by validate_intrinsic_models.c.

declare i8 @llvm.ctpop.i8(i8) nounwind readnone speculatable willreturn
declare i8 @llvm.cttz.i8(i8, i1 immarg) nounwind readnone speculatable willreturn
declare <8 x i8> @llvm.ctpop.v8i8(<8 x i8>) nounwind readnone speculatable willreturn
declare <16 x i8> @llvm.ctpop.v16i8(<16 x i8>) nounwind readnone speculatable willreturn
declare i32 @llvm.umax.i32(i32, i32) nounwind readnone speculatable willreturn
declare i32 @llvm.umin.i32(i32, i32) nounwind readnone speculatable willreturn
declare <4 x double> @llvm.rint.v4f64(<4 x double>) nounwind readnone speculatable willreturn
declare <4 x double> @llvm.floor.v4f64(<4 x double>) nounwind readnone speculatable willreturn
declare <4 x double> @llvm.ceil.v4f64(<4 x double>) nounwind readnone speculatable willreturn
declare <4 x double> @llvm.trunc.v4f64(<4 x double>) nounwind readnone speculatable willreturn
declare <8 x double> @llvm.rint.v8f64(<8 x double>) nounwind readnone speculatable willreturn
declare <8 x double> @llvm.floor.v8f64(<8 x double>) nounwind readnone speculatable willreturn
declare <8 x double> @llvm.ceil.v8f64(<8 x double>) nounwind readnone speculatable willreturn
declare <8 x double> @llvm.trunc.v8f64(<8 x double>) nounwind readnone speculatable willreturn
declare <2 x double> @llvm.rint.v2f64(<2 x double>) nounwind readnone speculatable willreturn

; =============================================================================
; 1. x86 BMI2: @llvm.x86.bmi.pdep.64(i64, i64) -> i64
; =============================================================================

define i64 @model_llvm_x86_bmi_pdep_64(i64 %val, i64 %mask) alwaysinline nounwind {
entry:
  %nz_v0 = icmp ne i64 %val, 0
  %nz_m0 = icmp ne i64 %mask, 0
  %go0 = and i1 %nz_v0, %nz_m0
  br i1 %go0, label %loop, label %exit

loop:
  %v = phi i64 [ %val, %entry ], [ %v_next, %loop ]
  %r = phi i64 [ 0, %entry ], [ %r_next, %loop ]
  %m = phi i64 [ %mask, %entry ], [ %m_next, %loop ]
  %neg_m = sub i64 0, %m
  %lsb = and i64 %m, %neg_m
  %bit0 = and i64 %v, 1
  %has_bit = icmp eq i64 %bit0, 0
  %dep = select i1 %has_bit, i64 0, i64 %lsb
  %r_next = or i64 %dep, %r
  %m_next = xor i64 %lsb, %m
  %v_next = lshr i64 %v, 1
  %more_v = icmp ugt i64 %v, 1
  %more_m = icmp ne i64 %lsb, %m
  %cont = select i1 %more_v, i1 %more_m, i1 false
  br i1 %cont, label %loop, label %exit

exit:
  %res = phi i64 [ 0, %entry ], [ %r_next, %loop ]
  ret i64 %res
}

; =============================================================================
; 2. AVX-512 Compress (Register & Memory):
;    @llvm.x86.avx512.mask.compress.v16i32(<16 x i32>, <16 x i32>, <16 x i1>)
;    @llvm.masked.compressstore.v16i32(<16 x i32>, ptr, <16 x i1>)
;    @llvm.x86.avx512.mask.compress.store.d.512(ptr, <16 x i32>, i16)
; =============================================================================

define <16 x i32> @model_llvm_x86_avx512_mask_compress_v16i32(<16 x i32> %a, <16 x i32> %src, <16 x i1> %k) alwaysinline nounwind {
entry:
  %km = bitcast <16 x i1> %k to i16
  %a00 = extractelement <16 x i32> %a, i32 0
  %b00 = and i16 %km, 1
  %k00 = icmp ne i16 %b00, 0
  %i00 = insertelement <16 x i32> %src, i32 %a00, i32 0
  %v01 = select i1 %k00, <16 x i32> %i00, <16 x i32> %src
  %c01 = zext i1 %k00 to i32

  %a01 = extractelement <16 x i32> %a, i32 1
  %b01 = and i16 %km, 2
  %k01 = icmp ne i16 %b01, 0
  %i01 = insertelement <16 x i32> %v01, i32 %a01, i32 %c01
  %v02 = select i1 %k01, <16 x i32> %i01, <16 x i32> %v01
  %z01 = zext i1 %k01 to i32
  %c02 = add nuw nsw i32 %c01, %z01

  %a02 = extractelement <16 x i32> %a, i32 2
  %b02 = and i16 %km, 4
  %k02 = icmp ne i16 %b02, 0
  %i02 = insertelement <16 x i32> %v02, i32 %a02, i32 %c02
  %v03 = select i1 %k02, <16 x i32> %i02, <16 x i32> %v02
  %z02 = zext i1 %k02 to i32
  %c03 = add nuw nsw i32 %c02, %z02

  %a03 = extractelement <16 x i32> %a, i32 3
  %b03 = and i16 %km, 8
  %k03 = icmp ne i16 %b03, 0
  %i03 = insertelement <16 x i32> %v03, i32 %a03, i32 %c03
  %v04 = select i1 %k03, <16 x i32> %i03, <16 x i32> %v03
  %z03 = zext i1 %k03 to i32
  %c04 = add nuw nsw i32 %c03, %z03

  %a04 = extractelement <16 x i32> %a, i32 4
  %b04 = and i16 %km, 16
  %k04 = icmp ne i16 %b04, 0
  %i04 = insertelement <16 x i32> %v04, i32 %a04, i32 %c04
  %v05 = select i1 %k04, <16 x i32> %i04, <16 x i32> %v04
  %z04 = zext i1 %k04 to i32
  %c05 = add nuw nsw i32 %c04, %z04

  %a05 = extractelement <16 x i32> %a, i32 5
  %b05 = and i16 %km, 32
  %k05 = icmp ne i16 %b05, 0
  %i05 = insertelement <16 x i32> %v05, i32 %a05, i32 %c05
  %v06 = select i1 %k05, <16 x i32> %i05, <16 x i32> %v05
  %z05 = zext i1 %k05 to i32
  %c06 = add nuw nsw i32 %c05, %z05

  %a06 = extractelement <16 x i32> %a, i32 6
  %b06 = and i16 %km, 64
  %k06 = icmp ne i16 %b06, 0
  %i06 = insertelement <16 x i32> %v06, i32 %a06, i32 %c06
  %v07 = select i1 %k06, <16 x i32> %i06, <16 x i32> %v06
  %z06 = zext i1 %k06 to i32
  %c07 = add nuw nsw i32 %c06, %z06

  %a07 = extractelement <16 x i32> %a, i32 7
  %b07 = and i16 %km, 128
  %k07 = icmp ne i16 %b07, 0
  %i07 = insertelement <16 x i32> %v07, i32 %a07, i32 %c07
  %v08 = select i1 %k07, <16 x i32> %i07, <16 x i32> %v07
  %z07 = zext i1 %k07 to i32
  %c08 = add nuw nsw i32 %c07, %z07

  %a08 = extractelement <16 x i32> %a, i32 8
  %b08 = and i16 %km, 256
  %k08 = icmp ne i16 %b08, 0
  %i08 = insertelement <16 x i32> %v08, i32 %a08, i32 %c08
  %v09 = select i1 %k08, <16 x i32> %i08, <16 x i32> %v08
  %z08 = zext i1 %k08 to i32
  %c09 = add nuw nsw i32 %c08, %z08

  %a09 = extractelement <16 x i32> %a, i32 9
  %b09 = and i16 %km, 512
  %k09 = icmp ne i16 %b09, 0
  %i09 = insertelement <16 x i32> %v09, i32 %a09, i32 %c09
  %v10 = select i1 %k09, <16 x i32> %i09, <16 x i32> %v09
  %z09 = zext i1 %k09 to i32
  %c10 = add nuw nsw i32 %c09, %z09

  %a10 = extractelement <16 x i32> %a, i32 10
  %b10 = and i16 %km, 1024
  %k10 = icmp ne i16 %b10, 0
  %i10 = insertelement <16 x i32> %v10, i32 %a10, i32 %c10
  %v11 = select i1 %k10, <16 x i32> %i10, <16 x i32> %v10
  %z10 = zext i1 %k10 to i32
  %c11 = add nuw nsw i32 %c10, %z10

  %a11 = extractelement <16 x i32> %a, i32 11
  %b11 = and i16 %km, 2048
  %k11 = icmp ne i16 %b11, 0
  %i11 = insertelement <16 x i32> %v11, i32 %a11, i32 %c11
  %v12 = select i1 %k11, <16 x i32> %i11, <16 x i32> %v11
  %z11 = zext i1 %k11 to i32
  %c12 = add nuw nsw i32 %c11, %z11

  %a12 = extractelement <16 x i32> %a, i32 12
  %b12 = and i16 %km, 4096
  %k12 = icmp ne i16 %b12, 0
  %i12 = insertelement <16 x i32> %v12, i32 %a12, i32 %c12
  %v13 = select i1 %k12, <16 x i32> %i12, <16 x i32> %v12
  %z12 = zext i1 %k12 to i32
  %c13 = add nuw nsw i32 %c12, %z12

  %a13 = extractelement <16 x i32> %a, i32 13
  %b13 = and i16 %km, 8192
  %k13 = icmp ne i16 %b13, 0
  %i13 = insertelement <16 x i32> %v13, i32 %a13, i32 %c13
  %v14 = select i1 %k13, <16 x i32> %i13, <16 x i32> %v13
  %z13 = zext i1 %k13 to i32
  %c14 = add nuw nsw i32 %c13, %z13

  %a14 = extractelement <16 x i32> %a, i32 14
  %b14 = and i16 %km, 16384
  %k14 = icmp ne i16 %b14, 0
  %i14 = insertelement <16 x i32> %v14, i32 %a14, i32 %c14
  %v15 = select i1 %k14, <16 x i32> %i14, <16 x i32> %v14
  %z14 = zext i1 %k14 to i32
  %c15 = add nuw nsw i32 %c14, %z14

  %a15 = extractelement <16 x i32> %a, i32 15
  %b15 = and i16 %km, -32768
  %k15 = icmp ne i16 %b15, 0
  %i15 = insertelement <16 x i32> %v15, i32 %a15, i32 %c15
  %v16 = select i1 %k15, <16 x i32> %i15, <16 x i32> %v15
  ret <16 x i32> %v16
}

define void @model_llvm_masked_compressstore_v16i32(<16 x i32> %a, ptr %p, <16 x i1> %k) alwaysinline nounwind {
entry:
  %km = bitcast <16 x i1> %k to i16
  %b00 = and i16 %km, 1
  %k00 = icmp ne i16 %b00, 0
  br i1 %k00, label %st00, label %nx00
st00:
  %a00 = extractelement <16 x i32> %a, i32 0
  store i32 %a00, ptr %p, align 1
  br label %nx00
nx00:
  %c01 = phi i64 [ 1, %st00 ], [ 0, %entry ]
  %b01 = and i16 %km, 2
  %k01 = icmp ne i16 %b01, 0
  br i1 %k01, label %st01, label %nx01
st01:
  %a01 = extractelement <16 x i32> %a, i32 1
  %p01 = getelementptr i32, ptr %p, i64 %c01
  store i32 %a01, ptr %p01, align 1
  %i01 = add nuw nsw i64 %c01, 1
  br label %nx01
nx01:
  %c02 = phi i64 [ %i01, %st01 ], [ %c01, %nx00 ]
  %b02 = and i16 %km, 4
  %k02 = icmp ne i16 %b02, 0
  br i1 %k02, label %st02, label %nx02
st02:
  %a02 = extractelement <16 x i32> %a, i32 2
  %p02 = getelementptr i32, ptr %p, i64 %c02
  store i32 %a02, ptr %p02, align 1
  %i02 = add nuw nsw i64 %c02, 1
  br label %nx02
nx02:
  %c03 = phi i64 [ %i02, %st02 ], [ %c02, %nx01 ]
  %b03 = and i16 %km, 8
  %k03 = icmp ne i16 %b03, 0
  br i1 %k03, label %st03, label %nx03
st03:
  %a03 = extractelement <16 x i32> %a, i32 3
  %p03 = getelementptr i32, ptr %p, i64 %c03
  store i32 %a03, ptr %p03, align 1
  %i03 = add nuw nsw i64 %c03, 1
  br label %nx03
nx03:
  %c04 = phi i64 [ %i03, %st03 ], [ %c03, %nx02 ]
  %b04 = and i16 %km, 16
  %k04 = icmp ne i16 %b04, 0
  br i1 %k04, label %st04, label %nx04
st04:
  %a04 = extractelement <16 x i32> %a, i32 4
  %p04 = getelementptr i32, ptr %p, i64 %c04
  store i32 %a04, ptr %p04, align 1
  %i04 = add nuw nsw i64 %c04, 1
  br label %nx04
nx04:
  %c05 = phi i64 [ %i04, %st04 ], [ %c04, %nx03 ]
  %b05 = and i16 %km, 32
  %k05 = icmp ne i16 %b05, 0
  br i1 %k05, label %st05, label %nx05
st05:
  %a05 = extractelement <16 x i32> %a, i32 5
  %p05 = getelementptr i32, ptr %p, i64 %c05
  store i32 %a05, ptr %p05, align 1
  %i05 = add nuw nsw i64 %c05, 1
  br label %nx05
nx05:
  %c06 = phi i64 [ %i05, %st05 ], [ %c05, %nx04 ]
  %b06 = and i16 %km, 64
  %k06 = icmp ne i16 %b06, 0
  br i1 %k06, label %st06, label %nx06
st06:
  %a06 = extractelement <16 x i32> %a, i32 6
  %p06 = getelementptr i32, ptr %p, i64 %c06
  store i32 %a06, ptr %p06, align 1
  %i06 = add nuw nsw i64 %c06, 1
  br label %nx06
nx06:
  %c07 = phi i64 [ %i06, %st06 ], [ %c06, %nx05 ]
  %b07 = and i16 %km, 128
  %k07 = icmp ne i16 %b07, 0
  br i1 %k07, label %st07, label %nx07
st07:
  %a07 = extractelement <16 x i32> %a, i32 7
  %p07 = getelementptr i32, ptr %p, i64 %c07
  store i32 %a07, ptr %p07, align 1
  %i07 = add nuw nsw i64 %c07, 1
  br label %nx07
nx07:
  %c08 = phi i64 [ %i07, %st07 ], [ %c07, %nx06 ]
  %b08 = and i16 %km, 256
  %k08 = icmp ne i16 %b08, 0
  br i1 %k08, label %st08, label %nx08
st08:
  %a08 = extractelement <16 x i32> %a, i32 8
  %p08 = getelementptr i32, ptr %p, i64 %c08
  store i32 %a08, ptr %p08, align 1
  %i08 = add nuw nsw i64 %c08, 1
  br label %nx08
nx08:
  %c09 = phi i64 [ %i08, %st08 ], [ %c08, %nx07 ]
  %b09 = and i16 %km, 512
  %k09 = icmp ne i16 %b09, 0
  br i1 %k09, label %st09, label %nx09
st09:
  %a09 = extractelement <16 x i32> %a, i32 9
  %p09 = getelementptr i32, ptr %p, i64 %c09
  store i32 %a09, ptr %p09, align 1
  %i09 = add nuw nsw i64 %c09, 1
  br label %nx09
nx09:
  %c10 = phi i64 [ %i09, %st09 ], [ %c09, %nx08 ]
  %b10 = and i16 %km, 1024
  %k10 = icmp ne i16 %b10, 0
  br i1 %k10, label %st10, label %nx10
st10:
  %a10 = extractelement <16 x i32> %a, i32 10
  %p10 = getelementptr i32, ptr %p, i64 %c10
  store i32 %a10, ptr %p10, align 1
  %i10 = add nuw nsw i64 %c10, 1
  br label %nx10
nx10:
  %c11 = phi i64 [ %i10, %st10 ], [ %c10, %nx09 ]
  %b11 = and i16 %km, 2048
  %k11 = icmp ne i16 %b11, 0
  br i1 %k11, label %st11, label %nx11
st11:
  %a11 = extractelement <16 x i32> %a, i32 11
  %p11 = getelementptr i32, ptr %p, i64 %c11
  store i32 %a11, ptr %p11, align 1
  %i11 = add nuw nsw i64 %c11, 1
  br label %nx11
nx11:
  %c12 = phi i64 [ %i11, %st11 ], [ %c11, %nx10 ]
  %b12 = and i16 %km, 4096
  %k12 = icmp ne i16 %b12, 0
  br i1 %k12, label %st12, label %nx12
st12:
  %a12 = extractelement <16 x i32> %a, i32 12
  %p12 = getelementptr i32, ptr %p, i64 %c12
  store i32 %a12, ptr %p12, align 1
  %i12 = add nuw nsw i64 %c12, 1
  br label %nx12
nx12:
  %c13 = phi i64 [ %i12, %st12 ], [ %c12, %nx11 ]
  %b13 = and i16 %km, 8192
  %k13 = icmp ne i16 %b13, 0
  br i1 %k13, label %st13, label %nx13
st13:
  %a13 = extractelement <16 x i32> %a, i32 13
  %p13 = getelementptr i32, ptr %p, i64 %c13
  store i32 %a13, ptr %p13, align 1
  %i13 = add nuw nsw i64 %c13, 1
  br label %nx13
nx13:
  %c14 = phi i64 [ %i13, %st13 ], [ %c13, %nx12 ]
  %b14 = and i16 %km, 16384
  %k14 = icmp ne i16 %b14, 0
  br i1 %k14, label %st14, label %nx14
st14:
  %a14 = extractelement <16 x i32> %a, i32 14
  %p14 = getelementptr i32, ptr %p, i64 %c14
  store i32 %a14, ptr %p14, align 1
  %i14 = add nuw nsw i64 %c14, 1
  br label %nx14
nx14:
  %c15 = phi i64 [ %i14, %st14 ], [ %c14, %nx13 ]
  %b15 = and i16 %km, -32768
  %k15 = icmp ne i16 %b15, 0
  br i1 %k15, label %st15, label %nx15
st15:
  %a15 = extractelement <16 x i32> %a, i32 15
  %p15 = getelementptr i32, ptr %p, i64 %c15
  store i32 %a15, ptr %p15, align 1
  br label %nx15
nx15:
  ret void
}

define void @model_llvm_x86_avx512_mask_compress_store_d_512(ptr %p, <16 x i32> %a, i16 %k_i16) alwaysinline nounwind {
entry:
  %k = bitcast i16 %k_i16 to <16 x i1>
  call void @model_llvm_masked_compressstore_v16i32(<16 x i32> %a, ptr %p, <16 x i1> %k)
  ret void
}

define void @model_llvm_masked_store_v16i32_p0(<16 x i32> %a, ptr %p, i32 %align_imm, <16 x i1> %k) alwaysinline nounwind {
entry:
  %km = bitcast <16 x i1> %k to i16
  %b00 = and i16 %km, 1
  %k00 = icmp ne i16 %b00, 0
  br i1 %k00, label %st00, label %nx00
st00:
  %a00 = extractelement <16 x i32> %a, i32 0
  store i32 %a00, ptr %p, align 1
  br label %nx00
nx00:
  %b01 = and i16 %km, 2
  %k01 = icmp ne i16 %b01, 0
  br i1 %k01, label %st01, label %nx01
st01:
  %a01 = extractelement <16 x i32> %a, i32 1
  %p01 = getelementptr i32, ptr %p, i64 1
  store i32 %a01, ptr %p01, align 1
  br label %nx01
nx01:
  %b02 = and i16 %km, 4
  %k02 = icmp ne i16 %b02, 0
  br i1 %k02, label %st02, label %nx02
st02:
  %a02 = extractelement <16 x i32> %a, i32 2
  %p02 = getelementptr i32, ptr %p, i64 2
  store i32 %a02, ptr %p02, align 1
  br label %nx02
nx02:
  %b03 = and i16 %km, 8
  %k03 = icmp ne i16 %b03, 0
  br i1 %k03, label %st03, label %nx03
st03:
  %a03 = extractelement <16 x i32> %a, i32 3
  %p03 = getelementptr i32, ptr %p, i64 3
  store i32 %a03, ptr %p03, align 1
  br label %nx03
nx03:
  %b04 = and i16 %km, 16
  %k04 = icmp ne i16 %b04, 0
  br i1 %k04, label %st04, label %nx04
st04:
  %a04 = extractelement <16 x i32> %a, i32 4
  %p04 = getelementptr i32, ptr %p, i64 4
  store i32 %a04, ptr %p04, align 1
  br label %nx04
nx04:
  %b05 = and i16 %km, 32
  %k05 = icmp ne i16 %b05, 0
  br i1 %k05, label %st05, label %nx05
st05:
  %a05 = extractelement <16 x i32> %a, i32 5
  %p05 = getelementptr i32, ptr %p, i64 5
  store i32 %a05, ptr %p05, align 1
  br label %nx05
nx05:
  %b06 = and i16 %km, 64
  %k06 = icmp ne i16 %b06, 0
  br i1 %k06, label %st06, label %nx06
st06:
  %a06 = extractelement <16 x i32> %a, i32 6
  %p06 = getelementptr i32, ptr %p, i64 6
  store i32 %a06, ptr %p06, align 1
  br label %nx06
nx06:
  %b07 = and i16 %km, 128
  %k07 = icmp ne i16 %b07, 0
  br i1 %k07, label %st07, label %nx07
st07:
  %a07 = extractelement <16 x i32> %a, i32 7
  %p07 = getelementptr i32, ptr %p, i64 7
  store i32 %a07, ptr %p07, align 1
  br label %nx07
nx07:
  %b08 = and i16 %km, 256
  %k08 = icmp ne i16 %b08, 0
  br i1 %k08, label %st08, label %nx08
st08:
  %a08 = extractelement <16 x i32> %a, i32 8
  %p08 = getelementptr i32, ptr %p, i64 8
  store i32 %a08, ptr %p08, align 1
  br label %nx08
nx08:
  %b09 = and i16 %km, 512
  %k09 = icmp ne i16 %b09, 0
  br i1 %k09, label %st09, label %nx09
st09:
  %a09 = extractelement <16 x i32> %a, i32 9
  %p09 = getelementptr i32, ptr %p, i64 9
  store i32 %a09, ptr %p09, align 1
  br label %nx09
nx09:
  %b10 = and i16 %km, 1024
  %k10 = icmp ne i16 %b10, 0
  br i1 %k10, label %st10, label %nx10
st10:
  %a10 = extractelement <16 x i32> %a, i32 10
  %p10 = getelementptr i32, ptr %p, i64 10
  store i32 %a10, ptr %p10, align 1
  br label %nx10
nx10:
  %b11 = and i16 %km, 2048
  %k11 = icmp ne i16 %b11, 0
  br i1 %k11, label %st11, label %nx11
st11:
  %a11 = extractelement <16 x i32> %a, i32 11
  %p11 = getelementptr i32, ptr %p, i64 11
  store i32 %a11, ptr %p11, align 1
  br label %nx11
nx11:
  %b12 = and i16 %km, 4096
  %k12 = icmp ne i16 %b12, 0
  br i1 %k12, label %st12, label %nx12
st12:
  %a12 = extractelement <16 x i32> %a, i32 12
  %p12 = getelementptr i32, ptr %p, i64 12
  store i32 %a12, ptr %p12, align 1
  br label %nx12
nx12:
  %b13 = and i16 %km, 8192
  %k13 = icmp ne i16 %b13, 0
  br i1 %k13, label %st13, label %nx13
st13:
  %a13 = extractelement <16 x i32> %a, i32 13
  %p13 = getelementptr i32, ptr %p, i64 13
  store i32 %a13, ptr %p13, align 1
  br label %nx13
nx13:
  %b14 = and i16 %km, 16384
  %k14 = icmp ne i16 %b14, 0
  br i1 %k14, label %st14, label %nx14
st14:
  %a14 = extractelement <16 x i32> %a, i32 14
  %p14 = getelementptr i32, ptr %p, i64 14
  store i32 %a14, ptr %p14, align 1
  br label %nx14
nx14:
  %b15 = and i16 %km, -32768
  %k15 = icmp ne i16 %b15, 0
  br i1 %k15, label %st15, label %nx15
st15:
  %a15 = extractelement <16 x i32> %a, i32 15
  %p15 = getelementptr i32, ptr %p, i64 15
  store i32 %a15, ptr %p15, align 1
  br label %nx15
nx15:
  ret void
}

define void @model_llvm_masked_store_v16i32(<16 x i32> %a, ptr %p, i32 %align_imm, <16 x i1> %k) alwaysinline nounwind {
entry:
  call void @model_llvm_masked_store_v16i32_p0(<16 x i32> %a, ptr %p, i32 %align_imm, <16 x i1> %k)
  ret void
}

define <16 x i32> @model_llvm_masked_load_v16i32_p0(ptr %p, i32 %align_imm, <16 x i1> %k, <16 x i32> %passthru) alwaysinline nounwind {
entry:
  %km = bitcast <16 x i1> %k to i16
  %b00 = and i16 %km, 1
  %k00 = icmp ne i16 %b00, 0
  br i1 %k00, label %ld00, label %nx00
ld00:
  %x00 = load i32, ptr %p, align 1
  %i00 = insertelement <16 x i32> %passthru, i32 %x00, i32 0
  br label %nx00
nx00:
  %v01 = phi <16 x i32> [ %i00, %ld00 ], [ %passthru, %entry ]
  %b01 = and i16 %km, 2
  %k01 = icmp ne i16 %b01, 0
  br i1 %k01, label %ld01, label %nx01
ld01:
  %p01 = getelementptr i32, ptr %p, i64 1
  %x01 = load i32, ptr %p01, align 1
  %i01 = insertelement <16 x i32> %v01, i32 %x01, i32 1
  br label %nx01
nx01:
  %v02 = phi <16 x i32> [ %i01, %ld01 ], [ %v01, %nx00 ]
  %b02 = and i16 %km, 4
  %k02 = icmp ne i16 %b02, 0
  br i1 %k02, label %ld02, label %nx02
ld02:
  %p02 = getelementptr i32, ptr %p, i64 2
  %x02 = load i32, ptr %p02, align 1
  %i02 = insertelement <16 x i32> %v02, i32 %x02, i32 2
  br label %nx02
nx02:
  %v03 = phi <16 x i32> [ %i02, %ld02 ], [ %v02, %nx01 ]
  %b03 = and i16 %km, 8
  %k03 = icmp ne i16 %b03, 0
  br i1 %k03, label %ld03, label %nx03
ld03:
  %p03 = getelementptr i32, ptr %p, i64 3
  %x03 = load i32, ptr %p03, align 1
  %i03 = insertelement <16 x i32> %v03, i32 %x03, i32 3
  br label %nx03
nx03:
  %v04 = phi <16 x i32> [ %i03, %ld03 ], [ %v03, %nx02 ]
  %b04 = and i16 %km, 16
  %k04 = icmp ne i16 %b04, 0
  br i1 %k04, label %ld04, label %nx04
ld04:
  %p04 = getelementptr i32, ptr %p, i64 4
  %x04 = load i32, ptr %p04, align 1
  %i04 = insertelement <16 x i32> %v04, i32 %x04, i32 4
  br label %nx04
nx04:
  %v05 = phi <16 x i32> [ %i04, %ld04 ], [ %v04, %nx03 ]
  %b05 = and i16 %km, 32
  %k05 = icmp ne i16 %b05, 0
  br i1 %k05, label %ld05, label %nx05
ld05:
  %p05 = getelementptr i32, ptr %p, i64 5
  %x05 = load i32, ptr %p05, align 1
  %i05 = insertelement <16 x i32> %v05, i32 %x05, i32 5
  br label %nx05
nx05:
  %v06 = phi <16 x i32> [ %i05, %ld05 ], [ %v05, %nx04 ]
  %b06 = and i16 %km, 64
  %k06 = icmp ne i16 %b06, 0
  br i1 %k06, label %ld06, label %nx06
ld06:
  %p06 = getelementptr i32, ptr %p, i64 6
  %x06 = load i32, ptr %p06, align 1
  %i06 = insertelement <16 x i32> %v06, i32 %x06, i32 6
  br label %nx06
nx06:
  %v07 = phi <16 x i32> [ %i06, %ld06 ], [ %v06, %nx05 ]
  %b07 = and i16 %km, 128
  %k07 = icmp ne i16 %b07, 0
  br i1 %k07, label %ld07, label %nx07
ld07:
  %p07 = getelementptr i32, ptr %p, i64 7
  %x07 = load i32, ptr %p07, align 1
  %i07 = insertelement <16 x i32> %v07, i32 %x07, i32 7
  br label %nx07
nx07:
  %v08 = phi <16 x i32> [ %i07, %ld07 ], [ %v07, %nx06 ]
  %b08 = and i16 %km, 256
  %k08 = icmp ne i16 %b08, 0
  br i1 %k08, label %ld08, label %nx08
ld08:
  %p08 = getelementptr i32, ptr %p, i64 8
  %x08 = load i32, ptr %p08, align 1
  %i08 = insertelement <16 x i32> %v08, i32 %x08, i32 8
  br label %nx08
nx08:
  %v09 = phi <16 x i32> [ %i08, %ld08 ], [ %v08, %nx07 ]
  %b09 = and i16 %km, 512
  %k09 = icmp ne i16 %b09, 0
  br i1 %k09, label %ld09, label %nx09
ld09:
  %p09 = getelementptr i32, ptr %p, i64 9
  %x09 = load i32, ptr %p09, align 1
  %i09 = insertelement <16 x i32> %v09, i32 %x09, i32 9
  br label %nx09
nx09:
  %v10 = phi <16 x i32> [ %i09, %ld09 ], [ %v09, %nx08 ]
  %b10 = and i16 %km, 1024
  %k10 = icmp ne i16 %b10, 0
  br i1 %k10, label %ld10, label %nx10
ld10:
  %p10 = getelementptr i32, ptr %p, i64 10
  %x10 = load i32, ptr %p10, align 1
  %i10 = insertelement <16 x i32> %v10, i32 %x10, i32 10
  br label %nx10
nx10:
  %v11 = phi <16 x i32> [ %i10, %ld10 ], [ %v10, %nx09 ]
  %b11 = and i16 %km, 2048
  %k11 = icmp ne i16 %b11, 0
  br i1 %k11, label %ld11, label %nx11
ld11:
  %p11 = getelementptr i32, ptr %p, i64 11
  %x11 = load i32, ptr %p11, align 1
  %i11 = insertelement <16 x i32> %v11, i32 %x11, i32 11
  br label %nx11
nx11:
  %v12 = phi <16 x i32> [ %i11, %ld11 ], [ %v11, %nx10 ]
  %b12 = and i16 %km, 4096
  %k12 = icmp ne i16 %b12, 0
  br i1 %k12, label %ld12, label %nx12
ld12:
  %p12 = getelementptr i32, ptr %p, i64 12
  %x12 = load i32, ptr %p12, align 1
  %i12 = insertelement <16 x i32> %v12, i32 %x12, i32 12
  br label %nx12
nx12:
  %v13 = phi <16 x i32> [ %i12, %ld12 ], [ %v12, %nx11 ]
  %b13 = and i16 %km, 8192
  %k13 = icmp ne i16 %b13, 0
  br i1 %k13, label %ld13, label %nx13
ld13:
  %p13 = getelementptr i32, ptr %p, i64 13
  %x13 = load i32, ptr %p13, align 1
  %i13 = insertelement <16 x i32> %v13, i32 %x13, i32 13
  br label %nx13
nx13:
  %v14 = phi <16 x i32> [ %i13, %ld13 ], [ %v13, %nx12 ]
  %b14 = and i16 %km, 16384
  %k14 = icmp ne i16 %b14, 0
  br i1 %k14, label %ld14, label %nx14
ld14:
  %p14 = getelementptr i32, ptr %p, i64 14
  %x14 = load i32, ptr %p14, align 1
  %i14 = insertelement <16 x i32> %v14, i32 %x14, i32 14
  br label %nx14
nx14:
  %v15 = phi <16 x i32> [ %i14, %ld14 ], [ %v14, %nx13 ]
  %b15 = and i16 %km, -32768
  %k15 = icmp ne i16 %b15, 0
  br i1 %k15, label %ld15, label %nx15
ld15:
  %p15 = getelementptr i32, ptr %p, i64 15
  %x15 = load i32, ptr %p15, align 1
  %i15 = insertelement <16 x i32> %v15, i32 %x15, i32 15
  br label %nx15
nx15:
  %v16 = phi <16 x i32> [ %i15, %ld15 ], [ %v15, %nx14 ]
  ret <16 x i32> %v16
}

define <16 x i32> @model_llvm_masked_load_v16i32(ptr %p, i32 %align_imm, <16 x i1> %k, <16 x i32> %passthru) alwaysinline nounwind {
entry:
  %r = call <16 x i32> @model_llvm_masked_load_v16i32_p0(ptr %p, i32 %align_imm, <16 x i1> %k, <16 x i32> %passthru)
  ret <16 x i32> %r
}

; =============================================================================
; 3. x86 AVX / AVX2 / AVX-512 Shifts, Shuffles, Blends & Masks
; =============================================================================

define <8 x i32> @model_llvm_x86_avx2_psrlv_d_256(<8 x i32> %a, <8 x i32> %count) alwaysinline nounwind {
entry:
  %ok = icmp ult <8 x i32> %count, <i32 32, i32 32, i32 32, i32 32, i32 32, i32 32, i32 32, i32 32>
  %sc = select <8 x i1> %ok, <8 x i32> %count, <8 x i32> zeroinitializer
  %sh = lshr <8 x i32> %a, %sc
  %r  = select <8 x i1> %ok, <8 x i32> %sh, <8 x i32> zeroinitializer
  ret <8 x i32> %r
}

define <8 x i32> @model_llvm_x86_avx2_psll_d(<8 x i32> %a, <4 x i32> %count) alwaysinline nounwind {
entry:
  %q = bitcast <4 x i32> %count to <2 x i64>
  %c64 = extractelement <2 x i64> %q, i32 0
  %ok = icmp ult i64 %c64, 32
  %c32 = trunc i64 %c64 to i32
  %sc32 = select i1 %ok, i32 %c32, i32 0
  %ins = insertelement <8 x i32> zeroinitializer, i32 %sc32, i32 0
  %splat = shufflevector <8 x i32> %ins, <8 x i32> zeroinitializer, <8 x i32> zeroinitializer
  %sh = shl <8 x i32> %a, %splat
  %r = select i1 %ok, <8 x i32> %sh, <8 x i32> zeroinitializer
  ret <8 x i32> %r
}

define <4 x i64> @model_llvm_x86_avx2_pslli_q(<4 x i64> %a, i32 %count) alwaysinline nounwind {
entry:
  %ok = icmp ult i32 %count, 64
  %c64 = zext i32 %count to i64
  %sc = select i1 %ok, i64 %c64, i64 0
  %ins = insertelement <4 x i64> zeroinitializer, i64 %sc, i32 0
  %splat = shufflevector <4 x i64> %ins, <4 x i64> zeroinitializer, <4 x i32> zeroinitializer
  %sh = shl <4 x i64> %a, %splat
  %r = select i1 %ok, <4 x i64> %sh, <4 x i64> zeroinitializer
  ret <4 x i64> %r
}

define <4 x i64> @model_llvm_x86_avx2_psrli_q(<4 x i64> %a, i32 %count) alwaysinline nounwind {
entry:
  %ok = icmp ult i32 %count, 64
  %c64 = zext i32 %count to i64
  %sc = select i1 %ok, i64 %c64, i64 0
  %ins = insertelement <4 x i64> zeroinitializer, i64 %sc, i32 0
  %splat = shufflevector <4 x i64> %ins, <4 x i64> zeroinitializer, <4 x i32> zeroinitializer
  %sh = lshr <4 x i64> %a, %splat
  %r = select i1 %ok, <4 x i64> %sh, <4 x i64> zeroinitializer
  ret <4 x i64> %r
}

define <8 x i64> @model_llvm_x86_avx512_pslli_q_512(<8 x i64> %a, i32 %count) alwaysinline nounwind {
entry:
  %ok = icmp ult i32 %count, 64
  %c64 = zext i32 %count to i64
  %sc = select i1 %ok, i64 %c64, i64 0
  %ins = insertelement <8 x i64> zeroinitializer, i64 %sc, i32 0
  %splat = shufflevector <8 x i64> %ins, <8 x i64> zeroinitializer, <8 x i32> zeroinitializer
  %sh = shl <8 x i64> %a, %splat
  %r = select i1 %ok, <8 x i64> %sh, <8 x i64> zeroinitializer
  ret <8 x i64> %r
}

define <8 x i64> @model_llvm_x86_avx512_psrli_q_512(<8 x i64> %a, i32 %count) alwaysinline nounwind {
entry:
  %ok = icmp ult i32 %count, 64
  %c64 = zext i32 %count to i64
  %sc = select i1 %ok, i64 %c64, i64 0
  %ins = insertelement <8 x i64> zeroinitializer, i64 %sc, i32 0
  %splat = shufflevector <8 x i64> %ins, <8 x i64> zeroinitializer, <8 x i32> zeroinitializer
  %sh = lshr <8 x i64> %a, %splat
  %r = select i1 %ok, <8 x i64> %sh, <8 x i64> zeroinitializer
  ret <8 x i64> %r
}

define <16 x i32> @model_llvm_x86_avx512_pslli_d_512(<16 x i32> %a, i32 %count) alwaysinline nounwind {
entry:
  %ok = icmp ult i32 %count, 32
  %sc = select i1 %ok, i32 %count, i32 0
  %ins = insertelement <16 x i32> zeroinitializer, i32 %sc, i32 0
  %splat = shufflevector <16 x i32> %ins, <16 x i32> zeroinitializer, <16 x i32> zeroinitializer
  %sh = shl <16 x i32> %a, %splat
  %r = select i1 %ok, <16 x i32> %sh, <16 x i32> zeroinitializer
  ret <16 x i32> %r
}

define <32 x i8> @model_llvm_x86_avx2_pshuf_b(<32 x i8> %a, <32 x i8> %b) alwaysinline nounwind {
entry:
  %z = icmp slt <32 x i8> %b, zeroinitializer
  %idx = and <32 x i8> %b, <i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15, i8 15>
  %off = add nuw <32 x i8> %idx, <i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16>

  %i00 = extractelement <32 x i8> %off, i32 0
  %e00 = extractelement <32 x i8> %a, i8 %i00
  %v00 = insertelement <32 x i8> zeroinitializer, i8 %e00, i32 0
  %i01 = extractelement <32 x i8> %off, i32 1
  %e01 = extractelement <32 x i8> %a, i8 %i01
  %v01 = insertelement <32 x i8> %v00, i8 %e01, i32 1
  %i02 = extractelement <32 x i8> %off, i32 2
  %e02 = extractelement <32 x i8> %a, i8 %i02
  %v02 = insertelement <32 x i8> %v01, i8 %e02, i32 2
  %i03 = extractelement <32 x i8> %off, i32 3
  %e03 = extractelement <32 x i8> %a, i8 %i03
  %v03 = insertelement <32 x i8> %v02, i8 %e03, i32 3
  %i04 = extractelement <32 x i8> %off, i32 4
  %e04 = extractelement <32 x i8> %a, i8 %i04
  %v04 = insertelement <32 x i8> %v03, i8 %e04, i32 4
  %i05 = extractelement <32 x i8> %off, i32 5
  %e05 = extractelement <32 x i8> %a, i8 %i05
  %v05 = insertelement <32 x i8> %v04, i8 %e05, i32 5
  %i06 = extractelement <32 x i8> %off, i32 6
  %e06 = extractelement <32 x i8> %a, i8 %i06
  %v06 = insertelement <32 x i8> %v05, i8 %e06, i32 6
  %i07 = extractelement <32 x i8> %off, i32 7
  %e07 = extractelement <32 x i8> %a, i8 %i07
  %v07 = insertelement <32 x i8> %v06, i8 %e07, i32 7
  %i08 = extractelement <32 x i8> %off, i32 8
  %e08 = extractelement <32 x i8> %a, i8 %i08
  %v08 = insertelement <32 x i8> %v07, i8 %e08, i32 8
  %i09 = extractelement <32 x i8> %off, i32 9
  %e09 = extractelement <32 x i8> %a, i8 %i09
  %v09 = insertelement <32 x i8> %v08, i8 %e09, i32 9
  %i10 = extractelement <32 x i8> %off, i32 10
  %e10 = extractelement <32 x i8> %a, i8 %i10
  %v10 = insertelement <32 x i8> %v09, i8 %e10, i32 10
  %i11 = extractelement <32 x i8> %off, i32 11
  %e11 = extractelement <32 x i8> %a, i8 %i11
  %v11 = insertelement <32 x i8> %v10, i8 %e11, i32 11
  %i12 = extractelement <32 x i8> %off, i32 12
  %e12 = extractelement <32 x i8> %a, i8 %i12
  %v12 = insertelement <32 x i8> %v11, i8 %e12, i32 12
  %i13 = extractelement <32 x i8> %off, i32 13
  %e13 = extractelement <32 x i8> %a, i8 %i13
  %v13 = insertelement <32 x i8> %v12, i8 %e13, i32 13
  %i14 = extractelement <32 x i8> %off, i32 14
  %e14 = extractelement <32 x i8> %a, i8 %i14
  %v14 = insertelement <32 x i8> %v13, i8 %e14, i32 14
  %i15 = extractelement <32 x i8> %off, i32 15
  %e15 = extractelement <32 x i8> %a, i8 %i15
  %v15 = insertelement <32 x i8> %v14, i8 %e15, i32 15
  %i16 = extractelement <32 x i8> %off, i32 16
  %e16 = extractelement <32 x i8> %a, i8 %i16
  %v16 = insertelement <32 x i8> %v15, i8 %e16, i32 16
  %i17 = extractelement <32 x i8> %off, i32 17
  %e17 = extractelement <32 x i8> %a, i8 %i17
  %v17 = insertelement <32 x i8> %v16, i8 %e17, i32 17
  %i18 = extractelement <32 x i8> %off, i32 18
  %e18 = extractelement <32 x i8> %a, i8 %i18
  %v18 = insertelement <32 x i8> %v17, i8 %e18, i32 18
  %i19 = extractelement <32 x i8> %off, i32 19
  %e19 = extractelement <32 x i8> %a, i8 %i19
  %v19 = insertelement <32 x i8> %v18, i8 %e19, i32 19
  %i20 = extractelement <32 x i8> %off, i32 20
  %e20 = extractelement <32 x i8> %a, i8 %i20
  %v20 = insertelement <32 x i8> %v19, i8 %e20, i32 20
  %i21 = extractelement <32 x i8> %off, i32 21
  %e21 = extractelement <32 x i8> %a, i8 %i21
  %v21 = insertelement <32 x i8> %v20, i8 %e21, i32 21
  %i22 = extractelement <32 x i8> %off, i32 22
  %e22 = extractelement <32 x i8> %a, i8 %i22
  %v22 = insertelement <32 x i8> %v21, i8 %e22, i32 22
  %i23 = extractelement <32 x i8> %off, i32 23
  %e23 = extractelement <32 x i8> %a, i8 %i23
  %v23 = insertelement <32 x i8> %v22, i8 %e23, i32 23
  %i24 = extractelement <32 x i8> %off, i32 24
  %e24 = extractelement <32 x i8> %a, i8 %i24
  %v24 = insertelement <32 x i8> %v23, i8 %e24, i32 24
  %i25 = extractelement <32 x i8> %off, i32 25
  %e25 = extractelement <32 x i8> %a, i8 %i25
  %v25 = insertelement <32 x i8> %v24, i8 %e25, i32 25
  %i26 = extractelement <32 x i8> %off, i32 26
  %e26 = extractelement <32 x i8> %a, i8 %i26
  %v26 = insertelement <32 x i8> %v25, i8 %e26, i32 26
  %i27 = extractelement <32 x i8> %off, i32 27
  %e27 = extractelement <32 x i8> %a, i8 %i27
  %v27 = insertelement <32 x i8> %v26, i8 %e27, i32 27
  %i28 = extractelement <32 x i8> %off, i32 28
  %e28 = extractelement <32 x i8> %a, i8 %i28
  %v28 = insertelement <32 x i8> %v27, i8 %e28, i32 28
  %i29 = extractelement <32 x i8> %off, i32 29
  %e29 = extractelement <32 x i8> %a, i8 %i29
  %v29 = insertelement <32 x i8> %v28, i8 %e29, i32 29
  %i30 = extractelement <32 x i8> %off, i32 30
  %e30 = extractelement <32 x i8> %a, i8 %i30
  %v30 = insertelement <32 x i8> %v29, i8 %e30, i32 30
  %i31 = extractelement <32 x i8> %off, i32 31
  %e31 = extractelement <32 x i8> %a, i8 %i31
  %v31 = insertelement <32 x i8> %v30, i8 %e31, i32 31

  %res = select <32 x i1> %z, <32 x i8> zeroinitializer, <32 x i8> %v31
  ret <32 x i8> %res
}

define <32 x i8> @model_llvm_x86_avx2_pblendvb(<32 x i8> %a, <32 x i8> %b, <32 x i8> %mask) alwaysinline nounwind {
entry:
  %cond = icmp slt <32 x i8> %mask, zeroinitializer
  %res = select <32 x i1> %cond, <32 x i8> %b, <32 x i8> %a
  ret <32 x i8> %res
}

define <4 x double> @model_llvm_x86_avx_blendv_pd_256(<4 x double> %a, <4 x double> %b, <4 x double> %mask) alwaysinline nounwind {
entry:
  %ai = bitcast <4 x double> %a to <4 x i64>
  %bi = bitcast <4 x double> %b to <4 x i64>
  %mi = bitcast <4 x double> %mask to <4 x i64>
  %cond = icmp slt <4 x i64> %mi, zeroinitializer
  %ri = select <4 x i1> %cond, <4 x i64> %bi, <4 x i64> %ai
  %r = bitcast <4 x i64> %ri to <4 x double>
  ret <4 x double> %r
}

define i32 @model_llvm_x86_avx_ptestz_256(<4 x i64> %a, <4 x i64> %b) alwaysinline nounwind {
entry:
  %m = and <4 x i64> %a, %b
  %e0 = extractelement <4 x i64> %m, i32 0
  %e1 = extractelement <4 x i64> %m, i32 1
  %e2 = extractelement <4 x i64> %m, i32 2
  %e3 = extractelement <4 x i64> %m, i32 3
  %o01 = or i64 %e0, %e1
  %o23 = or i64 %e2, %e3
  %all = or i64 %o01, %o23
  %z = icmp eq i64 %all, 0
  %r = zext i1 %z to i32
  ret i32 %r
}

define i32 @model_llvm_x86_avx_movmsk_pd_256(<4 x double> %a) alwaysinline nounwind {
entry:
  %ai = bitcast <4 x double> %a to <4 x i64>
  %neg = icmp slt <4 x i64> %ai, zeroinitializer
  %m4 = bitcast <4 x i1> %neg to i4
  %r = zext i4 %m4 to i32
  ret i32 %r
}

define i32 @model_llvm_x86_avx_movmsk_ps_256(<8 x float> %a) alwaysinline nounwind {
entry:
  %ai = bitcast <8 x float> %a to <8 x i32>
  %neg = icmp slt <8 x i32> %ai, zeroinitializer
  %m8 = bitcast <8 x i1> %neg to i8
  %r = zext i8 %m8 to i32
  ret i32 %r
}

; =============================================================================
; 4. x86 AVX / AVX-512 IEEE-754 Min/Max, Conversions & Rounding
; =============================================================================

define <4 x double> @model_llvm_x86_avx_min_pd_256(<4 x double> %a, <4 x double> %b) alwaysinline nounwind {
entry:
  %lt = fcmp olt <4 x double> %a, %b
  %r = select <4 x i1> %lt, <4 x double> %a, <4 x double> %b
  ret <4 x double> %r
}

define <4 x double> @model_llvm_x86_avx_max_pd_256(<4 x double> %a, <4 x double> %b) alwaysinline nounwind {
entry:
  %gt = fcmp ogt <4 x double> %a, %b
  %r = select <4 x i1> %gt, <4 x double> %a, <4 x double> %b
  ret <4 x double> %r
}

define <8 x double> @model_llvm_x86_avx512_min_pd_512(<8 x double> %a, <8 x double> %b) alwaysinline nounwind {
entry:
  %lt = fcmp olt <8 x double> %a, %b
  %r = select <8 x i1> %lt, <8 x double> %a, <8 x double> %b
  ret <8 x double> %r
}

define <8 x double> @model_llvm_x86_avx512_max_pd_512(<8 x double> %a, <8 x double> %b) alwaysinline nounwind {
entry:
  %gt = fcmp ogt <8 x double> %a, %b
  %r = select <8 x i1> %gt, <8 x double> %a, <8 x double> %b
  ret <8 x double> %r
}

define <8 x double> @model_llvm_x86_avx512_mask_min_pd_512(<8 x double> %a, <8 x double> %b, <8 x double> %src, i8 %mask, i32 %sae) alwaysinline nounwind {
entry:
  %lt = fcmp olt <8 x double> %a, %b
  %mn = select <8 x i1> %lt, <8 x double> %a, <8 x double> %b
  %mk = bitcast i8 %mask to <8 x i1>
  %r = select <8 x i1> %mk, <8 x double> %mn, <8 x double> %src
  ret <8 x double> %r
}

define <8 x double> @model_llvm_x86_avx512_mask_max_pd_512(<8 x double> %a, <8 x double> %b, <8 x double> %src, i8 %mask, i32 %sae) alwaysinline nounwind {
entry:
  %gt = fcmp ogt <8 x double> %a, %b
  %mx = select <8 x i1> %gt, <8 x double> %a, <8 x double> %b
  %mk = bitcast i8 %mask to <8 x i1>
  %r = select <8 x i1> %mk, <8 x double> %mx, <8 x double> %src
  ret <8 x double> %r
}

define <4 x float> @model_llvm_x86_avx_cvt_pd2_ps_256(<4 x double> %a) alwaysinline nounwind {
entry:
  %r = fptrunc <4 x double> %a to <4 x float>
  ret <4 x float> %r
}

define <8 x float> @model_llvm_x86_avx512_mask_cvtpd2ps_512(<8 x double> %a, <8 x float> %src, i8 %mask, i32 %rc) alwaysinline nounwind {
entry:
  %c = fptrunc <8 x double> %a to <8 x float>
  %mk = bitcast i8 %mask to <8 x i1>
  %r = select <8 x i1> %mk, <8 x float> %c, <8 x float> %src
  ret <8 x float> %r
}

define <4 x double> @model_llvm_x86_avx_round_pd_256(<4 x double> %a, i32 %imm) alwaysinline nounwind {
entry:
  %cur_b = and i32 %imm, 4
  %is_cur = icmp ne i32 %cur_b, 0
  %low2 = and i32 %imm, 3
  %mode = select i1 %is_cur, i32 0, i32 %low2
  %v_rne = call <4 x double> @llvm.rint.v4f64(<4 x double> %a)
  %v_flr = call <4 x double> @llvm.floor.v4f64(<4 x double> %a)
  %v_cel = call <4 x double> @llvm.ceil.v4f64(<4 x double> %a)
  %v_trn = call <4 x double> @llvm.trunc.v4f64(<4 x double> %a)
  %is1 = icmp eq i32 %mode, 1
  %is2 = icmp eq i32 %mode, 2
  %is3 = icmp eq i32 %mode, 3
  %s1 = select i1 %is1, <4 x double> %v_flr, <4 x double> %v_rne
  %s2 = select i1 %is2, <4 x double> %v_cel, <4 x double> %s1
  %s3 = select i1 %is3, <4 x double> %v_trn, <4 x double> %s2
  ret <4 x double> %s3
}

define <8 x double> @model_llvm_x86_avx512_mask_rndscale_pd_512(<8 x double> %a, i32 %imm, <8 x double> %src, i8 %mask, i32 %sae) alwaysinline nounwind {
entry:
  %cur_b = and i32 %imm, 4
  %is_cur = icmp ne i32 %cur_b, 0
  %low2 = and i32 %imm, 3
  %mode = select i1 %is_cur, i32 0, i32 %low2
  %v_rne = call <8 x double> @llvm.rint.v8f64(<8 x double> %a)
  %v_flr = call <8 x double> @llvm.floor.v8f64(<8 x double> %a)
  %v_cel = call <8 x double> @llvm.ceil.v8f64(<8 x double> %a)
  %v_trn = call <8 x double> @llvm.trunc.v8f64(<8 x double> %a)
  %is1 = icmp eq i32 %mode, 1
  %is2 = icmp eq i32 %mode, 2
  %is3 = icmp eq i32 %mode, 3
  %s1 = select i1 %is1, <8 x double> %v_flr, <8 x double> %v_rne
  %s2 = select i1 %is2, <8 x double> %v_cel, <8 x double> %s1
  %s3 = select i1 %is3, <8 x double> %v_trn, <8 x double> %s2
  %mk = bitcast i8 %mask to <8 x i1>
  %r = select <8 x i1> %mk, <8 x double> %s3, <8 x double> %src
  ret <8 x double> %r
}

; =============================================================================
; 5. ARM64 NEON Intrinsics (@llvm.aarch64.neon.*) & @llvm.roundeven.v2f64
; =============================================================================

define <4 x i32> @model_llvm_aarch64_neon_ushl_v4i32(<4 x i32> %a, <4 x i32> %sh) alwaysinline nounwind {
entry:
  %b8 = trunc <4 x i32> %sh to <4 x i8>
  %s = sext <4 x i8> %b8 to <4 x i32>
  %is_neg = icmp slt <4 x i32> %s, zeroinitializer
  %neg_s = sub nsw <4 x i32> zeroinitializer, %s

  %l_ok = icmp ult <4 x i32> %s, <i32 32, i32 32, i32 32, i32 32>
  %l_cnt = select <4 x i1> %l_ok, <4 x i32> %s, <4 x i32> zeroinitializer
  %l_val = shl <4 x i32> %a, %l_cnt
  %l_res = select <4 x i1> %l_ok, <4 x i32> %l_val, <4 x i32> zeroinitializer

  %r_ok = icmp ult <4 x i32> %neg_s, <i32 32, i32 32, i32 32, i32 32>
  %r_cnt = select <4 x i1> %r_ok, <4 x i32> %neg_s, <4 x i32> zeroinitializer
  %r_val = lshr <4 x i32> %a, %r_cnt
  %r_res = select <4 x i1> %r_ok, <4 x i32> %r_val, <4 x i32> zeroinitializer

  %res = select <4 x i1> %is_neg, <4 x i32> %r_res, <4 x i32> %l_res
  ret <4 x i32> %res
}

define <4 x i16> @model_llvm_aarch64_neon_uaddlp_v4i16_v8i8(<8 x i8> %a) alwaysinline nounwind {
entry:
  %ev = shufflevector <8 x i8> %a, <8 x i8> zeroinitializer, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %od = shufflevector <8 x i8> %a, <8 x i8> zeroinitializer, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  %ev16 = zext <4 x i8> %ev to <4 x i16>
  %od16 = zext <4 x i8> %od to <4 x i16>
  %sum = add nuw <4 x i16> %ev16, %od16
  ret <4 x i16> %sum
}

define <2 x i32> @model_llvm_aarch64_neon_uaddlp_v2i32_v4i16(<4 x i16> %a) alwaysinline nounwind {
entry:
  %ev = shufflevector <4 x i16> %a, <4 x i16> zeroinitializer, <2 x i32> <i32 0, i32 2>
  %od = shufflevector <4 x i16> %a, <4 x i16> zeroinitializer, <2 x i32> <i32 1, i32 3>
  %ev32 = zext <2 x i16> %ev to <2 x i32>
  %od32 = zext <2 x i16> %od to <2 x i32>
  %sum = add nuw <2 x i32> %ev32, %od32
  ret <2 x i32> %sum
}

define <1 x i64> @model_llvm_aarch64_neon_uaddlp_v1i64_v2i32(<2 x i32> %a) alwaysinline nounwind {
entry:
  %e0 = extractelement <2 x i32> %a, i32 0
  %e1 = extractelement <2 x i32> %a, i32 1
  %z0 = zext i32 %e0 to i64
  %z1 = zext i32 %e1 to i64
  %s = add nuw i64 %z0, %z1
  %r = insertelement <1 x i64> zeroinitializer, i64 %s, i32 0
  ret <1 x i64> %r
}

define <2 x i32> @model_llvm_aarch64_neon_umaxp_v2i32(<2 x i32> %a, <2 x i32> %b) alwaysinline nounwind {
entry:
  %a0 = extractelement <2 x i32> %a, i32 0
  %a1 = extractelement <2 x i32> %a, i32 1
  %b0 = extractelement <2 x i32> %b, i32 0
  %b1 = extractelement <2 x i32> %b, i32 1
  %m0 = call i32 @llvm.umax.i32(i32 %a0, i32 %a1)
  %m1 = call i32 @llvm.umax.i32(i32 %b0, i32 %b1)
  %v0 = insertelement <2 x i32> zeroinitializer, i32 %m0, i32 0
  %v1 = insertelement <2 x i32> %v0, i32 %m1, i32 1
  ret <2 x i32> %v1
}

define <8 x i8> @model_llvm_aarch64_neon_vcnt_v8i8(<8 x i8> %a) alwaysinline nounwind {
entry:
  %r = call <8 x i8> @llvm.ctpop.v8i8(<8 x i8> %a)
  ret <8 x i8> %r
}

define <16 x i8> @model_llvm_aarch64_neon_vcnt_v16i8(<16 x i8> %a) alwaysinline nounwind {
entry:
  %r = call <16 x i8> @llvm.ctpop.v16i8(<16 x i8> %a)
  ret <16 x i8> %r
}

define i32 @model_llvm_aarch64_neon_uaddlv_i32_v8i8(<8 x i8> %a) alwaysinline nounwind {
entry:
  %w = zext <8 x i8> %a to <8 x i32>
  %e0 = extractelement <8 x i32> %w, i32 0
  %e1 = extractelement <8 x i32> %w, i32 1
  %e2 = extractelement <8 x i32> %w, i32 2
  %e3 = extractelement <8 x i32> %w, i32 3
  %e4 = extractelement <8 x i32> %w, i32 4
  %e5 = extractelement <8 x i32> %w, i32 5
  %e6 = extractelement <8 x i32> %w, i32 6
  %e7 = extractelement <8 x i32> %w, i32 7
  %s01 = add nuw i32 %e0, %e1
  %s23 = add nuw i32 %e2, %e3
  %s45 = add nuw i32 %e4, %e5
  %s67 = add nuw i32 %e6, %e7
  %s03 = add nuw i32 %s01, %s23
  %s47 = add nuw i32 %s45, %s67
  %all = add nuw i32 %s03, %s47
  ret i32 %all
}

define i32 @model_llvm_aarch64_neon_uaddlv_i32_v16i8(<16 x i8> %a) alwaysinline nounwind {
entry:
  %lo = shufflevector <16 x i8> %a, <16 x i8> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %hi = shufflevector <16 x i8> %a, <16 x i8> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %slo = call i32 @model_llvm_aarch64_neon_uaddlv_i32_v8i8(<8 x i8> %lo)
  %shi = call i32 @model_llvm_aarch64_neon_uaddlv_i32_v8i8(<8 x i8> %hi)
  %s = add nuw i32 %slo, %shi
  ret i32 %s
}

define i32 @model_llvm_aarch64_neon_uaddv_i32_v4i32(<4 x i32> %a) alwaysinline nounwind {
entry:
  %e0 = extractelement <4 x i32> %a, i32 0
  %e1 = extractelement <4 x i32> %a, i32 1
  %e2 = extractelement <4 x i32> %a, i32 2
  %e3 = extractelement <4 x i32> %a, i32 3
  %s01 = add i32 %e0, %e1
  %s23 = add i32 %e2, %e3
  %s = add i32 %s01, %s23
  ret i32 %s
}

define i32 @model_llvm_aarch64_neon_umaxv_i32_v4i32(<4 x i32> %a) alwaysinline nounwind {
entry:
  %e0 = extractelement <4 x i32> %a, i32 0
  %e1 = extractelement <4 x i32> %a, i32 1
  %e2 = extractelement <4 x i32> %a, i32 2
  %e3 = extractelement <4 x i32> %a, i32 3
  %m01 = call i32 @llvm.umax.i32(i32 %e0, i32 %e1)
  %m23 = call i32 @llvm.umax.i32(i32 %e2, i32 %e3)
  %m = call i32 @llvm.umax.i32(i32 %m01, i32 %m23)
  ret i32 %m
}

define i32 @model_llvm_aarch64_neon_uminv_i32_v4i32(<4 x i32> %a) alwaysinline nounwind {
entry:
  %e0 = extractelement <4 x i32> %a, i32 0
  %e1 = extractelement <4 x i32> %a, i32 1
  %e2 = extractelement <4 x i32> %a, i32 2
  %e3 = extractelement <4 x i32> %a, i32 3
  %m01 = call i32 @llvm.umin.i32(i32 %e0, i32 %e1)
  %m23 = call i32 @llvm.umin.i32(i32 %e2, i32 %e3)
  %m = call i32 @llvm.umin.i32(i32 %m01, i32 %m23)
  ret i32 %m
}

define <2 x double> @model_llvm_aarch64_neon_fminnm_v2f64(<2 x double> %a, <2 x double> %b) alwaysinline nounwind {
entry:
  %na = fcmp uno <2 x double> %a, %a
  %nb = fcmp uno <2 x double> %b, %b
  %both_nan = and <2 x i1> %na, %nb
  %ai = bitcast <2 x double> %a to <2 x i64>
  %bi = bitcast <2 x double> %b to <2 x i64>
  %qa = or <2 x i64> %ai, <i64 2251799813685248, i64 2251799813685248>
  %qa_f = bitcast <2 x i64> %qa to <2 x double>
  %z0 = fcmp oeq <2 x double> %a, zeroinitializer
  %z1 = fcmp oeq <2 x double> %b, zeroinitializer
  %both_z = and <2 x i1> %z0, %z1
  %z_or = or <2 x i64> %ai, %bi
  %z_min = bitcast <2 x i64> %z_or to <2 x double>
  %lt = fcmp olt <2 x double> %a, %b
  %ord = select <2 x i1> %lt, <2 x double> %a, <2 x double> %b
  %s_z = select <2 x i1> %both_z, <2 x double> %z_min, <2 x double> %ord
  %s_nb = select <2 x i1> %nb, <2 x double> %a, <2 x double> %s_z
  %s_na = select <2 x i1> %na, <2 x double> %b, <2 x double> %s_nb
  %res = select <2 x i1> %both_nan, <2 x double> %qa_f, <2 x double> %s_na
  ret <2 x double> %res
}

define <2 x double> @model_llvm_aarch64_neon_fmaxnm_v2f64(<2 x double> %a, <2 x double> %b) alwaysinline nounwind {
entry:
  %na = fcmp uno <2 x double> %a, %a
  %nb = fcmp uno <2 x double> %b, %b
  %both_nan = and <2 x i1> %na, %nb
  %ai = bitcast <2 x double> %a to <2 x i64>
  %bi = bitcast <2 x double> %b to <2 x i64>
  %qa = or <2 x i64> %ai, <i64 2251799813685248, i64 2251799813685248>
  %qa_f = bitcast <2 x i64> %qa to <2 x double>
  %z0 = fcmp oeq <2 x double> %a, zeroinitializer
  %z1 = fcmp oeq <2 x double> %b, zeroinitializer
  %both_z = and <2 x i1> %z0, %z1
  %z_and = and <2 x i64> %ai, %bi
  %z_max = bitcast <2 x i64> %z_and to <2 x double>
  %gt = fcmp ogt <2 x double> %a, %b
  %ord = select <2 x i1> %gt, <2 x double> %a, <2 x double> %b
  %s_z = select <2 x i1> %both_z, <2 x double> %z_max, <2 x double> %ord
  %s_nb = select <2 x i1> %nb, <2 x double> %a, <2 x double> %s_z
  %s_na = select <2 x i1> %na, <2 x double> %b, <2 x double> %s_nb
  %res = select <2 x i1> %both_nan, <2 x double> %qa_f, <2 x double> %s_na
  ret <2 x double> %res
}

define <2 x double> @model_llvm_aarch64_neon_frintn_v2f64(<2 x double> %a) alwaysinline nounwind {
entry:
  %r = call <2 x double> @llvm.rint.v2f64(<2 x double> %a)
  ret <2 x double> %r
}

define <2 x double> @model_llvm_roundeven_v2f64(<2 x double> %a) alwaysinline nounwind {
entry:
  %r = call <2 x double> @llvm.rint.v2f64(<2 x double> %a)
  ret <2 x double> %r
}

; =============================================================================
; 6. Architecture-Neutral C-ABI Validation Wrappers (used by validate_intrinsic_models.c)
; =============================================================================

define void @c_test_avx512_mask_compress_v16i32(ptr %out, ptr %a, ptr %src, i16 %k_u16) nounwind {
entry:
  %va = load <16 x i32>, ptr %a, align 1
  %vs = load <16 x i32>, ptr %src, align 1
  %vk = bitcast i16 %k_u16 to <16 x i1>
  %vr = call <16 x i32> @model_llvm_x86_avx512_mask_compress_v16i32(<16 x i32> %va, <16 x i32> %vs, <16 x i1> %vk)
  store <16 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_masked_compressstore_v16i32(ptr %out, ptr %a, i16 %k_u16) nounwind {
entry:
  %va = load <16 x i32>, ptr %a, align 1
  %vk = bitcast i16 %k_u16 to <16 x i1>
  call void @model_llvm_masked_compressstore_v16i32(<16 x i32> %va, ptr %out, <16 x i1> %vk)
  ret void
}

define void @c_test_masked_store_v16i32(ptr %out, ptr %a, i16 %k_u16) nounwind {
entry:
  %va = load <16 x i32>, ptr %a, align 1
  %vk = bitcast i16 %k_u16 to <16 x i1>
  call void @model_llvm_masked_store_v16i32_p0(<16 x i32> %va, ptr %out, i32 1, <16 x i1> %vk)
  ret void
}

define void @c_test_masked_load_v16i32(ptr %out, ptr %p, i16 %k_u16, ptr %passthru) nounwind {
entry:
  %vp = load <16 x i32>, ptr %passthru, align 1
  %vk = bitcast i16 %k_u16 to <16 x i1>
  %vr = call <16 x i32> @model_llvm_masked_load_v16i32_p0(ptr %p, i32 1, <16 x i1> %vk, <16 x i32> %vp)
  store <16 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_psrlv_d_256(ptr %out, ptr %a, ptr %cnt) nounwind {
entry:
  %va = load <8 x i32>, ptr %a, align 1
  %vc = load <8 x i32>, ptr %cnt, align 1
  %vr = call <8 x i32> @model_llvm_x86_avx2_psrlv_d_256(<8 x i32> %va, <8 x i32> %vc)
  store <8 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_psll_d(ptr %out, ptr %a, ptr %cnt) nounwind {
entry:
  %va = load <8 x i32>, ptr %a, align 1
  %vc = load <4 x i32>, ptr %cnt, align 1
  %vr = call <8 x i32> @model_llvm_x86_avx2_psll_d(<8 x i32> %va, <4 x i32> %vc)
  store <8 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_pslli_q(ptr %out, ptr %a, i32 %cnt) nounwind {
entry:
  %va = load <4 x i64>, ptr %a, align 1
  %vr = call <4 x i64> @model_llvm_x86_avx2_pslli_q(<4 x i64> %va, i32 %cnt)
  store <4 x i64> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_psrli_q(ptr %out, ptr %a, i32 %cnt) nounwind {
entry:
  %va = load <4 x i64>, ptr %a, align 1
  %vr = call <4 x i64> @model_llvm_x86_avx2_psrli_q(<4 x i64> %va, i32 %cnt)
  store <4 x i64> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx512_pslli_d_512(ptr %out, ptr %a, i32 %cnt) nounwind {
entry:
  %va = load <16 x i32>, ptr %a, align 1
  %vr = call <16 x i32> @model_llvm_x86_avx512_pslli_d_512(<16 x i32> %va, i32 %cnt)
  store <16 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_pshuf_b(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <32 x i8>, ptr %a, align 1
  %vb = load <32 x i8>, ptr %b, align 1
  %vr = call <32 x i8> @model_llvm_x86_avx2_pshuf_b(<32 x i8> %va, <32 x i8> %vb)
  store <32 x i8> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx2_pblendvb(ptr %out, ptr %a, ptr %b, ptr %mask) nounwind {
entry:
  %va = load <32 x i8>, ptr %a, align 1
  %vb = load <32 x i8>, ptr %b, align 1
  %vm = load <32 x i8>, ptr %mask, align 1
  %vr = call <32 x i8> @model_llvm_x86_avx2_pblendvb(<32 x i8> %va, <32 x i8> %vb, <32 x i8> %vm)
  store <32 x i8> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx_blendv_pd_256(ptr %out, ptr %a, ptr %b, ptr %mask) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %vb = load <4 x double>, ptr %b, align 1
  %vm = load <4 x double>, ptr %mask, align 1
  %vr = call <4 x double> @model_llvm_x86_avx_blendv_pd_256(<4 x double> %va, <4 x double> %vb, <4 x double> %vm)
  store <4 x double> %vr, ptr %out, align 1
  ret void
}

define i32 @c_test_avx_ptestz_256(ptr %a, ptr %b) nounwind {
entry:
  %va = load <4 x i64>, ptr %a, align 1
  %vb = load <4 x i64>, ptr %b, align 1
  %r = call i32 @model_llvm_x86_avx_ptestz_256(<4 x i64> %va, <4 x i64> %vb)
  ret i32 %r
}

define i32 @c_test_avx_movmsk_pd_256(ptr %a) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %r = call i32 @model_llvm_x86_avx_movmsk_pd_256(<4 x double> %va)
  ret i32 %r
}

define i32 @c_test_avx_movmsk_ps_256(ptr %a) nounwind {
entry:
  %va = load <8 x float>, ptr %a, align 1
  %r = call i32 @model_llvm_x86_avx_movmsk_ps_256(<8 x float> %va)
  ret i32 %r
}

define void @c_test_avx_min_pd_256(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %vb = load <4 x double>, ptr %b, align 1
  %vr = call <4 x double> @model_llvm_x86_avx_min_pd_256(<4 x double> %va, <4 x double> %vb)
  store <4 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx_max_pd_256(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %vb = load <4 x double>, ptr %b, align 1
  %vr = call <4 x double> @model_llvm_x86_avx_max_pd_256(<4 x double> %va, <4 x double> %vb)
  store <4 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx_cvt_pd2_ps_256(ptr %out, ptr %a) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %vr = call <4 x float> @model_llvm_x86_avx_cvt_pd2_ps_256(<4 x double> %va)
  store <4 x float> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx512_mask_cvtpd2ps_512(ptr %out, ptr %a, ptr %src, i8 %mask) nounwind {
entry:
  %va = load <8 x double>, ptr %a, align 1
  %vs = load <8 x float>, ptr %src, align 1
  %vr = call <8 x float> @model_llvm_x86_avx512_mask_cvtpd2ps_512(<8 x double> %va, <8 x float> %vs, i8 %mask, i32 4)
  store <8 x float> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx_round_pd_256(ptr %out, ptr %a, i32 %imm) nounwind {
entry:
  %va = load <4 x double>, ptr %a, align 1
  %vr = call <4 x double> @model_llvm_x86_avx_round_pd_256(<4 x double> %va, i32 %imm)
  store <4 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_avx512_mask_rndscale_pd_512(ptr %out, ptr %a, i32 %imm, ptr %src, i8 %mask) nounwind {
entry:
  %va = load <8 x double>, ptr %a, align 1
  %vs = load <8 x double>, ptr %src, align 1
  %vr = call <8 x double> @model_llvm_x86_avx512_mask_rndscale_pd_512(<8 x double> %va, i32 %imm, <8 x double> %vs, i8 %mask, i32 4)
  store <8 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_ushl_v4i32(ptr %out, ptr %a, ptr %sh) nounwind {
entry:
  %va = load <4 x i32>, ptr %a, align 1
  %vs = load <4 x i32>, ptr %sh, align 1
  %vr = call <4 x i32> @model_llvm_aarch64_neon_ushl_v4i32(<4 x i32> %va, <4 x i32> %vs)
  store <4 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_uaddlp_v4i16_v8i8(ptr %out, ptr %a) nounwind {
entry:
  %va = load <8 x i8>, ptr %a, align 1
  %vr = call <4 x i16> @model_llvm_aarch64_neon_uaddlp_v4i16_v8i8(<8 x i8> %va)
  store <4 x i16> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_uaddlp_v2i32_v4i16(ptr %out, ptr %a) nounwind {
entry:
  %va = load <4 x i16>, ptr %a, align 1
  %vr = call <2 x i32> @model_llvm_aarch64_neon_uaddlp_v2i32_v4i16(<4 x i16> %va)
  store <2 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_uaddlp_v1i64_v2i32(ptr %out, ptr %a) nounwind {
entry:
  %va = load <2 x i32>, ptr %a, align 1
  %vr = call <1 x i64> @model_llvm_aarch64_neon_uaddlp_v1i64_v2i32(<2 x i32> %va)
  store <1 x i64> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_umaxp_v2i32(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <2 x i32>, ptr %a, align 1
  %vb = load <2 x i32>, ptr %b, align 1
  %vr = call <2 x i32> @model_llvm_aarch64_neon_umaxp_v2i32(<2 x i32> %va, <2 x i32> %vb)
  store <2 x i32> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_vcnt_v8i8(ptr %out, ptr %a) nounwind {
entry:
  %va = load <8 x i8>, ptr %a, align 1
  %vr = call <8 x i8> @model_llvm_aarch64_neon_vcnt_v8i8(<8 x i8> %va)
  store <8 x i8> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_vcnt_v16i8(ptr %out, ptr %a) nounwind {
entry:
  %va = load <16 x i8>, ptr %a, align 1
  %vr = call <16 x i8> @model_llvm_aarch64_neon_vcnt_v16i8(<16 x i8> %va)
  store <16 x i8> %vr, ptr %out, align 1
  ret void
}

define i32 @c_test_neon_uaddlv_i32_v8i8(ptr %a) nounwind {
entry:
  %va = load <8 x i8>, ptr %a, align 1
  %r = call i32 @model_llvm_aarch64_neon_uaddlv_i32_v8i8(<8 x i8> %va)
  ret i32 %r
}

define i32 @c_test_neon_uaddlv_i32_v16i8(ptr %a) nounwind {
entry:
  %va = load <16 x i8>, ptr %a, align 1
  %r = call i32 @model_llvm_aarch64_neon_uaddlv_i32_v16i8(<16 x i8> %va)
  ret i32 %r
}

define i32 @c_test_neon_uaddv_i32_v4i32(ptr %a) nounwind {
entry:
  %va = load <4 x i32>, ptr %a, align 1
  %r = call i32 @model_llvm_aarch64_neon_uaddv_i32_v4i32(<4 x i32> %va)
  ret i32 %r
}

define i32 @c_test_neon_umaxv_i32_v4i32(ptr %a) nounwind {
entry:
  %va = load <4 x i32>, ptr %a, align 1
  %r = call i32 @model_llvm_aarch64_neon_umaxv_i32_v4i32(<4 x i32> %va)
  ret i32 %r
}

define i32 @c_test_neon_uminv_i32_v4i32(ptr %a) nounwind {
entry:
  %va = load <4 x i32>, ptr %a, align 1
  %r = call i32 @model_llvm_aarch64_neon_uminv_i32_v4i32(<4 x i32> %va)
  ret i32 %r
}

define void @c_test_neon_fminnm_v2f64(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <2 x double>, ptr %a, align 1
  %vb = load <2 x double>, ptr %b, align 1
  %vr = call <2 x double> @model_llvm_aarch64_neon_fminnm_v2f64(<2 x double> %va, <2 x double> %vb)
  store <2 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_fmaxnm_v2f64(ptr %out, ptr %a, ptr %b) nounwind {
entry:
  %va = load <2 x double>, ptr %a, align 1
  %vb = load <2 x double>, ptr %b, align 1
  %vr = call <2 x double> @model_llvm_aarch64_neon_fmaxnm_v2f64(<2 x double> %va, <2 x double> %vb)
  store <2 x double> %vr, ptr %out, align 1
  ret void
}

define void @c_test_neon_frintn_v2f64(ptr %out, ptr %a) nounwind {
entry:
  %va = load <2 x double>, ptr %a, align 1
  %vr = call <2 x double> @model_llvm_aarch64_neon_frintn_v2f64(<2 x double> %va)
  store <2 x double> %vr, ptr %out, align 1
  ret void
}

; =============================================================================
; Exhaustively Verified 256-Entry Byte LUT Models for decode.h
; (`@sscm_byte_pop_lut` and `@sscm_byte_bit_lut`)
; Eliminates 2,048-deep SMT nested array `(store ...)` chains while preserving
; exact 8-bit/64-bit output for all `idx in 0..255` and immediate UB for `idx >= 256`.
; =============================================================================

define i8 @model_llvm_sscm_byte_pop_lut(i64 %idx) alwaysinline nounwind {
entry:
  %inb = icmp ult i64 %idx, 256
  br i1 %inb, label %ok, label %oob
oob:
  unreachable
ok:
  %b = trunc i64 %idx to i8
  %c = call i8 @llvm.ctpop.i8(i8 %b)
  ret i8 %c
}

define <8 x i8> @model_llvm_sscm_byte_bit_lut(i64 %idx) alwaysinline nounwind {
entry:
  %inb = icmp ult i64 %idx, 256
  br i1 %inb, label %ok, label %oob
oob:
  unreachable
ok:
  %b0 = trunc i64 %idx to i8

  %nz0 = icmp ne i8 %b0, 0
  %tz0 = call i8 @llvm.cttz.i8(i8 %b0, i1 false)
  %e0  = select i1 %nz0, i8 %tz0, i8 0
  %v0  = insertelement <8 x i8> zeroinitializer, i8 %e0, i32 0
  %d0  = add i8 %b0, -1
  %b1  = and i8 %b0, %d0

  %nz1 = icmp ne i8 %b1, 0
  %tz1 = call i8 @llvm.cttz.i8(i8 %b1, i1 false)
  %e1  = select i1 %nz1, i8 %tz1, i8 0
  %v1  = insertelement <8 x i8> %v0, i8 %e1, i32 1
  %d1  = add i8 %b1, -1
  %b2  = and i8 %b1, %d1

  %nz2 = icmp ne i8 %b2, 0
  %tz2 = call i8 @llvm.cttz.i8(i8 %b2, i1 false)
  %e2  = select i1 %nz2, i8 %tz2, i8 0
  %v2  = insertelement <8 x i8> %v1, i8 %e2, i32 2
  %d2  = add i8 %b2, -1
  %b3  = and i8 %b2, %d2

  %nz3 = icmp ne i8 %b3, 0
  %tz3 = call i8 @llvm.cttz.i8(i8 %b3, i1 false)
  %e3  = select i1 %nz3, i8 %tz3, i8 0
  %v3  = insertelement <8 x i8> %v2, i8 %e3, i32 3
  %d3  = add i8 %b3, -1
  %b4  = and i8 %b3, %d3

  %nz4 = icmp ne i8 %b4, 0
  %tz4 = call i8 @llvm.cttz.i8(i8 %b4, i1 false)
  %e4  = select i1 %nz4, i8 %tz4, i8 0
  %v4  = insertelement <8 x i8> %v3, i8 %e4, i32 4
  %d4  = add i8 %b4, -1
  %b5  = and i8 %b4, %d4

  %nz5 = icmp ne i8 %b5, 0
  %tz5 = call i8 @llvm.cttz.i8(i8 %b5, i1 false)
  %e5  = select i1 %nz5, i8 %tz5, i8 0
  %v5  = insertelement <8 x i8> %v4, i8 %e5, i32 5
  %d5  = add i8 %b5, -1
  %b6  = and i8 %b5, %d5

  %nz6 = icmp ne i8 %b6, 0
  %tz6 = call i8 @llvm.cttz.i8(i8 %b6, i1 false)
  %e6  = select i1 %nz6, i8 %tz6, i8 0
  %v6  = insertelement <8 x i8> %v5, i8 %e6, i32 6
  %d6  = add i8 %b6, -1
  %b7  = and i8 %b6, %d6

  %nz7 = icmp ne i8 %b7, 0
  %tz7 = call i8 @llvm.cttz.i8(i8 %b7, i1 false)
  %e7  = select i1 %nz7, i8 %tz7, i8 0
  %v7  = insertelement <8 x i8> %v6, i8 %e7, i32 7
  ret <8 x i8> %v7
}

define i8 @c_test_sscm_byte_pop_lut(i64 %idx) nounwind {
entry:
  %r = call i8 @model_llvm_sscm_byte_pop_lut(i64 %idx)
  ret i8 %r
}

define void @c_test_sscm_byte_bit_lut(ptr %out, i64 %idx) nounwind {
entry:
  %v = call <8 x i8> @model_llvm_sscm_byte_bit_lut(i64 %idx)
  store <8 x i8> %v, ptr %out, align 1
  ret void
}
