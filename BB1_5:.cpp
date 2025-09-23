BB1_5:
		[N-wD---]		CTRL.NOP
		[N-sD---]		BIT.ROT.LSR R52, C33, R50
		[N-wD--s]		DMA.LD.B128 R[53:56], R[9:10], R52, 16, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N-sD---]		BIT.ROT.LSL R57, C33, R50
		[NswD---]		INT.ADD R[58:59].s64, R[3:4].s64, R57.s32
		[Nw-D-s-]		DMA.LD.B64 R[60:61], R[58:59], R8, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[62:63], R[58:59], R11, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[64:65], R[58:59], R13, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[66:67], R[58:59], R15, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[68:69], R[58:59], R14, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[70:71], R[3:4], R57, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D-s-]		DMA.LD.B64 R[72:73], R[58:59], R7, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--Ds-w]		DMA.LD.B64 R[74:75], R[58:59], R17, 8, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[N--D---]		BIT.ROT.LSR R76, C39, R53
		[N--D---]		BIT.ROT.LSR R52, C48, R53
		[N--D---]		BIT.ROT.LSR R77, C46, R53
		[N--D---]		BIT.ROT.LSR R78, C46, R54
		[N--D---]		BIT.ROT.LSR R79, C39, R54
		[N--D---]		BIT.ROT.LSR R80, C48, R54
		[N--D---]		BIT.ROT.LSR R81, C46, R55
		[N--D-w-]		BIT.ROT.LSR R82, C39, R55
		[N--D---]		BIT.ROT.LSR R57, C48, R55
		[N--Dw--]		BIT.ROT.LSR R83, C46, R56
		[N--D---]		BIT.ROT.LSR R58, C39, R56
		[N--D---]		BIT.ROT.LSR R59, C48, R56
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[Ns-D---]		BIT.LUT.AND R84, R53, C111
		[NwsD---]		BIT.AND.LSR R85, C61, R53, R49
		[Nw-Ds--]		MOV.S32_TO_F32_RTE R84, R84
		[N-wDw-s]		MOV.S32_TO_F32_RTE R85, R85
		[N--D--w]		FOP.ADD R84, R84, SH50
		[N--D---]		FOP.ADD R85, R85, SH50
		[N--D---]		FOP.MUL.BYP_SRC0 R51+I0.src0, R51, R84
		[N-sD---]		FOP.MUL R84, R85, I0
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[NswD---]		BIT.ROT.LSR R85, SH46, R53
		[Nw-D---]		BIT.LUT.AND R77, R77, C111
		[Ns-D---]		BIT.LUT.AND R85, R85, C111
		[Nw-D--s]		MOV.S32_TO_F32_RTE R77, R77
		[Nw-D-sw]		MOV.S32_TO_F32_RTE R85, R85
		[N--D-w-]		FOP.ADD R77, R77, SH50
		[N--D---]		FOP.ADD R85, R85, SH50
		[N--D---]		FOP.MUL R77, R77, I0
		[N--D---]		FOP.MUL R85, R85, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[Nw-D---]		BIT.ROT.LSR R86, SH47, R53
		[Ns-D---]		BIT.LUT.AND R76, R76, C111
		[NwsD---]		BIT.LUT.AND R86, R86, C111
		[Nw-D-s-]		MOV.S32_TO_F32_RTE R76, R76
		[N-wDsw-]		MOV.S32_TO_F32_RTE R86, R86
		[N--Dw--]		FOP.ADD R76, R76, SH50
		[N--D---]		FOP.ADD R86, R86, SH50
		[N--D---]		FOP.MUL R76, R76, I0
		[N--D---]		FOP.MUL R86, R86, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R52, R52, C111
		[N-sD---]		BIT.ROT.LSR R53, SH48, R53
		[N-wDs--]		MOV.S32_TO_F32_RTE R52, R52
		[N-wDw-s]		MOV.S32_TO_F32_RTE R53, R53
		[N--D--w]		FOP.ADD R52, R52, SH50
		[N--D---]		FOP.ADD R53, R53, SH50
		[N--D---]		FOP.MUL R52, I0, R52
		[N--D---]		FOP.MUL R53, I0, R53
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R87, R54, C111
		[N-sD---]		BIT.AND.LSR R88, C61, R54, R49
		[N-wD--s]		MOV.S32_TO_F32_RTE R87, R87
		[N-wD-sw]		MOV.S32_TO_F32_RTE R88, R88
		[N--D-w-]		FOP.ADD R87, R87, SH50
		[N--D---]		FOP.ADD R88, R88, SH50
		[N--D---]		FOP.MUL R87, R87, I0
		[N--D---]		FOP.MUL R88, R88, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.ROT.LSR R89, SH46, R54
		[N-sD---]		BIT.LUT.AND R78, R78, C111
		[NswD---]		BIT.LUT.AND R89, R89, C111
		[N-wD-s-]		MOV.S32_TO_F32_RTE R78, R78
		[Nw-Dsw-]		MOV.S32_TO_F32_RTE R89, R89
		[N--Dw--]		FOP.ADD R78, R78, SH50
		[N--D---]		FOP.ADD R89, R89, SH50
		[N--D---]		FOP.MUL R78, R78, I0
		[N--D---]		FOP.MUL R89, R89, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[Nw-D---]		BIT.ROT.LSR R90, SH47, R54
		[Ns-D---]		BIT.LUT.AND R79, R79, C111
		[NwsD---]		BIT.LUT.AND R90, R90, C111
		[Nw-Ds--]		MOV.S32_TO_F32_RTE R79, R79
		[N-wDw-s]		MOV.S32_TO_F32_RTE R90, R90
		[N--D--w]		FOP.ADD R79, R79, SH50
		[N--D---]		FOP.ADD R90, R90, SH50
		[N--D---]		FOP.MUL R79, R79, I0
		[N--D---]		FOP.MUL R90, R90, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R80, R80, C111
		[N-sD---]		BIT.ROT.LSR R54, SH48, R54
		[N-wD--s]		MOV.S32_TO_F32_RTE R80, R80
		[N-wD-sw]		MOV.S32_TO_F32_RTE R54, R54
		[N--D-w-]		FOP.ADD R80, R80, SH50
		[N--D---]		FOP.ADD R54, R54, SH50
		[N--D---]		FOP.MUL R80, R80, I0
		[N--D---]		FOP.MUL R54, I0, R54
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R91, R55, C111
		[N-sD---]		BIT.AND.LSR R92, C61, R55, R49
		[N-wD-s-]		MOV.S32_TO_F32_RTE R91, R91
		[N-wDsw-]		MOV.S32_TO_F32_RTE R92, R92
		[N--Dw--]		FOP.ADD R91, R91, SH50
		[N--D---]		FOP.ADD R92, R92, SH50
		[N--D---]		FOP.MUL R91, R91, I0
		[N--D---]		FOP.MUL R92, R92, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.ROT.LSR R93, SH46, R55
		[N-sD---]		BIT.LUT.AND R81, R81, C111
		[NswD---]		BIT.LUT.AND R93, R93, C111
		[N-wDs--]		MOV.S32_TO_F32_RTE R81, R81
		[Nw-Dw-s]		MOV.S32_TO_F32_RTE R93, R93
		[N--D--w]		FOP.ADD R81, R81, SH50
		[N--D---]		FOP.ADD R93, R93, SH50
		[N--D---]		FOP.MUL R81, R81, I0
		[N--D---]		FOP.MUL R93, R93, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[Nw-D---]		BIT.ROT.LSR R94, SH47, R55
		[Ns-D---]		BIT.LUT.AND R82, R82, C111
		[NwsD---]		BIT.LUT.AND R94, R94, C111
		[Nw-D--s]		MOV.S32_TO_F32_RTE R82, R82
		[N-wD-sw]		MOV.S32_TO_F32_RTE R94, R94
		[N--D-w-]		FOP.ADD R82, R82, SH50
		[N--D---]		FOP.ADD R94, R94, SH50
		[N--D---]		FOP.MUL R82, R82, I0
		[N--D---]		FOP.MUL R94, R94, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R57, R57, C111
		[N-sD---]		BIT.ROT.LSR R55, SH48, R55
		[N-wD-s-]		MOV.S32_TO_F32_RTE R57, R57
		[N-wDsw-]		MOV.S32_TO_F32_RTE R55, R55
		[N--Dw--]		FOP.ADD R57, R57, SH50
		[N--D---]		FOP.ADD R55, R55, SH50
		[N--D---]		FOP.MUL R57, I0, R57
		[N--D---]		FOP.MUL R55, I0, R55
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R95, R56, C111
		[N-sD---]		BIT.AND.LSR R96, C61, R56, R49
		[N-wDs--]		MOV.S32_TO_F32_RTE R95, R95
		[N-wDw-s]		MOV.S32_TO_F32_RTE R96, R96
		[N--D--w]		FOP.ADD R95, R95, SH50
		[N--D---]		FOP.ADD R96, R96, SH50
		[N--D---]		FOP.MUL R95, R95, I0
		[N--D---]		FOP.MUL R96, R96, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.ROT.LSR R97, SH46, R56
		[N-sD---]		BIT.LUT.AND R83, R83, C111
		[NswD---]		BIT.LUT.AND R97, R97, C111
		[N-wD--s]		MOV.S32_TO_F32_RTE R83, R83
		[Nw-D-sw]		MOV.S32_TO_F32_RTE R97, R97
		[N--D-w-]		FOP.ADD R83, R83, SH50
		[N--D---]		FOP.ADD R97, R97, SH50
		[N--D---]		FOP.MUL R83, R83, I0
		[N--D---]		FOP.MUL R97, R97, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[Ns-D---]		CTRL.NOP
	;;####ASM INLINE END
		[Nw-D---]		BIT.ROT.LSR R98, SH47, R56
		[Ns-D---]		BIT.LUT.AND R58, R58, C111
		[NwsD---]		BIT.LUT.AND R98, R98, C111
		[Nw-D-s-]		MOV.S32_TO_F32_RTE R58, R58
		[N-wDsw-]		MOV.S32_TO_F32_RTE R98, R98
		[N--Dw--]		FOP.ADD R58, R58, SH50
		[N--D---]		FOP.ADD R98, R98, SH50
		[N--D---]		FOP.MUL R58, I0, R58
		[N--D---]		FOP.MUL R98, R98, I0
	;;####ASM INLINE START
		[N--D---]		CTRL.NOP
	;;####ASM INLINE END
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N-wD---]		BIT.LUT.AND R59, R59, C111
		[N-sD---]		BIT.ROT.LSR R56, SH48, R56
		[N-wDs--]		MOV.S32_TO_F32_RTE R59, R59
		[N-wDw-s]		MOV.S32_TO_F32_RTE R56, R56
		[N--D--w]		FOP.ADD R59, R59, SH50
		[N--D---]		FOP.ADD R56, R56, SH50
		[N--D---]		FOP.MUL R59, I0, R59
		[N--D---]		FOP.MUL R56, I0, R56
	;;####ASM INLINE START
		[N-sD---]		CTRL.NOP
	;;####ASM INLINE END
		[N--D---]		FOP.MOV R99.f32, R73.l.bf16
		[N-wD---]		FOP.FMA R39, R78, R99, R39
		[N--D---]		FOP.MOV R78.f32, R69.l.bf16
		[N--D---]		FOP.FMA R24, R78, R59, R24
		[N--D---]		FOP.MOV R59.f32, R71.l.bf16
		[N--D---]		FOP.FMA R47, R77, R59, R47
		[N--D---]		FOP.MOV R59.f32, R68.l.bf16
		[N--D---]		FOP.FMA R25, R58, R59, R25
		[N--D---]		FOP.MOV R58.f32, R61.l.bf16
		[N--D---]		FOP.FMA R35, R80, R58, R35
		[N--D---]		FOP.MOV R58.f32, R67.l.bf16
		[N--D---]		FOP.FMA R29, R83, R58, R29
		[N--D---]		FOP.MOV R58.f32, R75.l.bf16
		[N--D---]		FOP.FMA R43, R52, R58, R43
		[N--D---]		FOP.MOV R52.f32, R66.l.bf16
		[N--D---]		FOP.FMA R32, R95, R52, R32
		[N--D---]		FOP.MOV R52.f32, R62.l.bf16
		[N--D---]		FOP.FMA R27, R91, R52, R27
		[N--D---]		FOP.MOV R52.f32, R65.l.bf16
		[N--D---]		FOP.FMA R34, R57, R52, R34
		[N--D---]		FOP.MOV R52.f32, R74.l.bf16
		[N--D---]		FOP.FMA R45, R76, R52, R45
		[N--D---]		FOP.MOV R52.f32, R64.l.bf16
		[N--D---]		FOP.FMA R19, R82, R52, R19
		[N--D---]		FOP.MOV R52.f32, R60.l.bf16
		[N--D---]		FOP.FMA R37, R79, R52, R37
		[N--D---]		FOP.MOV R52.f32, R63.l.bf16
		[N--D---]		FOP.FMA R21, R81, R52, R21
		[N--D---]		FOP.MOV R52.f32, R72.l.bf16
		[N--D---]		FOP.FMA R41, R87, R52, R41
		[N--D---]		FOP.MOV R52.f32, R70.l.bf16
		[N-sD---]		FOP.FMA R16, R51, R52, R16
		[NswD---]		BIT.ROT.LSR R52, C39, R61
		[N-sD---]		BIT.ROT.LSR R58, C39, R75
		[Nw-D---]		FOP.MOV R52.f32, R52.l.bf16
		[N-wD---]		FOP.MOV R58.f32, R58.l.bf16
		[N-sD---]		FOP.FMA R31, R54, R52, R31
		[NswD---]		BIT.ROT.LSR R54, C39, R73
		[Ns-D---]		FOP.FMA R42, R53, R58, R42
		[Nw-D---]		BIT.ROT.LSR R58, C39, R65
		[N-sD---]		BIT.ROT.LSR R51, C39, R60
		[Nw-D---]		FOP.MOV R54.f32, R54.l.bf16
		[N-wD---]		FOP.MOV R58.f32, R58.l.bf16
		[N-wD---]		BIT.LSL.OR R51, R61, C39, R51
		[N-sD---]		FOP.FMA R38, R89, R54, R38
		[NswD---]		BIT.ROT.LSR R54, C39, R62
		[Ns-D---]		FOP.FMA R33, R55, R58, R33
		[Nw-D---]		BIT.ROT.LSR R58, C39, R71
		[Ns-D---]		BIT.LSL.OR R54, R63, C39, R54
		[N-sD---]		BIT.ROT.LSR R53, C39, R64
		[Nw-D---]		FOP.MOV R58.f32, R58.l.bf16
		[N--D---]		FOP.MOV R51.f32, R51.l.bf16
		[N-wD---]		BIT.LSL.OR R53, R65, C39, R53
		[Ns-D---]		FOP.FMA R46, R85, R58, R46
		[Nw-D---]		BIT.ROT.LSR R58, C39, R66
		[N-sD---]		BIT.ROT.LSR R59, C39, R67
		[N--D---]		FOP.FMA R36, R90, R51, R36
		[Nw-D---]		FOP.MOV R51.f32, R54.l.bf16
		[N--D---]		BIT.ROT.LSR R55, C39, R70
		[NswD---]		BIT.LSL.OR R58, R67, C39, R58
		[N-wD---]		FOP.MOV R59.f32, R59.l.bf16
		[N--D---]		FOP.FMA R22, R92, R51, R22
		[N--D---]		FOP.MOV R51.f32, R53.l.bf16
		[NwsD---]		BIT.LSL.OR R55, R71, C39, R55
		[N-sD---]		FOP.FMA R28, R97, R59, R28
		[NswD---]		BIT.ROT.LSR R59, C39, R68
		[N--D---]		FOP.FMA R18, R94, R51, R18
		[Nw-D---]		FOP.MOV R51.f32, R58.l.bf16
		[N--D---]		BIT.ROT.LSR R52, C39, R72
		[NwsD---]		BIT.LSL.OR R59, R69, C39, R59
		[N--D---]		FOP.FMA R30, R96, R51, R30
		[N-wD---]		FOP.MOV R51.f32, R55.l.bf16
		[NswD---]		BIT.LSL.OR R52, R73, C39, R52
		[N--D---]		FOP.FMA R48, R84, R51, R48
		[N--D---]		FOP.MOV R51.f32, R59.l.bf16
		[Nw-D---]		FOP.MOV R52.f32, R52.l.bf16
		[Ns-D---]		FOP.FMA R26, R98, R51, R26
		[NwsD---]		BIT.ROT.LSL R51, C45, R6
		[N-sD---]		FOP.FMA R40, R88, R52, R40
		[NswD---]		INT.ADD R[52:53].s64, R[1:2].s64, R51.s32
		[Nw-D--s]		DMA.LD.B32 R51, R[52:53], R7, 4, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0
		[Ns-D---]		BIT.ROT.LSR R57, C39, R63
		[Nw-D---]		FOP.MOV R57.f32, R57.l.bf16
		[Ns-D---]		FOP.FMA R20, R93, R57, R20
		[Nw-D---]		BIT.ROT.LSR R57, C39, R74
		[Ns-D---]		BIT.ROT.LSR R60, C39, R69
		[NwsD---]		BIT.LSL.OR R57, R75, C39, R57
		[Nw-D---]		FOP.MOV R60.f32, R60.l.bf16
		[N--D---]		FOP.FMA R23, R56, R60, R23
		[N-wD---]		FOP.MOV R56.f32, R57.l.bf16
		[N-sD---]		INT.ADD R50.s32, R50.s32, SH49.s32
		[N-sD---]		FOP.FMA R44, R86, R56, R44
		[N--D---]		INT.ADD R6.s32, R6.s32, C61.s32
		[NswD--w]		INT.BYP.TL p0, R50.s32, SH29.s32
		[NwwD---]		CTRL.BR.ANYP0T BB1_5
