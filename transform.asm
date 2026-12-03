 .code
 
	 transform proc
	   
	; Load the matrix into memory.
	vmovaps xmm0, [rax + 16*0]
	vmovaps xmm1, [rax + 16*1]
	vmovaps xmm2, [rax + 16*2]
	vmovaps xmm3, [rax + 16*3]
	
	; Load Register with 1 for masking
	;mov r10, 3f800000h
	;vmovq xmm4, r10
	;vpbroadcastq xmm4, xmm4
	
	; Write destination
	mov rbx, r9

	; Loop
	loop1:
		; Load index
		mov eax, dword ptr [rcx]
		
		cmp eax, 0
		mov r10, rdx
		cmovl r10, r9

		; Move sign to xmm reg
		setl r12b
		neg r12
		vmovd xmm4, r12
		vpshufd xmm4, xmm4, 0

		shl eax, 4
		vmovaps xmm5, [r10 + rax]
		vpshufd xmm7, xmm5, 055h
		vpshufd xmm8, xmm5, 0AAh
		vpshufd xmm6, xmm5, 000h

		vfmadd213ps xmm6, xmm0, xmm3
		vfmadd213ps xmm7, xmm1, xmm6
		vfmadd213ps xmm8, xmm2, xmm7

		vpblendvb xmm5, xmm8, xmm5, xmm4
		vmovaps [rbx], xmm5

		sub r8, 1
		add rcx, 4
		add rbx, 16
		xor r12, r12
		cmp r8, 0
		jg loop1

	ret ; Return.

	transform endp
 end