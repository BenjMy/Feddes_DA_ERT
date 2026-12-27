
C     Hydraulic redistribution by tree roots at night, added to CATHY by agroforestry.py.
C     The whole root system of a tree is one pathway (Couvreur et al., 2012); the conductance falls in dry
C     soil (Ryel et al., 2002). File 'hr': conductance (m/s of water per m of head), then one line per surface
C     node: tree number (0 = no tree root), depth of the tree roots (m), relative root density at this distance.
      IF (.NOT. HRREAD) THEN
         OPEN(987,FILE='hr',STATUS='OLD')
         READ(987,*) CHR
         NTREE=0
         DO I=1,NNOD
            READ(987,*) ITREE(I),ZHR(I),DHR(I)
            NTREE=MAX(NTREE,ITREE(I))
         END DO
         CLOSE(987)
         HRREAD=.TRUE.
      END IF
      DO IT=1,NTREE
C        HRW: share of the roots of the tree at each node; HRC: conductance factor; AHR: area of the root zone
         NL=0
         WS=0.0d0
         AHR=0.0d0
         DO I=1,NNOD
           IF (ITREE(I).EQ.IT .AND. ATMPOT(I).GE.0.0d0) THEN
             AHR=AHR+ARENOD(I)
             DO J=1,NSTR
               K=(J-1)*NNOD+I
               DEPTH=Z(I)-Z(K)
               IF (DEPTH.LT.ZHR(I)) THEN
                 IF (J.EQ.1) THEN
                   DZ=(Z(I)-Z(K+NNOD))/2.0d0
                 ELSE
                   DZ=(Z(K-NNOD)-Z(K+NNOD))/2.0d0
                 END IF
                 NL=NL+1
                 LHR(NL)=K
                 HRW(NL)=ARENOD(I)*DHR(I)*DZ*(1.0d0-DEPTH/ZHR(I))
     &                   *DEXP(-DEPTH/ZHR(I))
                 HRC(NL)=1.0d0/(1.0d0+
     &                   (MAX(0.0d0,-PSI(K))/100.0d0)**3.22d0)
                 WS=WS+HRW(NL)
               END IF
             END DO
           END IF
         END DO
C        flux between every pair of nodes, driven by the total head; the sum over the tree is zero
         IF (CHR.GT.0.0d0) THEN
           DO J=1,NL
             K=LHR(J)
             QHR=0.0d0
             DO J2=1,NL
               K2=LHR(J2)
               QHR=QHR+MAX(HRC(J),HRC(J2))*HRW(J2)*
     &             (PSI(K)+Z(K)-PSI(K2)-Z(K2))
             END DO
             QTRANIE(K)=QTRANIE(K)+CHR*AHR*HRW(J)*QHR/WS/WS
           END DO
         END IF
      END DO
