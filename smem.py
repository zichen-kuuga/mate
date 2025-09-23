from numpy import tile

# tileM = 256
# tileN = 128
# HeadDimQK = 128
# HeadDimV = 128

# tileM = 256
# tileN = 64
# HeadDimQK = 192
# HeadDimV = 128
# KStages = 1
# VStages = 1

# tileM = 256
# tileN = 64
# HeadDimQK = 160
# HeadDimV = 160
# KStages = 1
# VStages = 1

tileM = 128
tileN = 64
HeadDimQK = 256
HeadDimV = 256
KStages = 1
VStages = 1

Q = tileM * HeadDimQK
KV = tileN * HeadDimQK * KStages + HeadDimV * tileN * VStages
MMA = tileM * tileN * KStages
smem = (Q * 2 + KV * 2 + MMA * 2) / 1024
print(f"{smem=}")
