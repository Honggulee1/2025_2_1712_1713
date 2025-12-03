import numpy as np
import matplotlib.pyplot as plt

# 기본 설정
NX, NY = 60, 60
K_GROUND_MAX = 5
Z_CLEAR = 6
z_top = K_GROUND_MAX + Z_CLEAR + 1

# 지형 설정
def make_dem(kind):
    x = np.linspace(-1.0, 1.0, NX)
    y = np.linspace(-1.0, 1.0, NY)
    X, Y = np.meshgrid(x, y, indexing="ij")
    R2 = X**2 + Y**2

    if kind == "flat":
        dem = np.zeros((NX, NY))
    elif kind == "hill":
        dem = np.exp(-R2 / 0.15)
    elif kind == "ridge":
        dem = np.exp(-Y**2 / 0.05)
    elif kind == "valley":
        dem = -np.exp(-R2 / 0.15)
    elif kind == "cliff":
        dem = np.zeros((NX, NY))
        dem[X > 0] = 1.0
    elif kind == "two_hills":
        dem = (
            np.exp(-((X + 0.25)**2 + Y**2) / 0.08)
            + np.exp(-((X - 0.25)**2 + Y**2) / 0.08)
        )
    else:
        raise ValueError(f"unknown kind: {kind}")
    return dem

# DEM -> ground_k
def dem_to_ground_k(dem):
    H = dem.copy()
    mn = np.min(H)
    H -= mn
    mx = np.max(H)
    if mx < 1e-9:
        return np.zeros_like(H, dtype=int)
    H_norm = H / mx
    ground_k = np.rint(H_norm * K_GROUND_MAX).astype(int)
    ground_k = np.clip(ground_k, 0, K_GROUND_MAX)
    return ground_k

# 구름 상부
def make_top_bc():
    cx, cy = NX / 2, NY / 2
    sigma = 0.35 * NX
    top_bc = np.zeros((NX, NY))
    for i in range(NX):
        for j in range(NY):
            r2 = (i - cx)**2 + (j - cy)**2
            top_bc[i, j] = 1.0 + 0.5 * np.exp(-r2 / (2.0 * sigma**2))
    return top_bc

# 한 지형 케이스
def run_case(dem, kind, omega=1.85, ITERS=250, TRIALS_PER_SEED=25, seed=0):
    ground_k = dem_to_ground_k(dem)
    top_bc = make_top_bc()

    mp = [[[0.0]*z_top for _ in range(NY)] for _ in range(NX)]
    mp_bound = [[[True]*z_top for _ in range(NY)] for _ in range(NX)]

    for i in range(NX):
        for j in range(NY):
            gk = int(ground_k[i, j])
            for k in range(0, gk+1):
                mp_bound[i][j][k] = False
                mp[i][j][k] = 0.0
            mp_bound[i][j][z_top-1] = False
            mp[i][j][z_top-1] = float(top_bc[i, j])

    for i in range(NX):
        for j in range(NY):
            gk = int(ground_k[i, j])
            top_val = mp[i][j][z_top-1]
            span = (z_top-1) - gk
            if span <= 0:
                continue
            for k in range(gk+1, z_top-1):
                if mp_bound[i][j][k]:
                    t = (k - gk) / span
                    mp[i][j][k] = top_val * t

    for it in range(ITERS):
        if it % 50 == 0:
            print(f"[{kind}] SOR {it}/{ITERS}", flush=True)
        for parity in (0, 1):
            for i in range(NX):
                for j in range(NY):
                    for k in range(1, z_top-1):
                        if not mp_bound[i][j][k]:
                            continue
                        if ((i + j + k) & 1) != parity:
                            continue
                        left  = mp[i-1][j][k] if i-1 >= 0 else mp[i+1][j][k]
                        right = mp[i+1][j][k] if i+1 < NX else mp[i-1][j][k]
                        front = mp[i][j-1][k] if j-1 >= 0 else mp[i][j+1][k]
                        back  = mp[i][j+1][k] if j+1 < NY else mp[i][j-1][k]
                        down  = mp[i][j][k-1]
                        up    = mp[i][j][k+1]
                        new_phi = (left + right + front + back + up + down) / 6.0
                        mp[i][j][k] = (1.0-omega)*mp[i][j][k] + omega*new_phi

    phi = np.array(mp, float)

    E_mag = np.zeros((NX, NY))
    for i in range(NX):
        for j in range(NY):
            ks = int(ground_k[i, j])
            kf = min(ks+1, z_top-2)
            if 0 < i < NX-1:
                Ex = 0.5*(phi[i+1,j,kf] - phi[i-1,j,kf])
            else:
                Ex = phi[min(i+1,NX-1),j,kf] - phi[max(i-1,0),j,kf]
            if 0 < j < NY-1:
                Ey = 0.5*(phi[i,j+1,kf] - phi[i,j-1,kf])
            else:
                Ey = phi[i,min(j+1,NY-1),kf] - phi[i,max(j-1,0),kf]
            if kf+1 < z_top:
                Ez = phi[i,j,kf+1] - phi[i,j,kf]
            else:
                Ez = 0.0
            E_mag[i,j] = np.sqrt(Ex*Ex + Ey*Ey + Ez*Ez)

    Ehat = E_mag.copy()
    Eth_phys = np.full((NX, NY), 1.0e5)
    AUTO_E0 = True
    F_TARGET = 0.05
    eps = 1e-9

    if AUTO_E0:
        R = Eth_phys / np.maximum(Ehat, eps)
        R = R[np.isfinite(R)]
        if R.size:
            E0 = np.quantile(R, F_TARGET)
        else:
            E0 = 1.0e5
    else:
        E0 = 1.0e5

    Eth_hat = Eth_phys / max(E0, eps)
    ETA = 2.0
    TAU = 0.08
    x = (Ehat - Eth_hat) / TAU
    soft = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    w_att_map = (TAU * soft) ** ETA

    moves = []
    moves += [(0,0,-1)]
    moves += [(1,0,-1),(-1,0,-1),(0,1,-1),(0,-1,-1)]
    moves += [(1,1,-1),(1,-1,-1),(-1,1,-1),(-1,-1,-1)]
    moves += [(2,0,-1),(-2,0,-1),(0,2,-1),(0,-2,-1)]
    moves += [(2,1,-1),(2,-1,-1),(-2,1,-1),(-2,-1,-1),
              (1,2,-1),(1,-2,-1),(-1,2,-1),(-1,-2,-1)]
    moves += [(2,2,-1),(2,-2,-1),(-2,2,-1),(-2,-2,-1)]

    counts = np.zeros((NX, NY))
    np.random.seed(seed)

    for i0 in range(NX):
        for j0 in range(NY):
            for _ in range(TRIALS_PER_SEED):
                i, j, k = i0, j0, z_top-2
                while True:
                    pcurr = float(phi[i,j,k])
                    nexts, weights = [], []
                    for dx,dy,dk in moves:
                        ni,nj,nk = i+dx, j+dy, k+dk
                        if not (0 <= ni < NX and 0 <= nj < NY and 0 <= nk < z_top):
                            continue
                        dphi = pcurr - float(phi[ni,nj,nk])
                        if dphi <= 0.0:
                            w = 0.0
                        else:
                            step_len = (dx*dx + dy*dy + dk*dk)**0.5
                            base = dphi / max(step_len, 1e-9)
                            if step_len > 1.5:
                                w = base * 0.4
                            else:
                                w = base
                        nexts.append((ni,nj,nk))
                        weights.append(w)
                    if not nexts:
                        break
                    s = sum(weights)
                    if s <= 1e-12:
                        diffs = [pcurr - float(phi[ni,nj,nk]) for (ni,nj,nk) in nexts]
                        pick = int(np.argmax(diffs))
                    else:
                        r = np.random.random()*s
                        acc = 0.0
                        pick = 0
                        for idx,w in enumerate(weights):
                            acc += w
                            if r <= acc:
                                pick = idx
                                break
                    i,j,k = nexts[pick]
                    if (not mp_bound[i][j][k]) and (k != z_top-1):
                        counts[i,j] += w_att_map[i,j]
                        break
                    if k == 0:
                        counts[i,j] += w_att_map[i,j]
                        break

    print(f"[{kind}] total strike weight = {counts.sum():.3e}")
    return ground_k, counts

# 고도별 정규화
def normalize_by_height(counts, ground_k):
    counts_norm = np.zeros_like(counts)
    for k in range(K_GROUND_MAX + 1):
        mask = (ground_k == k)
        if mask.sum() == 0:
            continue
        m = counts[mask].mean()
        if m < 1e-12:
            counts_norm[mask] = 0.0
        else:
            counts_norm[mask] = counts[mask] / m
    return counts_norm

# 고도 vs strike 그래프
def plot_height_curve(counts, ground_k, kind):
    ks = np.arange(K_GROUND_MAX + 1)
    means = []
    for k in ks:
        mask = (ground_k == k)
        if mask.sum() == 0:
            means.append(np.nan)
        else:
            means.append(counts[mask].mean())
    means = np.array(means)

    plt.figure(figsize=(4,3))
    plt.plot(ks, means, marker="o")
    plt.xlabel("ground_k (height cell)")
    plt.ylabel("mean strike")
    plt.title(f"{kind}: height vs mean strike")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    terrain_kinds = ["flat", "hill", "ridge", "valley", "cliff", "two_hills"]

    for kind in terrain_kinds:
        print("\n====================")
        print(f"run kind = {kind}")
        dem = make_dem(kind)
        ground_k, counts = run_case(
            dem,
            kind,
            omega=1.85,
            ITERS=250,
            TRIALS_PER_SEED=25,
            seed=0,
        )

        counts_norm = normalize_by_height(counts, ground_k)

        # 2x2: DEM / ground_k / raw strikes / height-normalized strikes
        fig, axs = plt.subplots(2, 2, figsize=(8, 8))

        im0 = axs[0,0].imshow(dem.T, origin="lower", cmap="terrain")
        axs[0,0].set_title(f"{kind} dem")
        plt.colorbar(im0, ax=axs[0,0])

        im1 = axs[0,1].imshow(ground_k.T, origin="lower", cmap="viridis")
        axs[0,1].set_title(f"{kind} ground_k")
        plt.colorbar(im1, ax=axs[0,1])

        im2 = axs[1,0].imshow(counts.T, origin="lower", cmap="inferno")
        axs[1,0].set_title(f"{kind} strikes (raw)")
        plt.colorbar(im2, ax=axs[1,0])

        im3 = axs[1,1].imshow(counts_norm.T, origin="lower", cmap="coolwarm")
        axs[1,1].set_title(f"{kind} strikes / mean_by_height")
        plt.colorbar(im3, ax=axs[1,1])

        plt.tight_layout()
        plt.show()

        # 고도 vs mean strike 그래프
        plot_height_curve(counts, ground_k, kind)