import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pandas as pd
import xarray as xr

from dsd_simulator_edited import doppler_spectrum
from dsd_simulator_edited import linear_psd_zeroth_first_moments


#-----------------------------------------------------------------------
# Generate dataset
#-----------------------------------------------------------------------

# LWC in g/m^3
def lwc(N_cm3, r_um, sigma):
    return 4/3*np.pi*1000*(N_cm3*1e6)*(r_um*1e-6)**3*np.exp(4.5*sigma**2)*1e3


# Dynamic parameters
w_air_list = [-1.0, 0.0, 1.0]
sigma_t_list = [0.2]
snr_list = [-10, 0, 10]


# Dynamic parameters for 1000 PSD configurations
#w_air_list = np.round(np.arange(-1, 1.01, 0.2), 1)
#sigma_t_list = [0.1, 0.2, 0.3]
#snr_list = [-10, 0, 10]


# Cloud and drizzle classes
cloud_types = {"maritime": dict(N=(75, 100), r=10),
               "continental": dict(N=(250, 500), r=5)}

drizzle_classes = {"embryonic": dict(N=(0.005, 0.05), r=(26, 35), sigma=[0.15]),
                   "acc1": dict(N=(0.005, 0.5), r=(36, 50), sigma=[0.15, 0.25, 0.35]),
                   "acc2": dict(N=(0.005, 0.5), r=(51, 250), sigma=[0.35, 0.40, 0.45])}


n_per_cloud_type = 5
psd_configs = []

rng = np.random.default_rng(57)

for cloud_type, c in cloud_types.items():

    # Cloud-only configurations
    for i in range(n_per_cloud_type):

        Nc = rng.choice(c["N"])
        rc = c["r"]

        psd_configs.append({"cloud": (Nc * 1e6, 0.35, rc * 1e-6),
                            "drizzle": (0.0, 0.35, 50e-6),
                            "cloud_type": cloud_type,
                            "drizzle_class": "none",
                            "label": 0})

    # Cloud-drizzle configurations
    for drizzle_class, d in drizzle_classes.items():

        for i in range(n_per_cloud_type):

            Nc = rng.choice(c["N"])
            rc = c["r"]

            Nd_min = np.log10(d["N"][0])
            Nd_max = np.log10(d["N"][1])
            Nd = 10 ** rng.uniform(Nd_min, Nd_max)

            rd_min = d["r"][0]
            rd_max = d["r"][1]
            rd = rng.uniform(rd_min, rd_max)

            sigma_d = rng.choice(d["sigma"])

            if drizzle_class == "embryonic":
                label = 1
            elif drizzle_class == "acc1":
                label = 2
            else:
                label = 3

            psd_configs.append({"cloud": (Nc * 1e6, 0.35, rc * 1e-6),
                                "drizzle": (Nd * 1e6, sigma_d, rd * 1e-6),
                                "cloud_type": cloud_type,
                                "drizzle_class": drizzle_class,
                                "label": label})

# Shuffle configurations
rng.shuffle(psd_configs)

print(f"Total PSD configurations: {len(psd_configs)}")

# -----------------------------------------------------------------------
# Generate Doppler spectra and calculate spectral moments
# -----------------------------------------------------------------------

spectra = []
data = []

for i, config in enumerate(psd_configs):

    np.random.seed(i)

    cloud = config["cloud"]
    drizzle = config["drizzle"]

    for w_air in w_air_list:
        for sigma_t in sigma_t_list:
            for snr in snr_list:

                result = doppler_spectrum(
                    cloud,
                    drizzle,
                    sigma_t=sigma_t,
                    w=w_air,
                    SNR_dB=snr,
                    Z_max_db=50.0,
                    navg=20,
                    v_max=5.0,
                    nv=512
                )

                # 1. Unpacks simulation results    
                (r, Nc, Nd, v, Sw, S_noisy, S_hs, S_hs2,
                 chi, energy_ok, thr, thr2, Sw_cloud, Sw_drizzle,
                 SQ_cloud, SQ_drizzle) = result

                # 2. Calculates moments
                m_clean = linear_psd_zeroth_first_moments(Sw, v)
                m_hs = linear_psd_zeroth_first_moments(S_hs, v)
                m_hs2 = linear_psd_zeroth_first_moments(S_hs2, v)

                # 3. Store spectra and PSD values
                spectra.append({
                    "clean": Sw,
                    "noisy": S_noisy,
                    "hs": S_hs,
                    "hs2": S_hs2,

                    "Sw_cloud": Sw_cloud,
                    "Sw_drizzle": Sw_drizzle,
                    "SQ_cloud": SQ_cloud,
                    "SQ_drizzle": SQ_drizzle,
                })

                # 4. Store parameters and moments
                data.append({
                    "spectrum_id": len(data),
                    "psd_id": i,

                    "cloud_type": config["cloud_type"],
                    "drizzle_class": config["drizzle_class"],
                    "label": config["label"],

                    "w_air": w_air,
                    "sigma_t": sigma_t,
                    "snr": snr,

                    "cloud_N_cm3": cloud[0] * 1e-6,
                    "cloud_N": cloud[0],
                    "cloud_sigma": cloud[1],
                    "cloud_r_um": cloud[2] * 1e6,
                    "cloud_r": cloud[2],

                    "drizzle_N_cm3": drizzle[0] * 1e-6,
                    "drizzle_N": drizzle[0],
                    "drizzle_sigma": drizzle[1],
                    "drizzle_r_um": drizzle[2] * 1e6,
                    "drizzle_r": drizzle[2],
                    "drizzle_present": int(drizzle[0] > 0),

                    "chi": float(chi),
                    "energy_ok": energy_ok,
                    "noise_threshold": float(thr),
                    "noise_threshold_2": float(thr2),

                    # Clean spectrum moments
                    "Z_clean": (10 * np.log10(m_clean[0] + 1e-20)).item(),
                    "v_clean": m_clean[1].item(),
                    "sw_clean": m_clean[2].item(),
                    "skew_clean": m_clean[3].item(),
                    "kurt_clean": m_clean[4].item(),

                    # HS spectrum moments
                    "Z_hs": (10 * np.log10(m_hs[0] + 1e-20)).item(),
                    "v_hs": m_hs[1].item(),
                    "sw_hs": m_hs[2].item(),
                    "skew_hs": m_hs[3].item(),
                    "kurt_hs": m_hs[4].item(),

                    # HS2 spectrum moments
                    "Z_hs2": (10 * np.log10(m_hs2[0] + 1e-20)).item(),
                    "v_hs2": m_hs2[1].item(),
                    "sw_hs2": m_hs2[2].item(),
                    "skew_hs2": m_hs2[3].item(),
                    "kurt_hs2": m_hs2[4].item(),
                })

print(f"Total Doppler spectra: {len(spectra)}")


# -----------------------------------------------------------------------
# Build xarray dataset
# -----------------------------------------------------------------------

# Convert spectra into NumPy arrays
sw = np.array([s["clean"] for s in spectra], dtype=np.float32)
s_noisy = np.array([s["noisy"] for s in spectra], dtype=np.float32)
s_hs = np.array([s["hs"] for s in spectra], dtype=np.float32)
s_hs2 = np.array([s["hs2"] for s in spectra], dtype=np.float32)

sw_cloud = np.array([s["Sw_cloud"] for s in spectra], dtype=np.float32)
sw_drizzle = np.array([s["Sw_drizzle"] for s in spectra], dtype=np.float32)
sq_cloud = np.array([s["SQ_cloud"] for s in spectra], dtype=np.float32)
sq_drizzle = np.array([s["SQ_drizzle"] for s in spectra], dtype=np.float32)

# Create xarray dataset
ds = xr.Dataset(
    {
        "Sw": (("sample", "velocity"), sw),
        "S_noisy": (("sample", "velocity"), s_noisy),
        "S_hs": (("sample", "velocity"), s_hs),
        "S_hs2": (("sample", "velocity"), s_hs2),

        "Sw_cloud": (("sample", "velocity"), sw_cloud),
        "Sw_drizzle": (("sample", "velocity"), sw_drizzle),
        "SQ_cloud": (("sample", "velocity"), sq_cloud),
        "SQ_drizzle": (("sample", "velocity"), sq_drizzle),
    },
    coords={
        "sample": np.arange(len(spectra)),
        "velocity": v.astype(np.float32)
    }
)

# Add metadata, PSD parameters, labels and moments
data_df = pd.DataFrame(data)

for column in data_df.columns:
    ds[column] = ("sample", data_df[column].to_numpy())

# Add units
for var in ["Sw", "S_noisy", "S_hs", "S_hs2", "Sw_cloud", "Sw_drizzle", "SQ_cloud", "SQ_drizzle"]:
    ds[var].attrs["units"] = "mm^6 m^-3 (m s)^-1"

# Add descriptions
ds["label"].attrs["long_name"] = "Drizzle class label"
ds["label"].attrs["description"] = "0: cloud-only, 1: embryonic, 2: acc1, 3: acc2"

ds.attrs["description"] = "Cloud-drizzle Doppler spectra simulation dataset"
ds.attrs["number_of_psd_configurations"] = len(psd_configs)
ds.attrs["number_of_spectra"] = len(spectra)

# Save dataset
ds.to_netcdf("cloud_drizzle_dataset.nc")

#print(ds.variables)

#print(list(ds.data_vars))

# Prints: ['Sw', 'S_noisy', 'S_hs', 'S_hs2', 'Sw_cloud', 'Sw_drizzle', 'SQ_cloud', 'SQ_drizzle', 'spectrum_id', 'psd_id', 'cloud_type', 'drizzle_class', 'label', 'w_air', 'sigma_t', 'snr', 'cloud_N_cm3', 'cloud_N', 'cloud_sigma', 'cloud_r_um', 'cloud_r', 'drizzle_N_cm3', 'drizzle_N', 'drizzle_sigma', 'drizzle_r_um', 'drizzle_r', 'drizzle_present', 'chi', 'energy_ok', 'noise_threshold', 'noise_threshold_2', 'Z_clean', 'v_clean', 'sw_clean', 'skew_clean', 'kurt_clean', 'Z_hs', 'v_hs', 'sw_hs', 'skew_hs', 'kurt_hs', 'Z_hs2', 'v_hs2', 'sw_hs2', 'skew_hs2', 'kurt_hs2']


# -----------------------------------------------------------------------
# Plot dataset overview considering chi
# -----------------------------------------------------------------------

# One spectrum per PSD configuration
_, first = np.unique(ds["psd_id"].values, return_index=True)
dp = ds.isel(sample=first)

# Drizzle cases only
dd = dp.isel(sample=np.where(dp["drizzle_present"].values == 1)[0])

chi_db = 10 * np.log10(dd["chi"].values)

fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# (a) Drizzle parameter space, coloured by chi
sc = axs[0].scatter(dd["drizzle_r_um"].values, dd["drizzle_N_cm3"].values,c=chi_db, s=35, cmap="rainbow", edgecolors="k" )

axs[0].set_yscale("log")
axs[0].set_xlabel(r"Drizzle median radius $r_d$ ($\mu$m)")
axs[0].set_ylabel(r"Drizzle number concentration $N_d$ (cm$^{-3}$)")
axs[0].set_title(r"(a) Drizzle parameters coloured by $\chi$")
axs[0].grid(alpha=0.3)

plt.colorbar(sc, ax=axs[0], label=r"$\chi$ [dB]")

# (b) Cloud combinations and their frequency
pairs = np.stack([dp["cloud_N_cm3"].values.round(),
    dp["cloud_r_um"].values.round()], axis=1)

combos, counts = np.unique(pairs, axis=0, return_counts=True)

labels = [f"{int(n)} cm$^{{-3}}$\n{int(r)} µm" for n, r in combos]

axs[1].bar(labels, counts, color="royalblue")
axs[1].set_ylabel("Number of PSD configurations")
axs[1].set_title("(b) Cloud combinations ($N_c$, $r_c$)")
axs[1].grid(alpha=0.3, axis="y")

# (c) Chi distribution
axs[2].hist(chi_db, bins=20, color="mediumseagreen", edgecolor="k")
axs[2].set_xlabel(r"$\chi$ [dB]")
axs[2].set_ylabel("Number of PSD configurations")
axs[2].set_title("(c) Chi distribution")
axs[2].grid(alpha=0.3)
fig.suptitle(
    "Dataset inspection: Drizzle PSD parameters and reflectivity ratio\n"
    "Standard dataset generation, without LWC criteria",
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
#plt.savefig("dataset_inspection_standard_generation_chi.png", dpi=300)
#plt.show()

# -----------------------------------------------------------------------
# Dataset inspection: Extract PSD parameters and calculate LWC
# -----------------------------------------------------------------------


# One spectrum per PSD configuration
_, first = np.unique(ds["psd_id"].values, return_index=True)
dp = ds.isel(sample=first)

# Cloud parameters
Nc = dp["cloud_N_cm3"].values
rc = dp["cloud_r_um"].values
sigma_c = dp["cloud_sigma"].values

# Drizzle parameters
Nd = dp["drizzle_N_cm3"].values
rd = dp["drizzle_r_um"].values
sigma_d = dp["drizzle_sigma"].values

cloud_type = dp["cloud_type"].values
drizzle_class = dp["drizzle_class"].values

# Calculate LWC
LWC_c = lwc(Nc, rc, sigma_c)
LWC_d = lwc(Nd, rd, sigma_d)

# Exclude cloud-only configurations from drizzle plots
mask = drizzle_class != "none"


# -----------------------------------------------------------------------
# Drizzle PSD parameters and LWC
# -----------------------------------------------------------------------

colors = {
    "embryonic": "royalblue",
    "acc1": "darkorange",
    "acc2": "mediumseagreen"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# (a) Drizzle N and r, coloured by drizzle class

for cls, color in colors.items():
    idx = mask & (drizzle_class == cls)
    ax1.scatter(Nd[idx], rd[idx], label=cls, color=color, alpha=0.8, s=50)

ax1.set_xscale("log")
ax1.set_xlabel(r"Drizzle number concentration $N_d$ (cm$^{-3}$)")
ax1.set_ylabel(r"Drizzle median radius $r_d$ ($\mu$m)")
ax1.set_title("(a) Drizzle PSD configurations by class")
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(title="Drizzle class")


# (b) Drizzle N and r, coloured by LWC

sc = ax2.scatter(Nd[mask], rd[mask], c=LWC_d[mask], cmap="rainbow", norm=LogNorm(),marker="o", s=50, edgecolors="black", linewidths=0.5)

ax2.set_xscale("log")
ax2.set_xlabel(r"Drizzle number concentration $N_d$ (cm$^{-3}$)")
ax2.set_ylabel(r"Drizzle median radius $r_d$ ($\mu$m)")
ax2.set_title("(b) Drizzle PSD configurations by LWC")
ax2.grid(True, which="both", alpha=0.3)

cbar = fig.colorbar(sc, ax=ax2)
cbar.set_label(r"Drizzle LWC (g m$^{-3}$)")

fig.suptitle(
    "Dataset Inspection: Drizzle PSD parameters by class and LWC amount\n"
    "Standard dataset generation, without LWC criteria",
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
#plt.savefig("dataset_inspection_generic_dataset_drizzle_PSD_LWC.png", dpi=300)
#plt.show()


# -----------------------------------------------------------------------
# Cloud PSD parameters and LWC
# -----------------------------------------------------------------------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# (a) Cloud N and r, coloured by cloud type

cloud_colors = {"maritime": "royalblue",
                "continental": "darkorange"}

for ct, color in cloud_colors.items():
    idx = cloud_type == ct
    ax1.scatter(rc[idx], Nc[idx], label=ct, color=color, alpha=0.8, s=50)

ax1.set_xlabel(r"Cloud median radius $r_c$ ($\mu$m)")
ax1.set_ylabel(r"Cloud number concentration $N_c$ (cm$^{-3}$)")
ax1.set_title("(a) Cloud PSD configurations")
ax1.grid(True, alpha=0.3)
ax1.legend(title="Cloud type")


# (b) Cloud N and r, coloured by LWC

sc = ax2.scatter(rc, Nc, c=LWC_c, cmap="rainbow", norm=LogNorm(), s=50, edgecolors="black", linewidths=0.5)

ax2.set_xlabel(r"Cloud median radius $r_c$ ($\mu$m)")
ax2.set_ylabel(r"Cloud number concentration $N_c$ (cm$^{-3}$)")
ax2.set_title("(b) Cloud PSD configurations by LWC")
ax2.grid(True, alpha=0.3)

cbar = fig.colorbar(sc, ax=ax2)
cbar.set_label(r"Cloud LWC (g m$^{-3}$)")

fig.suptitle(
    "Dataset Inspection: Cloud PSD parameters and LWC\n"
    "Standard dataset generation, without LWC criteria",
    fontsize=12)

plt.tight_layout(rect=[0, 0, 1, 0.95])
#plt.savefig("dataset_inspection__cloud_PSD_LWC.png", dpi=300)
#plt.show()


# -----------------------------------------------------------------------
# Relationships between cloud and drizzle PSD parameters
# -----------------------------------------------------------------------

fig, axs = plt.subplots(1, 2, figsize=(13, 5))

# (a) Drizzle N vs cloud N

for cls, color in colors.items():
    idx = mask & (drizzle_class == cls)
    axs[0].scatter(Nc[idx], Nd[idx], label=cls, color=color, s=50, alpha=0.8)

axs[0].set_xlabel(r"Cloud number concentration $N_c$ (cm$^{-3}$)")
axs[0].set_ylabel(r"Drizzle number concentration $N_d$ (cm$^{-3}$)")
axs[0].set_title("(a) Drizzle vs. cloud number concentration")
axs[0].legend(title="Drizzle class")
axs[0].set_xlim(0, 600)
axs[0].grid(True, alpha=0.3)


# (b) Drizzle radius vs cloud N

for cls, color in colors.items():
    idx = mask & (drizzle_class == cls)
    axs[1].scatter(Nc[idx], rd[idx], label=cls, color=color, s=55, alpha=0.8)

axs[1].set_xlabel(r"Cloud number concentration $N_c$ (cm$^{-3}$)")
axs[1].set_ylabel(r"Drizzle median radius $r_d$ ($\mu$m)")
axs[1].set_title("(b) Drizzle radius vs. cloud number concentration")
axs[1].legend(title="Drizzle class")
axs[1].set_xlim(0, 600)
axs[1].grid(True, alpha=0.3)

fig.suptitle(
    "Dataset Inspection: Relationships between cloud and drizzle PSD parameters\n"
    "Standard dataset generation, without LWC criteria",
    fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
#plt.savefig("dataset_inspection_cloud_drizzle_relationships.png", dpi=300)
plt.show()