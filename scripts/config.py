"""
Metis — central configuration.

Single source of truth for:
  - the 22 flowburst features (`FULL_FEATURE_COLS`)
  - non-feature columns that must be excluded from feature matrices
  - the device-type taxonomy (28 in-scope devices grouped into 6 types)
  - per-device first-pass DBSCAN parameters
  - per-device-type reduced (second-pass) DBSCAN parameters and Eps/MinPts
    grid ranges used during Dunn-index search

All consolidated stage scripts (s1.1 / s1.2 / s2 / s3) import from here.
"""

# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

# Full 22-feature flowburst representation, in canonical order.
FULL_FEATURE_COLS = [
    # Byte-volume (6)
    "meanBytes", "minBytes", "maxBytes",
    "medAbsDev", "skewLength", "kurtosisLength",
    # Timing (5)
    "meanTBP", "varTBP", "medianTBP",
    "kurtosisTBP", "skewTBP",
    # Directional (11)
    "network_total", "network_in", "network_out",
    "network_external", "network_local",
    "network_in_local", "network_out_local",
    "meanBytes_out_external", "meanBytes_in_external",
    "meanBytes_out_local", "meanBytes_in_local",
]

# Columns present in standardized CSVs that are NOT features.
EXCLUDE_COLS = [
    "device", "state", "event", "start_time",
    "protocol", "hosts", "remote_port", "trans_protocol",
]

# Relative-importance threshold for feature unioning at stage 3.
RI_THRESHOLD = 0.20


# ----------------------------------------------------------------------------
# Device taxonomy (28 in-scope devices, 6 types)
# ----------------------------------------------------------------------------
#
# Device names use lowercase-with-hyphens and must match the directory
# names in `data/standardized/{device}/`. The 3 excluded devices listed in
# the paper (iKettle, Meross Dooropener, Nest Thermostat) are not part of
# any device-type aggregation and are intentionally absent here.

DEVICE_TYPES = {
    "plugs": [
        "amazon-plug",
        "tplink-plug",
        "twemo-plug",
    ],
    "speakers": [
        "echoshow5",
        "echospot",
        "google-home-mini",
    ],
    "hubs": [
        "aqara-hub",
        "ikea-hub",
        "smartthings-hub",
        "switchbot-hub",
    ],
    "bulbs": [
        "bulb1",
        "gosund-bulb",
        "magichome-strip",
        "smartlife-bulb",
        "tplink-bulb",
    ],
    "doorbells": [
        "icsee-doorbell",
        "ring-doorbell",
        "ubell-doorbell",
    ],
    "cameras": [
        "dlink-camera",
        "lefun-camera",
        "microseven-camera",
        "ring-camera",
        "tuya-camera",
        "wyze-camera",
        "yi-camera",
    ],
}


def get_devices_for_type(device_type):
    """Return the list of device names for a given device-type key."""
    return DEVICE_TYPES.get(device_type, [])


def get_type_for_device(device_name):
    """Return the device-type key for a given device, or None."""
    for t, devs in DEVICE_TYPES.items():
        if device_name in devs:
            return t
    return None


def all_devices():
    """Return all 28 in-scope devices as a flat list."""
    out = []
    for devs in DEVICE_TYPES.values():
        out.extend(devs)
    return out


# ----------------------------------------------------------------------------
# Stage 1.1 — first-step per-device DBSCAN parameters
# ----------------------------------------------------------------------------
#
# The first-pass clustering uses all 22 features. Eps values follow
# BehavIoT's (IMC '23) per-device selections (the values used in BehavIoT's `s5`
# stage). `FIRST_PASS_DEFAULT_EPS` is used for any device whose Eps is
# not explicitly listed; per-device overrides go in `FIRST_PASS_EPS`.

FIRST_PASS_DEFAULT_EPS = 5
FIRST_PASS_MIN_SAMPLES = 5

FIRST_PASS_EPS = {'gosund-bulb1':4, 'amazon-plug':6, 'switchbot-hub':6.5, 'meross-dooropener':6,
        'echospot':2, 'yi-camera':15,'tplink-plug':10,'magichome-strip':1, 
        'microseven-camera':6, 'icsee-doorbell':10, 'aqara-hub':2, 'nest-tstat':1.3,'tplink-bulb':10,
        'google-home-mini':20, 'smartthings-hub':0.3,'wyze-cam':15, 'tuya-camera':15, 'smartlife-bulb':3,
        'lefun-cam-wired':6, 'dlink-camera':8,'echoshow5':0.75,'ring-doorbell':20, 't-wemo-plug':10,
        'ubell-doorbell':15,'wansview-cam-wired':5, 'ring-camera':20,'echoplus':0.5,
        'ikettle':3}


def first_pass_eps(device_name):
    return FIRST_PASS_EPS.get(device_name, FIRST_PASS_DEFAULT_EPS)


# ----------------------------------------------------------------------------
# Stage 4 — reduced (second-pass) DBSCAN per device-type
# ----------------------------------------------------------------------------
#
# `chosen` is the (eps, min_samples) pair selected after the Dunn-index
# grid search; `eps_grid` and `min_samples_grid` define the search ranges
# used during `--mode tune`. Values are extracted from the original 12
# per-type scripts.

REDUCED_DBSCAN = {
    "plugs": {
        "chosen":           {"eps": 3, "min_samples": 30},
        "eps_grid":         range(1, 11),
        "min_samples_grid": range(16, 33),
    },
    "speakers": {
        "chosen":           {"eps": 4, "min_samples": 16},
        "eps_grid":         range(1, 20),
        "min_samples_grid": range(15, 31),
    },
    "hubs": {
        "chosen":           {"eps": 3, "min_samples": 38},
        "eps_grid":         range(1, 8),
        "min_samples_grid": range(20, 39),
    },
    "bulbs": {
        "chosen":           {"eps": 1, "min_samples": 18},
        "eps_grid":         range(1, 21),
        "min_samples_grid": range(18, 35),
    },
    "doorbells": {
        "chosen":           {"eps": 4, "min_samples": 18},
        "eps_grid":         range(1, 21),
        "min_samples_grid": range(18, 35),
    },
    "cameras": {
        "chosen":           {"eps": 4, "min_samples": 26},
        "eps_grid":         range(1, 21),
        "min_samples_grid": range(21, 42),
    },
}
