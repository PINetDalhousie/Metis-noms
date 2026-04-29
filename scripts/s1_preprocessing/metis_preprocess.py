#!/usr/bin/env python3
"""
Metis Stage 1 — preprocessing (single-file consolidation).

End-to-end preprocessing from raw PCAPs to per-device standardized CSVs that subsequent stages 1 consume. 
The pipeline follows -> (DNS/TLS extraction -> per-packet decoding with hostname tagging-> flowburst feature extraction -> z-score standardization)

Stages (selected via `--stage`):
  split       80/20 train/test split of activity PCAPs (optional helper).
  decode-dns  Build IP -> hostname dictionary from DNS responses and TLS
              SNI extensions across all PCAPs in `inputs/dns.txt`.
  decode-idle Decode idle PCAPs into per-flowburst text files.
  decode-act  Decode activity (train + test) PCAPs into per-flowburst
              text files.
  features    Aggregate decoded flowbursts into per-device feature CSVs
              (one row per flowburst).
  standardize z-score scale features and split idle into train/test;
              writes `data/standardized/{device}/*.csv`.
  all         Run decode-dns -> decode-idle -> decode-act -> features
              -> standardize.

Usage (full preprocessing):
    python3 metis_preprocess.py
"""

import argparse
import ipaddress
import os
import pickle
import random
import shutil
import sys
import time
import warnings
from multiprocessing import Pool, Process
from subprocess import PIPE, Popen

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from statsmodels import robust

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# Constants
# ============================================================================

# 22 features + metadata columns produced per flowburst.
FEATURE_COLS = [
    "meanBytes", "minBytes", "maxBytes", "medAbsDev",
    "skewLength", "kurtosisLength",
    "meanTBP", "varTBP", "medianTBP", "kurtosisTBP", "skewTBP",
    "network_total", "network_in", "network_out",
    "network_external", "network_local",
    "network_in_local", "network_out_local",
    "meanBytes_out_external", "meanBytes_in_external",
    "meanBytes_out_local", "meanBytes_in_local",
]
META_COLS = [
    "device", "state", "event", "start_time",
    "remote_ip", "remote_port", "trans_protocol",
    "raw_protocol", "protocol", "hosts",
]
ALL_COLS = FEATURE_COLS + META_COLS

# idle traces from the dataset span Sep 3, 2021 13:00 UTC -> Sep 8, 2021 13:00 UTC.
# Set to None (via --no-time-filter) to disable.
IDLE_TIME_WINDOW = (1630688400, 1631120400)
IDLE_SPLIT_TIME = 1631034000

# Special IPs that dataset treats as "router-side".
ROUTER_IPS = {"129.10.227.248", "129.10.227.207"}

# Hostname overrides where reverse-DNS or whois fail.
SPECIAL_IP_HOSTS = {
    "8.8.8.8": "dns.google",
    "155.33.33.75": "neu.edu",
    "155.33.33.70": "neu.edu",
    "54.149.5.31": "mq.gw.tuyaus.com",
    "34.211.189.2": "m2.tuyaus.com",
    "52.206.147.85": "a1piwaqdydua5q.iot.us-east-1.amazonaws.com",
}

BURST_THRESHOLD = 1.0  # seconds of inter-packet idle that breaks a burst


# ============================================================================
# Helpers
# ============================================================================

def read_mac_address(devices_txt):
    """
    Read MAC -> device mapping from `inputs/devices.txt` (space-separated,
    one per line; lines beginning with '#' or 'REM' are ignored). Returns
    a dict keyed by device name with normalized MAC addresses as values.
    """
    mac_dic = {}
    if not os.path.isfile(devices_txt):
        sys.exit(f"[ERROR] devices file not found: {devices_txt}")
    with open(devices_txt, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or line.lower().startswith("rem"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            mac, dev = parts[0], parts[1]
            # Normalize 1-digit MAC octets (e.g. "a:b:c:d:e:f" -> "0a:0b:..").
            if len(mac) != 17:
                octets = mac.split(":")
                octets = [o if len(o) == 2 else "0" + o for o in octets]
                mac = ":".join(octets)
            mac_dic[dev] = mac.lower()
    if not mac_dic:
        sys.exit(f"[ERROR] no MAC entries parsed from {devices_txt}")
    print(f"[OK] loaded {len(mac_dic)} device MAC entries from {devices_txt}")
    return mac_dic


def validate_ip(addr):
    try:
        ipaddress.ip_address(addr)
        return True
    except ValueError:
        return False


def is_local(ip_src, ip_dst):
    """Both endpoints private, or one private + one of the router IPs."""
    try:
        src_priv = ipaddress.ip_address(ip_src).is_private
        dst_priv = ipaddress.ip_address(ip_dst).is_private
    except ValueError:
        return True
    if src_priv and dst_priv:
        return True
    if src_priv and ip_dst in ROUTER_IPS:
        return True
    if dst_priv and ip_src in ROUTER_IPS:
        return True
    return False


def dig_x(ip):
    """Reverse-DNS via `dig -x`. Returns the first answer or '' on failure."""
    try:
        proc = Popen(["dig", "-x", ip, "+short"], stdout=PIPE, stderr=PIPE)
        out, _ = proc.communicate()
        return out.decode("utf-8").split("\n")[0]
    except Exception:
        return ""


# ============================================================================
# Stage: split (optional helper)
# ============================================================================

def stage_split(activity_dir, train_dir, test_dir, ratio=0.8):
    """80/20 train/test split of activity PCAPs (per-event, randomized)."""
    if not os.path.isdir(activity_dir):
        sys.exit(f"[ERROR] activity dir not found: {activity_dir}")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    rng = random.Random(0)
    for device in sorted(os.listdir(activity_dir)):
        dev_path = os.path.join(activity_dir, device)
        if not os.path.isdir(dev_path):
            continue
        for activity in sorted(os.listdir(dev_path)):
            act_path = os.path.join(dev_path, activity)
            if not os.path.isdir(act_path):
                continue
            files = [f for f in os.listdir(act_path) if f.endswith(".pcap")]
            if not files:
                continue
            rng.shuffle(files)
            split_at = int(len(files) * ratio)

            for sub, sub_files in [(train_dir, files[:split_at]),
                                   (test_dir,  files[split_at:])]:
                target = os.path.join(sub, device, activity)
                os.makedirs(target, exist_ok=True)
                for f in sub_files:
                    shutil.copy(os.path.join(act_path, f),
                                os.path.join(target, f))
    print(f"[OK] split {activity_dir} -> {train_dir} / {test_dir}")


# ============================================================================
# Stage: decode-dns  (build the IP -> hostname dictionary)
# ============================================================================

def _hostname_extract(pcaps):
    """For one device's PCAPs, run tshark to harvest DNS A and TLS SNI."""
    ip_host = {}
    for pcap in pcaps:
        dns = os.popen(
            'tshark -r %s -Y "dns&&dns.a" -T fields '
            '-e dns.qry.name -e dns.a -e frame.time_epoch' % pcap
        ).read().splitlines()
        tls = os.popen(
            'tshark -r %s -Y "tls.handshake.extensions_server_name" -T fields '
            '-e tls.handshake.extensions_server_name -e ip.dst '
            '-e frame.time_epoch' % pcap
        ).read().splitlines()
        for line in dns + tls:
            parts = line.split("\t")
            if len(parts) < 3 or parts[0].startswith("192.168."):
                continue
            host, ips, ts = parts[0], parts[1], parts[-1]
            for ip in ips.split(","):
                ip_host.setdefault(ip, []).append((host, ts))
    return ip_host


def stage_decode_dns(dns_txt, out_model_path):
    """Build per-device IP->hostname dict from DNS/TLS traffic in PCAPs."""
    if not os.path.isfile(dns_txt):
        sys.exit(f"[ERROR] DNS manifest not found: {dns_txt}")

    by_device = {}
    with open(dns_txt) as f:
        for line in f:
            pcap = line.strip()
            if not pcap.endswith(".pcap") or not os.path.isfile(pcap):
                continue
            dev = os.path.basename(os.path.dirname(os.path.dirname(pcap)))
            by_device.setdefault(dev, []).append(pcap)

    ip_hosts_all = {}
    for dev, pcaps in by_device.items():
        print(f"[decode-dns] {dev}: {len(pcaps)} PCAPs")
        ip_hosts_all[dev] = _hostname_extract(pcaps)

    os.makedirs(os.path.dirname(out_model_path), exist_ok=True)
    with open(out_model_path, "wb") as f:
        pickle.dump(ip_hosts_all, f)
    print(f"[OK] {len(ip_hosts_all)} device(s) -> {out_model_path}")


# ============================================================================
# Stage: decode-idle / decode-act (PCAP -> per-flowburst text files)
# ============================================================================

def _resolve_host(ip_src, ip_dst, ip_host, count, cur_time, whois_set):
    """Match outbound destination to a hostname (or 'local'/'Multicast')."""
    try:
        if ipaddress.ip_address(ip_dst).is_multicast:
            return "Multicast"
    except ValueError:
        return ""
    if is_local(ip_src, ip_dst):
        count["local"] += 1
        return "local"
    if ipaddress.ip_address(ip_dst).is_private:
        return ""

    if ip_dst in ip_host:
        entry = ip_host[ip_dst]
        if not isinstance(entry, list) or entry == "":
            host = entry if entry else ""
            if host == "":
                count["blank"] += 1
            elif ip_dst in whois_set:
                count["whois"] += 1
            else:
                count["prior"] += 1
            return host
        # entry is list of (host, ts) tuples; pick the most-recent prior entry
        host = ""
        for h, ts in sorted(entry, key=lambda t: t[1]):
            if cur_time >= ts:
                host = h
            else:
                break
        if host == "":
            count["after"] += 1
            host = sorted(entry, key=lambda t: t[1])[0][0]
        else:
            count["prior"] += 1
        return host

    # Last resort: reverse-DNS via whois
    dig = dig_x(ip_dst)
    if dig:
        host = dig.lower().rstrip(".")
        ip_host[ip_dst] = host
        whois_set.add(ip_dst)
        count["whois"] += 1
        return host
    ip_host[ip_dst] = ""
    count["blank"] += 1
    return ""


def _key_generate(packet):
    """5-tuple key (proto, src, sport, dst, dport), normalized for direction."""
    try:
        key = (packet[10],
               ipaddress.ip_address(packet[6]), packet[8],
               ipaddress.ip_address(packet[7]), packet[9])
    except Exception:
        return (0, 0, 0, 0, 0)
    if key[3].is_private and not key[1].is_private:
        key = (key[0], key[3], key[4], key[1], key[2])
    elif key[3].is_private and key[1].is_private and key[3] > key[1]:
        key = (key[0], key[3], key[4], key[1], key[2])
    return (key[0], str(key[1]), key[2], str(key[3]), key[4])


def _rm_retrans_dup(flows):
    """Drop TCP retransmits / duplicate ACKs and recompute inter-packet times."""
    for k in list(flows.keys()):
        ts = flows[k][:, 1].astype(float)
        diff = np.array([0.0] + [ts[i + 1] - ts[i] for i in range(len(ts) - 1)])
        flows[k][:, 2] = np.round(diff, 6)
        keep = []
        for row in flows[k]:
            if len(row) != 14:
                keep.append(False)
                continue
            expert = row[-2]
            keep.append(not (expert and ("retransmission" in expert
                                         or "Duplicate ACK" in expert)))
        flows[k] = flows[k][keep]
        flows[k] = np.delete(flows[k], -2, 1)  # drop expert-info column
    return flows


def _extract_single(pcap_array):
    """Group packets into flows by 5-tuple."""
    result = {}
    for packet in pcap_array:
        k = _key_generate(packet)
        if k[0] == 0:
            continue
        result.setdefault(k, []).append(packet)
    result = {k: np.array(v) for k, v in result.items()}
    return _rm_retrans_dup(result)


def _split_into_bursts(flows, threshold=BURST_THRESHOLD):
    """Within each flow, split into bursts wherever IPI > threshold."""
    out = {}
    for k, v in flows.items():
        if len(v) < 2:
            continue
        ts = v[:, 1]
        try:
            diff = v[:, 2].astype(float)
        except ValueError:
            continue
        starts = [0] + list(np.argwhere(diff > threshold).flatten()) + [v.shape[0]]
        out[k] = {}
        for s, e in zip(starts, starts[1:]):
            if e == 0:
                continue
            chunk = v[s:e].copy()
            chunk[0, 2] = 0.0
            out[k][ts[s]] = chunk
    return out


def _extract_pcap(in_pcap, out_txt, dev_name, ip_host, mac_dic, time_window):
    """Decode one PCAP file into per-flowburst text files."""
    # Inject special IP overrides so well-known endpoints always resolve.
    for ip, host in SPECIAL_IP_HOSTS.items():
        ip_host.setdefault(ip, host)

    cmd = ["tshark", "-r", in_pcap, "-Tfields",
           "-e", "frame.number",
           "-e", "frame.time_epoch",
           "-e", "frame.time_delta",
           "-e", "frame.len",
           "-e", "_ws.col.Protocol",
           "-e", "tcp.stream",
           "-e", "udp.stream",
           "-e", "ip.src",
           "-e", "ip.dst",
           "-e", "tcp.srcport",
           "-e", "udp.srcport",
           "-e", "tcp.dstport",
           "-e", "udp.dstport",
           "-e", "ip.proto",
           "-e", "eth.dst",
           "-e", "_ws.expert"]
    proc = Popen(cmd, stdout=PIPE, stderr=PIPE)
    out, err = proc.communicate()
    if err:
        print(f"[WARN] tshark stderr on {in_pcap}: {err.decode()[:200]}")

    if dev_name not in mac_dic:
        print(f"[SKIP] no MAC for device '{dev_name}'")
        return None
    my_mac = mac_dic[dev_name]
    count = {"prior": 0, "after": 0, "whois": 0, "blank": 0, "local": 0}
    whois_set = set()
    parsed = []

    for raw in filter(None, out.decode("utf-8").split("\n")):
        pkt = np.array(raw.split())
        if len(pkt) > 4 and pkt[4] == "ADwin" and len(pkt) > 5 and pkt[5] == "Config":
            pkt = np.delete(pkt, 5)
        if len(pkt) > 12:
            pkt = np.append(pkt[:12], " ".join(pkt[12:]))
        else:
            pkt = np.append(pkt, "")
        if (len(pkt) < 13 or len(pkt[6]) >= 18
                or pkt[4] in ("ICMP", "CLASSIC-STUN")):
            continue
        if not (validate_ip(pkt[6]) and validate_ip(pkt[7])):
            continue

        cur_time = pkt[1]
        if time_window is not None:
            try:
                t = float(cur_time)
            except ValueError:
                continue
            if t < time_window[0] or t > time_window[1]:
                continue

        if my_mac == pkt[11]:  # inbound
            host = _resolve_host(pkt[7], pkt[6], ip_host, count, cur_time, whois_set)
        else:
            host = _resolve_host(pkt[6], pkt[7], ip_host, count, cur_time, whois_set)
        pkt = np.append(pkt, host.lower())
        if len(pkt) < 14:
            continue
        parsed.append(pkt)

    if not parsed:
        return count
    parsed = np.asarray(parsed)
    flows  = _extract_single(parsed)
    bursts = _split_into_bursts(flows)

    header = ("frame_num\tts\tts_delta\tframe_len\tprotocol\tstreamID\t"
              "ip_src\tip_dst\tsrcport\tdstport\ttrans_proto\tmac_addr\t"
              "host\n")
    for k, ts_groups in bursts.items():
        if len(k) < 5:
            continue
        for ts, packets in ts_groups.items():
            if len(packets) < 2:
                continue
            flow_path = f"{out_txt[:-4]}_flow{k[3]}_burst{ts}.txt"
            with open(flow_path, "w") as f:
                f.write(header)
                for row in packets:
                    try:
                        f.write("\t".join("%s" % x for x in row) + "\n")
                    except Exception:
                        pass
    return count


def _run_decode_files(files, out_dir, ip_hosts, mac_dic, time_window):
    """Worker: decode a list of PCAPs into per-flowburst .txt files."""
    for pcap in files:
        dir_name = os.path.dirname(pcap)
        activity = os.path.basename(dir_name)
        dev_name = os.path.basename(os.path.dirname(dir_name))
        target = os.path.join(out_dir, dev_name, activity)
        os.makedirs(target, exist_ok=True)
        out_txt = os.path.join(target, os.path.basename(pcap)[:-4] + "txt")

        if dev_name not in ip_hosts:
            print(f"[SKIP] {pcap}: no DNS data for device {dev_name}")
            continue
        _extract_pcap(pcap, out_txt, dev_name, ip_hosts[dev_name],
                      mac_dic, time_window)


def stage_decode(manifest_txt, out_dir, ip_host_model, mac_dic,
                 num_proc, time_window):
    """Decode all PCAPs in a manifest into per-flowburst .txt files."""
    if not os.path.isfile(manifest_txt):
        sys.exit(f"[ERROR] manifest not found: {manifest_txt}")
    if not os.path.isfile(ip_host_model):
        sys.exit(f"[ERROR] ip_host model not found: {ip_host_model}. "
                 "Run --stage decode-dns first.")
    with open(ip_host_model, "rb") as f:
        ip_hosts = pickle.load(f)
    os.makedirs(out_dir, exist_ok=True)

    # Group pcaps so the same device stays on one worker.
    dev_groups = {}
    with open(manifest_txt) as f:
        for line in f:
            p = line.strip()
            if not p.endswith(".pcap") or not os.path.isfile(p):
                continue
            dev = os.path.basename(os.path.dirname(os.path.dirname(p)))
            dev_groups.setdefault(dev, []).append(p)

    buckets = [[] for _ in range(num_proc)]
    for i, (_, files) in enumerate(dev_groups.items()):
        buckets[i % num_proc].extend(files)
    total = sum(len(b) for b in buckets)
    print(f"[decode] {total} PCAPs across {len(dev_groups)} devices "
          f"on {num_proc} workers")

    procs = []
    for files in buckets:
        if not files:
            continue
        p = Process(target=_run_decode_files,
                    args=(files, out_dir, ip_hosts, mac_dic, time_window))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    print(f"[OK] decoded -> {out_dir}")


# ============================================================================
# Stage: features (per-flowburst CSV rows)
# ============================================================================

def _compute_burst_features(df, device, state, event, mac_dic):
    """Compute the 22-feature row + metadata for one flowburst."""
    start_time = df.ts.min()
    mean_b = df.frame_len.mean()
    min_b  = df.frame_len.min()
    max_b  = df.frame_len.max()
    mad    = robust.mad(df.frame_len)
    skew_l = skew(df.frame_len)
    kurt_l = kurtosis(df.frame_len)
    mean_t = df.ts_delta.mean()
    var_t  = df.ts_delta.var()
    med_t  = df.ts_delta.median()
    kurt_t = kurtosis(df.ts_delta)
    skew_t = skew(df.ts_delta)

    if device not in mac_dic:
        return None
    my_mac = mac_dic[device]

    # Resolve which side is "my device" using the first packet that lets us decide.
    my_addr = ""
    ext_addr = ""
    remote_port = ""
    local_dest = ""
    for i, j, sp, dp, m in zip(df.ip_src, df.ip_dst, df.srcport,
                                df.dstport, df.mac_addr):
        if j == "192.168.0.2":
            my_addr, ext_addr, remote_port = j, i, sp
            break
        if m == my_mac:
            my_addr, ext_addr, remote_port = j, i, sp
        else:
            my_addr = i
            if m in mac_dic.values():
                local_dest = [k for k, v in mac_dic.items() if v == m][0]
                ext_addr, remote_port = "", ""
            elif (ipaddress.ip_address(j).is_private or j in ROUTER_IPS):
                local_dest, ext_addr, remote_port = m, "", ""
            else:
                ext_addr, remote_port = j, dp
        break

    n_in = n_out = n_ext = n_loc = n_in_loc = n_out_loc = total = 0
    mb_out_ext = mb_in_ext = mb_out_loc = mb_in_loc = 0.0
    for i, j, f_len in zip(df.ip_src, df.ip_dst, df.frame_len):
        total += 1
        try:
            i_priv = ipaddress.ip_address(i).is_private
            j_priv = ipaddress.ip_address(j).is_private
        except ValueError:
            continue

        if i_priv and not j_priv and j not in ROUTER_IPS:
            n_out += 1; n_ext += 1; mb_out_ext += f_len
        elif j_priv and not i_priv and i not in ROUTER_IPS:
            n_in += 1;  n_ext += 1; mb_in_ext += f_len
        elif i == my_addr and (j_priv or j in ROUTER_IPS):
            n_out_loc += 1; n_loc += 1; mb_out_loc += f_len
        elif (i_priv or i in ROUTER_IPS) and j == my_addr:
            n_in_loc += 1;  n_loc += 1; mb_in_loc += f_len
        elif (df.host == "local").any():
            n_loc += 1

    mb_out_ext = mb_out_ext / n_out      if n_out      else 0
    mb_in_ext  = mb_in_ext  / n_in       if n_in       else 0
    mb_out_loc = mb_out_loc / n_out_loc  if n_out_loc  else 0
    mb_in_loc  = mb_in_loc  / n_in_loc   if n_in_loc   else 0

    hosts_set = set(str(h) for h in df.host.fillna(""))
    proto_set = set(str(p) for p in df.protocol.fillna(""))
    raw_proto = proto_set
    if not (proto_set & {"DNS", "DHCP", "NTP", "SSDP", "MDNS"}):
        if df.trans_proto.iloc[0] == 6:
            proto_set = {"TCP"}
        elif df.trans_proto.iloc[0] == 17:
            proto_set = {"UDP"}
    trans_protocol = df.trans_proto.iloc[0]

    if total == n_loc:
        hosts_set = {str(local_dest)}
    host_out = ";".join(h for h in hosts_set if h != "")
    if (host_out.startswith("ec")
            and (host_out.endswith("compute.amazonaws.com")
                 or host_out.endswith("compute-1.amazonaws.com"))):
        host_out = "*.compute.amazonaws.com"
    if host_out == "" and str(ext_addr) != "":
        host_out = str(ext_addr)

    return [mean_b, min_b, max_b, mad, skew_l, kurt_l,
            mean_t, var_t, med_t, kurt_t, skew_t,
            total, n_in, n_out, n_ext, n_loc, n_in_loc, n_out_loc,
            mb_out_ext, mb_in_ext, mb_out_loc, mb_in_loc,
            device, state, event, start_time,
            ext_addr, remote_port, trans_protocol,
            raw_proto, ";".join(p for p in proto_set if p != ""), host_out]


def _features_for_file(args):
    txt, device, state, event, mac_dic = args
    try:
        df = pd.read_csv(txt, sep="\t")
    except Exception:
        return None
    if df is None or len(df) < 2 or state == "power":
        return None
    return _compute_burst_features(df, device, state, event, mac_dic)


def stage_features(in_dir, out_dir, mac_dic, num_proc):
    """Walk decoded directory and aggregate per-device feature CSVs."""
    if not os.path.isdir(in_dir):
        sys.exit(f"[ERROR] decoded directory not found: {in_dir}")
    os.makedirs(out_dir, exist_ok=True)

    by_device = {}
    for dev in sorted(os.listdir(in_dir)):
        if dev.startswith("."):
            continue
        dev_path = os.path.join(in_dir, dev)
        if not os.path.isdir(dev_path):
            continue
        for activity in sorted(os.listdir(dev_path)):
            act_path = os.path.join(dev_path, activity)
            if not os.path.isdir(act_path):
                continue
            for fn in sorted(os.listdir(act_path)):
                if not fn.endswith(".txt"):
                    continue
                full = os.path.join(act_path, fn)
                if "companion" in fn:
                    state = f"{activity}_companion_{dev}"
                    device = fn.split(".")[-2]
                else:
                    state, device = activity, dev
                event = activity
                by_device.setdefault(device, []).append(
                    (full, device, state, event, mac_dic)
                )

    n_files = sum(len(v) for v in by_device.values())
    print(f"[features] {n_files} files across {len(by_device)} devices "
          f"on {num_proc} workers")

    for device, jobs in by_device.items():
        with Pool(num_proc) as pool:
            rows = [r for r in pool.map(_features_for_file, jobs) if r]
        if not rows:
            print(f"[SKIP] {device}: no rows")
            continue
        df = pd.DataFrame(rows, columns=ALL_COLS)
        out_csv = os.path.join(out_dir, f"{device}.csv")
        df.to_csv(out_csv, index=False)
        print(f"[OK] {device}: {len(rows)} flowbursts -> {out_csv}")


# ============================================================================
# Stage: standardize
# ============================================================================

def _standardize_one(args):
    """Per-device: scale (train + idle_train) features, transform test sets."""
    device, feat_root, std_root = args
    train_csv = os.path.join(feat_root, "train-features", f"{device}.csv")
    test_csv  = os.path.join(feat_root, "test-features",  f"{device}.csv")
    idle_csv  = os.path.join(feat_root, "idle-features",  f"{device}.csv")

    if not os.path.isfile(idle_csv):
        return f"[SKIP] {device}: no idle features"
    if not os.path.isfile(train_csv):
        return f"[SKIP] {device}: no train features"

    train = pd.read_csv(train_csv)
    test  = pd.read_csv(test_csv) if os.path.isfile(test_csv) else train.copy()
    idle  = pd.read_csv(idle_csv)

    # Idle train/test split: BehavIoT's specific time threshold when in window,
    # else the latest 20% of timestamps.
    if (np.min(idle.start_time) <= IDLE_TIME_WINDOW[0] + 10000
            and np.max(idle.start_time) >= IDLE_TIME_WINDOW[1] - 10000):
        split_t = IDLE_SPLIT_TIME
    else:
        a, b = np.max(idle.start_time), np.min(idle.start_time)
        split_t = a - (a - b) / 5
    idle_tr = idle[idle.start_time <  split_t]
    idle_te = idle[idle.start_time >= split_t]
    if len(idle_tr) == 0 or len(idle_te) == 0:
        return f"[SKIP] {device}: insufficient idle data"

    drop = ["device", "state", "event", "start_time", "remote_ip",
            "remote_port", "trans_protocol", "raw_protocol", "protocol",
            "hosts"]
    def feats(df_):
        f = df_.drop(columns=drop, errors="ignore").fillna(-1)
        return f.select_dtypes(include=[np.number])
    Xtr_a   = feats(train)
    Xtest   = feats(test).reindex(columns=Xtr_a.columns, fill_value=-1)
    Xidletr = feats(idle_tr).reindex(columns=Xtr_a.columns, fill_value=-1)
    Xidlete = feats(idle_te).reindex(columns=Xtr_a.columns, fill_value=-1)

    # Fit scaler on (train + idle_train), transform all four splits with it.
    scaler = StandardScaler()
    Xfit = pd.concat([Xtr_a, Xidletr], ignore_index=True)
    scaler.fit(Xfit)
    n_train = len(Xtr_a)

    def repack(arr, source_df):
        std = pd.DataFrame(arr, columns=Xtr_a.columns)
        for c in ["device", "state", "event", "start_time",
                  "protocol", "hosts"]:
            std[c] = source_df[c].values if c in source_df.columns else ""
        return std

    Xall_std = scaler.transform(Xfit)
    train_std    = repack(Xall_std[:n_train], train)
    idle_tr_std  = repack(Xall_std[n_train:], idle_tr)
    test_std     = repack(scaler.transform(Xtest),   test)
    idle_te_std  = repack(scaler.transform(Xidlete), idle_te)

    out_dir = os.path.join(std_root, device)
    os.makedirs(out_dir, exist_ok=True)
    train_std.to_csv(os.path.join(out_dir, "train-std.csv"), index=False)
    test_std.to_csv(os.path.join(out_dir, "test-std.csv"), index=False)
    idle_tr_std.to_csv(os.path.join(out_dir, "idle-train-std.csv"), index=False)
    idle_te_std.to_csv(os.path.join(out_dir, "idle-test-std.csv"), index=False)
    return (f"[OK] {device}: train={len(train_std)} test={len(test_std)} "
            f"idle_tr={len(idle_tr_std)} idle_te={len(idle_te_std)}")


def stage_standardize(feat_root, std_root, num_proc):
    """Standardize all devices found in `idle-features/`."""
    idle_dir = os.path.join(feat_root, "idle-features")
    if not os.path.isdir(idle_dir):
        sys.exit(f"[ERROR] {idle_dir} not found; run --stage features first")
    devices = [f[:-4] for f in os.listdir(idle_dir)
               if f.endswith(".csv") and not f.startswith(".")]
    print(f"[standardize] {len(devices)} devices on {num_proc} workers")

    args = [(d, feat_root, std_root) for d in devices]
    with Pool(num_proc) as pool:
        for msg in pool.map(_standardize_one, args):
            print(" ", msg)
    print(f"[OK] standardized -> {std_root}")


# ============================================================================
# CLI
# ============================================================================

STAGES = ("all", "split", "decode-dns", "decode-idle", "decode-act",
          "features", "standardize")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument("--inputs-dir", default="inputs",
                   help="Holds *.txt manifests and devices.txt.")
    p.add_argument("--data-dir", default="data",
                   help="Root for intermediate and final preprocessing outputs.")
    p.add_argument("--num-proc", type=int, default=4,
                   help="Worker processes (default: 4).")
    p.add_argument("--no-time-filter", action="store_true",
                   help="Skip BehavIoT's Sept 3-8 2021 idle time-window filter.")
    # split-only options
    p.add_argument("--activity-dir", default=None,
                   help="(--stage split) source activity PCAPs.")
    p.add_argument("--train-dir", default=None,
                   help="(--stage split) train PCAP target.")
    p.add_argument("--test-dir", default=None,
                   help="(--stage split) test PCAP target.")
    args = p.parse_args()

    inputs   = args.inputs_dir
    data     = args.data_dir
    devices  = os.path.join(inputs, "devices.txt")
    dns_txt  = os.path.join(inputs, "dns.txt")
    idle_txt = os.path.join(inputs, "idle.txt")
    train_txt = os.path.join(inputs, "train.txt")
    test_txt  = os.path.join(inputs, "test.txt")

    ip_host_model = os.path.join(data, "ip_host", "ip_host.model")
    idle_dec  = os.path.join(data, "idle-decoded")
    train_dec = os.path.join(data, "train-decoded")
    test_dec  = os.path.join(data, "test-decoded")
    idle_feat  = os.path.join(data, "idle-features")
    train_feat = os.path.join(data, "train-features")
    test_feat  = os.path.join(data, "test-features")
    std_root   = os.path.join(data, "standardized")
    time_window = None if args.no_time_filter else IDLE_TIME_WINDOW

    if args.stage == "split":
        if not all([args.activity_dir, args.train_dir, args.test_dir]):
            p.error("--stage split requires --activity-dir, --train-dir, "
                    "and --test-dir")
        stage_split(args.activity_dir, args.train_dir, args.test_dir)
        return

    mac_dic = read_mac_address(devices)
    t0 = time.time()

    if args.stage in ("all", "decode-dns"):
        stage_decode_dns(dns_txt, ip_host_model)

    if args.stage in ("all", "decode-idle"):
        stage_decode(idle_txt, idle_dec, ip_host_model, mac_dic,
                     args.num_proc, time_window)

    if args.stage in ("all", "decode-act"):
        # Activity decoding does not apply BehavIoT's idle time-window filter.
        stage_decode(train_txt, train_dec, ip_host_model, mac_dic,
                     args.num_proc, None)
        stage_decode(test_txt,  test_dec,  ip_host_model, mac_dic,
                     args.num_proc, None)

    if args.stage in ("all", "features"):
        stage_features(idle_dec,  idle_feat,  mac_dic, args.num_proc)
        stage_features(train_dec, train_feat, mac_dic, args.num_proc)
        stage_features(test_dec,  test_feat,  mac_dic, args.num_proc)

    if args.stage in ("all", "standardize"):
        stage_standardize(data, std_root, args.num_proc)

    print(f"\n[DONE] {args.stage} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
