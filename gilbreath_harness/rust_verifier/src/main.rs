//! High-speed parallel, bit-packed, checkpointed streaming Odlyzko {0, 2} barrier
//! verifier for Gilbreath's Conjecture.
//!
//! Features:
//! - Bit-packed odd-only segmented Sieve of Eratosthenes (`Vec<u64>`, 8x smaller than `Vec<bool>`)
//! - Multi-threaded parallel segment sieving via `std::thread::scope` (zero external crates)
//! - Streaming O(K * N) time, O(K) memory anti-diagonal difference engine
//! - Parity-invariant assertions on every intermediate tail entry d_k(n) (k >= 1, n >= 1)
//! - Exact pi(10^e) checkpoint cross-checks (e = 1..12)
//! - Pure-Rust FIPS 180-4 SHA-256 running audit hash over segment checkpoints
//! - Resumable checkpoint save/load (`--checkpoint-file`, `--resume`)
//! - Max prime-gap & Odlyzko ratio tracking (`max_gap_observed`, `odlyzko_ratio`)
//! - Zero external crate dependencies (pure Rust std)

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

/// Exact reference values of pi(10^e) for e = 1..=12.
const PI_CHECKPOINTS: &[(u64, u64)] = &[
    (10, 4),
    (100, 25),
    (1_000, 168),
    (10_000, 1_229),
    (100_000, 9_592),
    (1_000_000, 78_498),
    (10_000_000, 664_579),
    (100_000_000, 5_761_455),
    (1_000_000_000, 50_847_534),
    (10_000_000_000, 455_052_511),
    (100_000_000_000, 4_118_054_813),
    (1_000_000_000_000, 37_607_912_018),
];

// ---------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256 for cryptographic segment audit chains
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

// ---------------------------------------------------------------------------
// Audit report & checkpoint structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CheckpointRecord {
    pub x: u64,
    pub observed_pi: u64,
    pub expected_pi: u64,
    pub matched: bool,
}

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub limit_x: u64,
    pub prime_count: u64,
    pub max_prime: u64,
    pub max_gap_observed: u64,
    pub barrier_k: usize,
    pub minimal_k_observed: Option<usize>,
    pub odlyzko_ratio: Option<f64>,
    pub threads_used: usize,
    pub segments_processed: u64,
    pub audit_sha256: String,
    pub prefix_ok: bool,
    pub barrier_ok: bool,
    pub parity_ok: bool,
    pub pi_checks_ok: bool,
    pub barrier_violations: u64,
    pub first_violation: Option<(u64, u64, u64)>, // (prime_index, column_n, value)
    pub verified_rows: u64,
    pub pi_checkpoints: Vec<CheckpointRecord>,
    pub elapsed_ms: f64,
}

impl AuditReport {
    pub fn to_json(&self) -> String {
        let min_k_str = match self.minimal_k_observed {
            Some(k) => k.to_string(),
            None => "null".to_string(),
        };
        let ratio_str = match self.odlyzko_ratio {
            Some(r) => format!("{:.6}", r),
            None => "null".to_string(),
        };
        let first_viol_str = match self.first_violation {
            Some((idx, col, val)) => format!(
                "{{\"prime_index\": {}, \"column\": {}, \"value\": {}}}",
                idx, col, val
            ),
            None => "null".to_string(),
        };
        let checkpoints_str: Vec<String> = self
            .pi_checkpoints
            .iter()
            .map(|c| {
                format!(
                    "{{\"x\": {}, \"observed_pi\": {}, \"expected_pi\": {}, \"matched\": {}}}",
                    c.x, c.observed_pi, c.expected_pi, c.matched
                )
            })
            .collect();

        format!(
            concat!(
                "{{\n",
                "  \"backend\": \"rust\",\n",
                "  \"limit_x\": {},\n",
                "  \"prime_count\": {},\n",
                "  \"max_prime\": {},\n",
                "  \"max_gap_observed\": {},\n",
                "  \"barrier_k\": {},\n",
                "  \"minimal_k_observed\": {},\n",
                "  \"odlyzko_ratio\": {},\n",
                "  \"threads_used\": {},\n",
                "  \"segments_processed\": {},\n",
                "  \"audit_sha256\": \"{}\",\n",
                "  \"prefix_ok\": {},\n",
                "  \"barrier_ok\": {},\n",
                "  \"parity_ok\": {},\n",
                "  \"pi_checks_ok\": {},\n",
                "  \"barrier_violations\": {},\n",
                "  \"first_violation\": {},\n",
                "  \"verified_rows\": {},\n",
                "  \"pi_checkpoints\": [{}],\n",
                "  \"elapsed_ms\": {:.3}\n",
                "}}"
            ),
            self.limit_x,
            self.prime_count,
            self.max_prime,
            self.max_gap_observed,
            self.barrier_k,
            min_k_str,
            ratio_str,
            self.threads_used,
            self.segments_processed,
            self.audit_sha256,
            self.prefix_ok,
            self.barrier_ok,
            self.parity_ok,
            self.pi_checks_ok,
            self.barrier_violations,
            first_viol_str,
            self.verified_rows,
            checkpoints_str.join(", "),
            self.elapsed_ms
        )
    }
}

// ---------------------------------------------------------------------------
// Bit-packed odd-only sieve helpers
// ---------------------------------------------------------------------------

/// Simple bit-packed sieve up to `limit` returning all odd primes <= limit.
fn simple_odd_primes(limit: u64) -> Vec<u64> {
    if limit < 3 {
        return Vec::new();
    }
    let size = ((limit - 1) / 2) as usize; // index i represents odd number 2*i + 3
    let words = (size + 63) / 64;
    let mut bits = vec![0u64; words]; // bit = 1 means composite
    let sqrt_limit = (limit as f64).sqrt() as u64;
    let mut i = 0usize;
    while (2 * i as u64 + 3) <= sqrt_limit {
        if (bits[i >> 6] & (1u64 << (i & 63))) == 0 {
            let p = 2 * i as u64 + 3;
            let mut j = ((p * p - 3) / 2) as usize;
            let step = p as usize;
            while j < size {
                bits[j >> 6] |= 1u64 << (j & 63);
                j += step;
            }
        }
        i += 1;
    }
    let mut primes = Vec::new();
    for (w_idx, &word) in bits.iter().enumerate() {
        let mut free = !word;
        let base_bit = w_idx * 64;
        if base_bit + 64 > size {
            let valid = size - base_bit;
            if valid < 64 {
                free &= (1u64 << valid) - 1;
            }
        }
        while free != 0 {
            let tz = free.trailing_zeros() as usize;
            primes.push(2 * (base_bit + tz) as u64 + 3);
            free &= free - 1;
        }
    }
    primes
}

/// Sieve a single odd-only segment `[low, high]` using a bit-packed `Vec<u64>` buffer.
/// `seg_start` is the odd index where `low = 2 * seg_start + 3`.
fn sieve_segment_bitpacked(seg_start: u64, seg_len: usize, base_primes: &[u64]) -> Vec<u64> {
    let low = 2 * seg_start + 3;
    let high = low + 2 * (seg_len as u64 - 1);
    let words = (seg_len + 63) / 64;
    let mut bits = vec![0u64; words];

    for &p in base_primes {
        let p_sq = p * p;
        if p_sq > high {
            break;
        }
        let mut first = if p_sq >= low {
            p_sq
        } else {
            let rem = low % p;
            let mut m = if rem == 0 { low } else { low + (p - rem) };
            if (m & 1) == 0 {
                m += p;
            }
            m
        };
        if first < low {
            first += 2 * p;
        }
        let mut idx = ((first - low) / 2) as usize;
        let step = p as usize;
        while idx < seg_len {
            bits[idx >> 6] |= 1u64 << (idx & 63);
            idx += step;
        }
    }

    let mut primes = Vec::with_capacity(seg_len / 6 + 16);
    for (w_idx, &word) in bits.iter().enumerate() {
        let mut free = !word;
        let base_bit = w_idx * 64;
        if base_bit + 64 > seg_len {
            let valid = seg_len - base_bit;
            if valid < 64 {
                free &= (1u64 << valid) - 1;
            }
        }
        while free != 0 {
            let tz = free.trailing_zeros() as usize;
            primes.push(low + 2 * (base_bit + tz) as u64);
            free &= free - 1;
        }
    }
    primes
}

// ---------------------------------------------------------------------------
// Streaming O(K) anti-diagonal Odlyzko state + SHA-256 checkpointing
// ---------------------------------------------------------------------------

/// Streaming O(K) memory state for Odlyzko's {0, 2} barrier verification.
pub struct StreamingOdlyzkoState {
    barrier_k: usize,
    diag: Vec<u64>,
    row_exceeded_two: Vec<bool>,
    pub prime_count: u64,
    pub max_prime: u64,
    pub max_gap_observed: u64,
    pub prefix_ok: bool,
    pub parity_ok: bool,
    pub barrier_violations: u64,
    pub first_violation: Option<(u64, u64, u64)>,
    next_checkpoint_idx: usize,
    pub pi_checkpoints: Vec<CheckpointRecord>,
    pub segments_processed: u64,
    pub next_seg_start: u64,
    pub audit_chain_hash: [u8; 32],
}

impl StreamingOdlyzkoState {
    pub fn new(barrier_k: usize) -> Self {
        assert!(barrier_k >= 1, "barrier_k must be >= 1");
        Self {
            barrier_k,
            diag: vec![0u64; barrier_k + 1],
            row_exceeded_two: vec![false; barrier_k + 1],
            prime_count: 0,
            max_prime: 0,
            max_gap_observed: 0,
            prefix_ok: true,
            parity_ok: true,
            barrier_violations: 0,
            first_violation: None,
            next_checkpoint_idx: 0,
            pi_checkpoints: Vec::new(),
            segments_processed: 0,
            next_seg_start: 0,
            audit_chain_hash: sha256_bytes(b"gilbreath-odlyzko-v2-genesis"),
        }
    }

    #[inline]
    pub fn feed_prime(&mut self, p: u64) {
        // Record any pi(10^e) checkpoints crossed before this prime
        while self.next_checkpoint_idx < PI_CHECKPOINTS.len()
            && p > PI_CHECKPOINTS[self.next_checkpoint_idx].0
        {
            let (cx, expected) = PI_CHECKPOINTS[self.next_checkpoint_idx];
            self.pi_checkpoints.push(CheckpointRecord {
                x: cx,
                observed_pi: self.prime_count,
                expected_pi: expected,
                matched: self.prime_count == expected,
            });
            self.next_checkpoint_idx += 1;
        }

        let t = self.prime_count;
        if t >= 1 {
            let gap = p - self.max_prime;
            if gap > self.max_gap_observed {
                self.max_gap_observed = gap;
            }
        }
        self.prime_count += 1;
        self.max_prime = p;

        let limit = if (t as usize) < self.barrier_k {
            t as usize
        } else {
            self.barrier_k
        };

        let mut val = p;
        for k in 0..limit {
            let prev = self.diag[k];
            self.diag[k] = val;
            val = val.abs_diff(prev);
            let row = k + 1;
            if t > row as u64 {
                // Tail entry d_row(t - row) with column >= 1
                if (val & 1) != 0 {
                    self.parity_ok = false;
                }
                if val > 2 {
                    self.row_exceeded_two[row] = true;
                }
            }
        }

        if (t as usize) <= self.barrier_k {
            self.diag[t as usize] = val;
            if t >= 1 && val != 1 {
                self.prefix_ok = false;
            }
        } else {
            self.diag[self.barrier_k] = val;
            // val is d_K(t - K) where column = t - K >= 1
            if (val & 1) != 0 {
                self.parity_ok = false;
            }
            if val > 2 {
                self.row_exceeded_two[self.barrier_k] = true;
                self.barrier_violations += 1;
                if self.first_violation.is_none() {
                    self.first_violation = Some((t, t - self.barrier_k as u64, val));
                }
            }
        }
    }

    /// Advance the cryptographic SHA-256 audit chain after completing a segment up to `seg_high`.
    pub fn record_segment_hash(&mut self, seg_high: u64, next_seg_start: u64) {
        self.segments_processed += 1;
        self.next_seg_start = next_seg_start;
        let mut payload = Vec::with_capacity(32 + 5 * 8 + self.diag.len() * 8);
        payload.extend_from_slice(&self.audit_chain_hash);
        payload.extend_from_slice(&seg_high.to_le_bytes());
        payload.extend_from_slice(&self.prime_count.to_le_bytes());
        payload.extend_from_slice(&self.max_prime.to_le_bytes());
        payload.extend_from_slice(&self.barrier_violations.to_le_bytes());
        payload.extend_from_slice(&self.max_gap_observed.to_le_bytes());
        for &d in &self.diag {
            payload.extend_from_slice(&d.to_le_bytes());
        }
        self.audit_chain_hash = sha256_bytes(&payload);
    }

    pub fn audit_sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.audit_chain_hash {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    pub fn finalize_checkpoints(&mut self, limit_x: u64) {
        while self.next_checkpoint_idx < PI_CHECKPOINTS.len()
            && PI_CHECKPOINTS[self.next_checkpoint_idx].0 <= limit_x
        {
            let (cx, expected) = PI_CHECKPOINTS[self.next_checkpoint_idx];
            self.pi_checkpoints.push(CheckpointRecord {
                x: cx,
                observed_pi: self.prime_count,
                expected_pi: expected,
                matched: self.prime_count == expected,
            });
            self.next_checkpoint_idx += 1;
        }
    }

    pub fn minimal_k_observed(&self) -> Option<usize> {
        if self.prime_count <= 2 {
            return None;
        }
        let max_valid_k = std::cmp::min(self.barrier_k, (self.prime_count - 1) as usize);
        (1..=max_valid_k).find(|&k| !self.row_exceeded_two[k])
    }

    /// Save a self-verifying text checkpoint file (with SHA-256 integrity footer).
    pub fn save_checkpoint(&self, path: &str) -> Result<(), String> {
        let diag_csv: Vec<String> = self.diag.iter().map(|v| v.to_string()).collect();
        let exc_bits: String = self
            .row_exceeded_two
            .iter()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        let fv_str = match self.first_violation {
            Some((a, b, c)) => format!("{},{},{}", a, b, c),
            None => "none".to_string(),
        };
        let pi_str: Vec<String> = self
            .pi_checkpoints
            .iter()
            .map(|c| format!("{}:{}:{}:{}", c.x, c.observed_pi, c.expected_pi, c.matched))
            .collect();
        let body = format!(
            concat!(
                "version=2\n",
                "barrier_k={}\n",
                "prime_count={}\n",
                "max_prime={}\n",
                "max_gap_observed={}\n",
                "prefix_ok={}\n",
                "parity_ok={}\n",
                "barrier_violations={}\n",
                "first_violation={}\n",
                "next_checkpoint_idx={}\n",
                "segments_processed={}\n",
                "next_seg_start={}\n",
                "audit_chain_hash={}\n",
                "row_exceeded_two={}\n",
                "diag={}\n",
                "pi_checkpoints={}\n"
            ),
            self.barrier_k,
            self.prime_count,
            self.max_prime,
            self.max_gap_observed,
            self.prefix_ok,
            self.parity_ok,
            self.barrier_violations,
            fv_str,
            self.next_checkpoint_idx,
            self.segments_processed,
            self.next_seg_start,
            self.audit_sha256_hex(),
            exc_bits,
            diag_csv.join(","),
            pi_str.join(";")
        );
        let file_sha = sha256_hex(body.as_bytes());
        let full = format!("{}checkpoint_sha256={}\n", body, file_sha);
        fs::write(path, full).map_err(|e| format!("failed to write checkpoint: {}", e))
    }

    /// Load and cryptographically verify a checkpoint file saved by `save_checkpoint`.
    pub fn load_checkpoint(path: &str) -> Result<Self, String> {
        let content =
            fs::read_to_string(path).map_err(|e| format!("failed to read checkpoint: {}", e))?;
        let marker = "checkpoint_sha256=";
        let pos = content
            .rfind(marker)
            .ok_or_else(|| "missing checkpoint_sha256 footer".to_string())?;
        let body = &content[..pos];
        let expected_sha = content[pos + marker.len()..].trim();
        let actual_sha = sha256_hex(body.as_bytes());
        if actual_sha != expected_sha {
            return Err(format!(
                "checkpoint SHA-256 mismatch: expected {}, got {}",
                expected_sha, actual_sha
            ));
        }

        let mut kv = std::collections::HashMap::new();
        for line in body.lines() {
            if let Some((k, v)) = line.split_once('=') {
                kv.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        let get = |k: &str| -> Result<&str, String> {
            kv.get(k)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing key {}", k))
        };

        let barrier_k: usize = get("barrier_k")?.parse().map_err(|e| format!("{}", e))?;
        let mut st = StreamingOdlyzkoState::new(barrier_k);
        st.prime_count = get("prime_count")?.parse().map_err(|e| format!("{}", e))?;
        st.max_prime = get("max_prime")?.parse().map_err(|e| format!("{}", e))?;
        st.max_gap_observed = get("max_gap_observed")?
            .parse()
            .map_err(|e| format!("{}", e))?;
        st.prefix_ok = get("prefix_ok")?.parse().map_err(|e| format!("{}", e))?;
        st.parity_ok = get("parity_ok")?.parse().map_err(|e| format!("{}", e))?;
        st.barrier_violations = get("barrier_violations")?
            .parse()
            .map_err(|e| format!("{}", e))?;
        let fv = get("first_violation")?;
        st.first_violation = if fv == "none" {
            None
        } else {
            let parts: Vec<u64> = fv
                .split(',')
                .map(|x| x.parse::<u64>())
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{}", e))?;
            if parts.len() != 3 {
                return Err("malformed first_violation".to_string());
            }
            Some((parts[0], parts[1], parts[2]))
        };
        st.next_checkpoint_idx = get("next_checkpoint_idx")?
            .parse()
            .map_err(|e| format!("{}", e))?;
        st.segments_processed = get("segments_processed")?
            .parse()
            .map_err(|e| format!("{}", e))?;
        st.next_seg_start = get("next_seg_start")?
            .parse()
            .map_err(|e| format!("{}", e))?;

        let hash_hex = get("audit_chain_hash")?;
        if hash_hex.len() != 64 {
            return Err("invalid audit_chain_hash length".to_string());
        }
        for i in 0..32 {
            st.audit_chain_hash[i] = u8::from_str_radix(&hash_hex[2 * i..2 * i + 2], 16)
                .map_err(|e| format!("{}", e))?;
        }

        let exc = get("row_exceeded_two")?;
        st.row_exceeded_two = exc.chars().map(|c| c == '1').collect();
        if st.row_exceeded_two.len() != barrier_k + 1 {
            return Err("row_exceeded_two length mismatch".to_string());
        }

        st.diag = get("diag")?
            .split(',')
            .map(|x| x.parse::<u64>())
            .collect::<Result<_, _>>()
            .map_err(|e| format!("{}", e))?;
        if st.diag.len() != barrier_k + 1 {
            return Err("diag length mismatch".to_string());
        }

        let pi_raw = get("pi_checkpoints")?;
        st.pi_checkpoints.clear();
        if !pi_raw.is_empty() {
            for entry in pi_raw.split(';') {
                let parts: Vec<&str> = entry.split(':').collect();
                if parts.len() != 4 {
                    return Err("malformed pi_checkpoints entry".to_string());
                }
                st.pi_checkpoints.push(CheckpointRecord {
                    x: parts[0].parse().map_err(|e| format!("{}", e))?,
                    observed_pi: parts[1].parse().map_err(|e| format!("{}", e))?,
                    expected_pi: parts[2].parse().map_err(|e| format!("{}", e))?,
                    matched: parts[3].parse().map_err(|e| format!("{}", e))?,
                });
            }
        }
        Ok(st)
    }
}

/// Run the bit-packed, multi-threaded segmented sieve up to `limit_x` and verify
/// Gilbreath's conjecture via Odlyzko's {0, 2} barrier at depth `barrier_k`.
pub fn verify_up_to_parallel(
    limit_x: u64,
    barrier_k: usize,
    segment_odds: usize,
    threads: usize,
    checkpoint_file: Option<&str>,
    resume_file: Option<&str>,
) -> AuditReport {
    let start = Instant::now();
    let num_threads = threads.max(1);

    let mut state = match resume_file {
        Some(path) => StreamingOdlyzkoState::load_checkpoint(path)
            .expect("failed to load resume checkpoint"),
        None => StreamingOdlyzkoState::new(barrier_k),
    };
    assert_eq!(
        state.barrier_k, barrier_k,
        "resumed checkpoint barrier_k does not match requested barrier_k"
    );

    if state.prime_count == 0 && limit_x >= 2 {
        state.feed_prime(2);
    }

    if limit_x >= 3 {
        let sqrt_x = (limit_x as f64).sqrt() as u64;
        let base_primes = simple_odd_primes(sqrt_x);
        let seg_size = segment_odds.max(1024);
        let total_odds = ((limit_x - 1) / 2) as u64;
        let mut seg_start = state.next_seg_start;

        while seg_start < total_odds {
            let mut batch: Vec<(u64, usize)> = Vec::with_capacity(num_threads);
            let mut cursor = seg_start;
            for _ in 0..num_threads {
                if cursor >= total_odds {
                    break;
                }
                let seg_len = std::cmp::min(seg_size as u64, total_odds - cursor) as usize;
                batch.push((cursor, seg_len));
                cursor += seg_len as u64;
            }

            let sieved_batches: Vec<(u64, usize, Vec<u64>)> = if batch.len() == 1 {
                let (s, l) = batch[0];
                vec![(s, l, sieve_segment_bitpacked(s, l, &base_primes))]
            } else {
                thread::scope(|scope| {
                    let handles: Vec<_> = batch
                        .iter()
                        .map(|&(s, l)| {
                            let bp = &base_primes;
                            scope.spawn(move || (s, l, sieve_segment_bitpacked(s, l, bp)))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("sieve worker thread panicked"))
                        .collect()
                })
            };

            for (s, l, primes) in sieved_batches {
                for p in primes {
                    state.feed_prime(p);
                }
                let seg_high = 2 * s + 3 + 2 * (l as u64 - 1);
                let next_s = s + l as u64;
                state.record_segment_hash(seg_high, next_s);
            }

            seg_start = cursor;
            if let Some(cp_path) = checkpoint_file {
                state
                    .save_checkpoint(cp_path)
                    .expect("failed to save segment checkpoint");
            }
        }
    }

    state.finalize_checkpoints(limit_x);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let barrier_ok = state.barrier_violations == 0;
    let pi_checks_ok = state.pi_checkpoints.iter().all(|c| c.matched);
    let verified_rows = if state.prefix_ok && barrier_ok && state.prime_count > 1 {
        state.prime_count - 1
    } else {
        0
    };
    let min_k = state.minimal_k_observed();
    let odlyzko_ratio = match (min_k, state.max_gap_observed) {
        (Some(k), g) if g > 0 => Some(k as f64 / g as f64),
        _ => None,
    };

    AuditReport {
        limit_x,
        prime_count: state.prime_count,
        max_prime: state.max_prime,
        max_gap_observed: state.max_gap_observed,
        barrier_k,
        minimal_k_observed: min_k,
        odlyzko_ratio,
        threads_used: num_threads,
        segments_processed: state.segments_processed,
        audit_sha256: state.audit_sha256_hex(),
        prefix_ok: state.prefix_ok,
        barrier_ok,
        parity_ok: state.parity_ok,
        pi_checks_ok,
        barrier_violations: state.barrier_violations,
        first_violation: state.first_violation,
        verified_rows,
        pi_checkpoints: state.pi_checkpoints,
        elapsed_ms,
    }
}

/// Backward-compatible single-call wrapper using 1 thread and no checkpointing.
pub fn verify_up_to(limit_x: u64, barrier_k: usize, segment_odds: usize) -> AuditReport {
    verify_up_to_parallel(limit_x, barrier_k, segment_odds, 1, None, None)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut limit_x: u64 = 1_000_000;
    let mut barrier_k: usize = 64;
    let mut segment_odds: usize = 262_144;
    let mut threads: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut json_out: Option<String> = None;
    let mut checkpoint_file: Option<String> = None;
    let mut resume_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--limit" | "-x" => {
                i += 1;
                limit_x = args[i].parse().expect("invalid --limit");
            }
            "--barrier-k" | "-k" => {
                i += 1;
                barrier_k = args[i].parse().expect("invalid --barrier-k");
            }
            "--segment-odds" => {
                i += 1;
                segment_odds = args[i].parse().expect("invalid --segment-odds");
            }
            "--threads" | "-t" => {
                i += 1;
                threads = args[i].parse().expect("invalid --threads");
            }
            "--json-out" => {
                i += 1;
                json_out = Some(args[i].clone());
            }
            "--checkpoint-file" => {
                i += 1;
                checkpoint_file = Some(args[i].clone());
            }
            "--resume" => {
                i += 1;
                resume_file = Some(args[i].clone());
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let report = verify_up_to_parallel(
        limit_x,
        barrier_k,
        segment_odds,
        threads,
        checkpoint_file.as_deref(),
        resume_file.as_deref(),
    );
    let json = report.to_json();
    if let Some(path) = json_out {
        fs::write(&path, &json).expect("failed to write JSON output");
    }
    println!("{}", json);

    if !(report.prefix_ok && report.barrier_ok && report.parity_ok && report.pi_checks_ok) {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_full_triangle_heads(primes: &[u64]) -> Vec<u64> {
        let mut row = primes.to_vec();
        let mut heads = Vec::with_capacity(primes.len().saturating_sub(1));
        while row.len() > 1 {
            let next: Vec<u64> = row.windows(2).map(|w| w[1].abs_diff(w[0])).collect();
            heads.push(next[0]);
            row = next;
        }
        heads
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_pi_million() {
        let report = verify_up_to(1_000_000, 128, 32_768);
        assert_eq!(report.prime_count, 78_498);
        assert_eq!(report.max_gap_observed, 114);
        assert_eq!(report.minimal_k_observed, Some(95));
        assert!(report.prefix_ok);
        assert!(report.barrier_ok);
        assert!(report.parity_ok);
        assert!(report.pi_checks_ok);
        assert_eq!(report.verified_rows, 78_497);
    }

    #[test]
    fn test_parallel_matches_single_thread_hash_identically() {
        let r1 = verify_up_to_parallel(1_000_000, 128, 16_384, 1, None, None);
        let r4 = verify_up_to_parallel(1_000_000, 128, 16_384, 4, None, None);
        assert_eq!(r1.prime_count, r4.prime_count);
        assert_eq!(r1.max_prime, r4.max_prime);
        assert_eq!(r1.max_gap_observed, r4.max_gap_observed);
        assert_eq!(r1.minimal_k_observed, r4.minimal_k_observed);
        assert_eq!(r1.segments_processed, r4.segments_processed);
        assert_eq!(r1.audit_sha256, r4.audit_sha256);
    }

    #[test]
    fn test_checkpoint_save_and_resume_exact_continuity() {
        let tmp = env::temp_dir().join("gilbreath_rust_cp_test.chk");
        let tmp_str = tmp.to_string_lossy().to_string();

        // Run half-way to 500_000 with segment_odds = 16_384 (exact segment boundary)
        let mid_x = 500_000u64;
        let full_x = 1_000_000u64;
        let _part1 = verify_up_to_parallel(mid_x, 128, 16_384, 2, Some(&tmp_str), None);
        let resumed = verify_up_to_parallel(full_x, 128, 16_384, 2, None, Some(&tmp_str));
        let _ = fs::remove_file(&tmp);

        assert_eq!(resumed.prime_count, 78_498);
        assert_eq!(resumed.max_gap_observed, 114);
        assert_eq!(resumed.minimal_k_observed, Some(95));
        assert!(resumed.prefix_ok && resumed.barrier_ok && resumed.parity_ok && resumed.pi_checks_ok);
    }

    #[test]
    fn test_agrees_with_naive_triangle() {
        let mut primes = vec![2u64];
        primes.extend(simple_odd_primes(541));
        assert_eq!(primes.len(), 100);
        let heads = naive_full_triangle_heads(&primes);
        assert!(heads.iter().all(|&h| h == 1));

        let report = verify_up_to(541, 15, 1024);
        assert_eq!(report.prime_count, 100);
        assert_eq!(report.minimal_k_observed, Some(11));
        assert!(report.prefix_ok && report.barrier_ok && report.parity_ok);
    }

    #[test]
    fn test_detects_insufficient_barrier_k() {
        // For primes up to 541, K=11 is minimal, so K=4 must report barrier violations.
        let report = verify_up_to(541, 4, 1024);
        assert!(report.prefix_ok);
        assert!(report.parity_ok);
        assert!(!report.barrier_ok);
        assert!(report.barrier_violations > 0);
    }
}
