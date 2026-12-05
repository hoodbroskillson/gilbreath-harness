//! High-speed streaming Odlyzko {0, 2} barrier verifier for Gilbreath's Conjecture.
//!
//! Features:
//! - Odd-only segmented Sieve of Eratosthenes (L2-cache-friendly segments)
//! - Streaming O(K * N) time, O(K) memory anti-diagonal difference engine
//! - Parity-invariant assertions on every intermediate tail entry d_k(n) (k >= 1, n >= 1)
//! - Exact pi(10^e) checkpoint cross-checks (e = 1..9)
//! - JSON audit output for reproducible verification pipelines
//! - Zero external crate dependencies (pure Rust std)

use std::env;
use std::fs;
use std::time::Instant;

/// Exact reference values of pi(10^e) for e = 1..=9.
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
];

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
    pub barrier_k: usize,
    pub minimal_k_observed: Option<usize>,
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
                "  \"barrier_k\": {},\n",
                "  \"minimal_k_observed\": {},\n",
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
            self.barrier_k,
            min_k_str,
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

/// Simple sieve up to `limit` returning all odd primes <= limit.
fn simple_odd_primes(limit: u64) -> Vec<u64> {
    if limit < 3 {
        return Vec::new();
    }
    let size = ((limit - 1) / 2) as usize; // index i represents odd number 2*i + 3
    let mut is_composite = vec![false; size];
    let sqrt_limit = (limit as f64).sqrt() as u64;
    let mut i = 0usize;
    while (2 * i as u64 + 3) <= sqrt_limit {
        if !is_composite[i] {
            let p = 2 * i as u64 + 3;
            let mut j = ((p * p - 3) / 2) as usize;
            let step = p as usize;
            while j < size {
                is_composite[j] = true;
                j += step;
            }
        }
        i += 1;
    }
    let mut primes = Vec::new();
    for (idx, &comp) in is_composite.iter().enumerate() {
        if !comp {
            primes.push(2 * idx as u64 + 3);
        }
    }
    primes
}

/// Streaming O(K) memory state for Odlyzko's {0, 2} barrier verification.
pub struct StreamingOdlyzkoState {
    barrier_k: usize,
    diag: Vec<u64>,
    row_exceeded_two: Vec<bool>,
    pub prime_count: u64,
    pub max_prime: u64,
    pub prefix_ok: bool,
    pub parity_ok: bool,
    pub barrier_violations: u64,
    pub first_violation: Option<(u64, u64, u64)>,
    next_checkpoint_idx: usize,
    pub pi_checkpoints: Vec<CheckpointRecord>,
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
            prefix_ok: true,
            parity_ok: true,
            barrier_violations: 0,
            first_violation: None,
            next_checkpoint_idx: 0,
            pi_checkpoints: Vec::new(),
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
}

/// Run the segmented sieve up to `limit_x` and verify Gilbreath's conjecture
/// via Odlyzko's {0, 2} barrier at depth `barrier_k`.
pub fn verify_up_to(limit_x: u64, barrier_k: usize, segment_odds: usize) -> AuditReport {
    let start = Instant::now();
    let mut state = StreamingOdlyzkoState::new(barrier_k);

    if limit_x >= 2 {
        state.feed_prime(2);
    }

    if limit_x >= 3 {
        let sqrt_x = (limit_x as f64).sqrt() as u64;
        let base_primes = simple_odd_primes(sqrt_x);
        let seg_size = segment_odds.max(1024);
        let mut is_composite = vec![false; seg_size];

        // Odd numbers represented as 2*idx + 3, starting at 3 (idx = 0)
        let total_odds = ((limit_x - 1) / 2) as u64;
        let mut seg_start: u64 = 0;

        while seg_start < total_odds {
            let seg_len = std::cmp::min(seg_size as u64, total_odds - seg_start) as usize;
            let low = 2 * seg_start + 3;
            let high = low + 2 * (seg_len as u64 - 1);

            for b in is_composite.iter_mut().take(seg_len) {
                *b = false;
            }

            for &p in &base_primes {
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
                    is_composite[idx] = true;
                    idx += step;
                }
            }

            for (i, &comp) in is_composite.iter().take(seg_len).enumerate() {
                if !comp {
                    state.feed_prime(low + 2 * i as u64);
                }
            }

            seg_start += seg_len as u64;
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

    AuditReport {
        limit_x,
        prime_count: state.prime_count,
        max_prime: state.max_prime,
        barrier_k,
        minimal_k_observed: state.minimal_k_observed(),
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut limit_x: u64 = 1_000_000;
    let mut barrier_k: usize = 64;
    let mut segment_odds: usize = 262_144;
    let mut json_out: Option<String> = None;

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
            "--json-out" => {
                i += 1;
                json_out = Some(args[i].clone());
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let report = verify_up_to(limit_x, barrier_k, segment_odds);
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
    fn test_pi_million() {
        let report = verify_up_to(1_000_000, 128, 32_768);
        assert_eq!(report.prime_count, 78_498);
        assert!(report.prefix_ok);
        assert!(report.barrier_ok);
        assert!(report.parity_ok);
        assert!(report.pi_checks_ok);
        assert_eq!(report.verified_rows, 78_497);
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
