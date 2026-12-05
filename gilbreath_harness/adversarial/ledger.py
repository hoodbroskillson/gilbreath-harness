"""Obstruction Ledger with SHA-256 Deduplication.

Structured JSONL logger recording falsified lemmas, adversarial counterexample
witnesses, collapse-delay gadgets, and failed Lyapunov potentials.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from gilbreath_harness.adversarial.lyapunov import LPAdditiveResult, LyapunovResult
from gilbreath_harness.adversarial.oracle import OracleResult


DEFAULT_LEDGER_PATH = Path("gilbreath_harness/results/obstructions.jsonl")


def compute_witness_sha256(
    category: str,
    claim_name: str,
    witness: dict[str, Any],
) -> str:
    """Compute a canonical, timestamp-independent SHA-256 digest for deduplication."""
    payload = {
        "category": category,
        "claim_name": claim_name,
        "witness": witness,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ObstructionRecord:
    """Single JSONL entry in the obstruction ledger."""

    sha256: str
    timestamp: str
    category: str
    claim_name: str
    summary: str
    witness: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=True)

    @classmethod
    def from_json_line(cls, line: str) -> "ObstructionRecord":
        data = json.loads(line)
        return cls(
            sha256=str(data["sha256"]),
            timestamp=str(data["timestamp"]),
            category=str(data["category"]),
            claim_name=str(data["claim_name"]),
            summary=str(data["summary"]),
            witness=dict(data["witness"]),
            metadata=dict(data.get("metadata", {})),
        )


class ObstructionLedger:
    """Append-only JSONL ledger with SHA-256 witness deduplication."""

    def __init__(self, path: str | Path = DEFAULT_LEDGER_PATH) -> None:
        self.path = Path(path)
        self._seen_hashes: set[str] = set()
        self._load_existing_hashes()

    def _load_existing_hashes(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = ObstructionRecord.from_json_line(stripped)
                self._seen_hashes.add(rec.sha256)

    def contains(self, sha256: str) -> bool:
        return sha256 in self._seen_hashes

    def count(self) -> int:
        return len(self._seen_hashes)

    def record(
        self,
        category: str,
        claim_name: str,
        summary: str,
        witness: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[ObstructionRecord, bool]:
        """Append an obstruction record if its canonical SHA-256 is not already present.

        Returns `(record, added)` where `added` is False when deduplicated.
        """
        digest = compute_witness_sha256(category, claim_name, witness)
        rec = ObstructionRecord(
            sha256=digest,
            timestamp=datetime.now(timezone.utc).isoformat(),
            category=category,
            claim_name=claim_name,
            summary=summary,
            witness=witness,
            metadata=dict(metadata) if metadata else {},
        )
        if digest in self._seen_hashes:
            return rec, False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(rec.to_json_line() + "\n")
        self._seen_hashes.add(digest)
        return rec, True

    def load_all(self) -> list[ObstructionRecord]:
        if not self.path.exists():
            return []
        records: list[ObstructionRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(ObstructionRecord.from_json_line(stripped))
        return records

    def filter_by_category(self, category: str) -> list[ObstructionRecord]:
        return [r for r in self.load_all() if r.category == category]

    def log_oracle_result(
        self,
        result: OracleResult,
        claim_name: str | None = None,
    ) -> tuple[ObstructionRecord, bool]:
        """Log an adversarial oracle counterexample or collapse-delay gadget."""
        if result.analysis is None:
            raise ValueError("Cannot log OracleResult without an analysis witness.")
        an = result.analysis
        if an.breaks_gilbreath:
            category = "gilbreath_counterexample"
            summary = (
                f"Synthesized sequence of length {len(an.sequence)} under {result.profile_name} "
                f"breaking d_{an.first_violation_row}(1) = {an.first_violation_value} != 1."
            )
        else:
            category = "collapse_delay_gadget"
            summary = (
                f"Synthesized sequence of length {len(an.sequence)} under {result.profile_name} "
                f"with {{0, 2}}-collapse depth K={an.collapse_depth}."
            )
        witness = {
            "sequence": list(an.sequence),
            "gaps": list(an.gaps),
            "breaks_gilbreath": an.breaks_gilbreath,
            "first_violation_row": an.first_violation_row,
            "first_violation_value": an.first_violation_value,
            "collapse_depth": an.collapse_depth,
            "profile_name": result.profile_name,
        }
        return self.record(
            category=category,
            claim_name=claim_name or f"{result.objective}_{result.profile_name}",
            summary=summary,
            witness=witness,
            metadata={"method": result.method, **result.metadata},
        )

    def log_lyapunov_falsification(
        self,
        result: LyapunovResult,
        claim_name: str | None = None,
    ) -> tuple[ObstructionRecord, bool]:
        """Log a falsified Lyapunov / potential-functional candidate."""
        if result.certified or result.counterexample_row is None:
            raise ValueError("Only falsified LyapunovResult instances can be logged as obstructions.")
        witness = {
            "potential_name": result.potential_name,
            "mode": result.mode,
            "boundary": result.boundary,
            "steps": result.steps,
            "counterexample_row": list(result.counterexample_row),
            "transformed_row": list(result.transformed_row) if result.transformed_row else [],
            "phi_before_exact": result.phi_before_exact,
            "phi_after_exact": result.phi_after_exact,
        }
        return self.record(
            category="lyapunov_falsification",
            claim_name=claim_name or f"lyapunov_{result.potential_name}_{result.mode}_{result.boundary}",
            summary=result.diagnostics,
            witness=witness,
            metadata={"max_half_val": result.max_half_val, "row_length": result.row_length},
        )

    def log_lp_infeasibility(
        self,
        result: LPAdditiveResult,
        claim_name: str | None = None,
    ) -> tuple[ObstructionRecord, bool]:
        """Log an LP proof that no non-trivial additive Lyapunov functional exists."""
        if result.feasible:
            raise ValueError("Only infeasible LPAdditiveResult instances can be logged as obstructions.")
        witness = {
            "mode": result.mode,
            "boundary": result.boundary,
            "mean_normalized": result.mean_normalized,
            "max_half_val": result.max_half_val,
            "row_length": result.row_length,
            "obstruction_row": list(result.obstruction_row) if result.obstruction_row else [],
            "obstruction_next_row": (
                list(result.obstruction_next_row) if result.obstruction_next_row else []
            ),
        }
        return self.record(
            category="lp_additive_infeasibility",
            claim_name=claim_name
            or f"additive_lp_{result.mode}_{result.boundary}_M{result.max_half_val}_L{result.row_length}",
            summary=result.diagnostics,
            witness=witness,
        )
